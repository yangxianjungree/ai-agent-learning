"""增量索引实验存储

核心结构：
- workspace/corpus/          当前文档（工作副本）
- workspace/versions/vN/     每个版本的 chunks.json + vectors.npz + manifest.json
- workspace/alias.json       当前活动版本（原子切换）

关键点：
- 用内容哈希检测新增/修改/删除
- chunk_id 由「doc_id + heading + 原文」决定；内容不变就复用向量
- 每次更新生成新版本；通过 alias 原子切换
"""

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, embed_texts
from rag_common import chunk_document

BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "data"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class IncrementalStore:
    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.corpus_dir = self.workspace / "corpus"
        self.versions_dir = self.workspace / "versions"
        self.alias_path = self.workspace / "alias.json"
        self.state_path = self.workspace / "manifest.json"

    # ---------- 工作区 ----------
    def reset(self) -> None:
        """清空工作区，并从 data/ 复制一份种子语料。"""
        if self.workspace.exists():
            shutil.rmtree(self.workspace)
        self.corpus_dir.mkdir(parents=True)
        self.versions_dir.mkdir(parents=True)
        for path in sorted(SOURCE_DIR.glob("*.md")):
            shutil.copy2(path, self.corpus_dir / path.name)

    def write_doc(self, name: str, text: str) -> None:
        (self.corpus_dir / name).write_text(text, encoding="utf-8")

    def append_doc(self, name: str, text: str) -> None:
        path = self.corpus_dir / name
        path.write_text(
            path.read_text(encoding="utf-8") + text, encoding="utf-8"
        )

    def delete_doc(self, name: str) -> None:
        (self.corpus_dir / name).unlink()

    def doc_names(self) -> list[str]:
        return sorted(path.name for path in self.corpus_dir.glob("*.md"))

    # ---------- alias 与版本 ----------
    def active_version(self) -> str | None:
        if not self.alias_path.exists():
            return None
        return json.loads(self.alias_path.read_text(encoding="utf-8"))["active"]

    def alias_info(self) -> dict:
        if not self.alias_path.exists():
            return {"active": None, "history": []}
        return json.loads(self.alias_path.read_text(encoding="utf-8"))

    def _write_alias(self, active: str) -> None:
        info = self.alias_info()
        history = info.get("history", [])
        if active not in history:
            history.append(active)
        payload = {"active": active, "history": history}
        tmp = self.alias_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp, self.alias_path)  # 原子替换

    def activate(self, version: str) -> None:
        if not self._version_dir(version).exists():
            raise FileNotFoundError(f"版本不存在：{version}")
        self._write_alias(version)

    def next_version(self) -> str:
        numbers = []
        for path in self.versions_dir.iterdir():
            if path.is_dir() and path.name.startswith("v") and path.name[1:].isdigit():
                numbers.append(int(path.name[1:]))
        for version in self.alias_info().get("history", []):
            if version.startswith("v") and version[1:].isdigit():
                numbers.append(int(version[1:]))
        return f"v{max(numbers, default=0) + 1}"

    def _version_dir(self, version: str) -> Path:
        return self.versions_dir / version

    def load_manifest(self, version: str) -> dict:
        path = self._version_dir(version) / "manifest.json"
        return json.loads(path.read_text(encoding="utf-8"))["documents"]

    def save_manifest(self, documents: dict) -> None:
        """保存工作区级 manifest，供尚未建索引时做变更检测。"""
        self.state_path.write_text(
            json.dumps(
                {"documents": documents, "saved_at": _now()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def _previous_manifest(self) -> dict:
        active = self.active_version()
        if active:
            return self.load_manifest(active)
        if self.state_path.exists():
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            return payload.get("documents", {})
        return {}

    def list_versions(self) -> list[str]:
        versions = [
            path.name
            for path in self.versions_dir.iterdir()
            if path.is_dir() and path.name.startswith("v")
        ]
        return sorted(versions, key=lambda name: int(name[1:]))

    # ---------- 变更检测 ----------
    def scan(self) -> dict:
        previous = self._previous_manifest()
        documents: dict[str, dict] = {}
        added: list[str] = []
        modified: list[str] = []
        deleted: list[str] = []

        for path in sorted(self.corpus_dir.glob("*.md")):
            doc_id = path.name
            digest = _sha256_bytes(path.read_bytes())
            old = previous.get(doc_id)

            if old is None:
                version = 1
                action = "added"
                added.append(doc_id)
            elif old["content_hash"] != digest:
                version = old["version"] + 1
                action = "modified"
                modified.append(doc_id)
            else:
                version = old["version"]
                action = "unchanged"

            documents[doc_id] = {
                "doc_id": doc_id,
                "content_hash": digest,
                "version": version,
                "updated_at": (
                    _now()
                    if action in ("added", "modified")
                    else old.get("updated_at", _now())
                ),
            }

        for doc_id in previous:
            if doc_id not in documents:
                deleted.append(doc_id)

        return {
            "added": added,
            "modified": modified,
            "deleted": deleted,
            "documents": documents,
        }

    # ---------- 增量构建 ----------
    def build_version(self, activate: bool = True) -> dict:
        changes = self.scan()
        version = self.next_version()
        previous_version = self.active_version()

        previous_vectors: dict[str, np.ndarray] = {}
        if previous_version:
            stored = np.load(self._version_dir(previous_version) / "vectors.npz")
            previous_vectors = {
                str(chunk_id): vector
                for chunk_id, vector in zip(
                    stored["chunk_ids"], stored["vectors"]
                )
            }

        chunks: list[dict] = []
        pending: list[dict] = []
        reused = 0

        for doc_id, meta in changes["documents"].items():
            text = (self.corpus_dir / doc_id).read_text(encoding="utf-8")
            for chunk in chunk_document(doc_id, text):
                chunk_id = _sha256_text(
                    f"{doc_id}|{chunk['heading']}|{chunk['text']}"
                )[:16]
                chunk["chunk_id"] = chunk_id
                chunk["doc_version"] = meta["version"]
                chunk["doc_updated_at"] = meta["updated_at"]
                chunks.append(chunk)
                if chunk_id in previous_vectors:
                    reused += 1
                else:
                    pending.append(chunk)

        computed_vectors = (
            embed_texts([chunk["text"] for chunk in pending]) if pending else []
        )
        vector_by_id = dict(previous_vectors)
        for chunk, vector in zip(pending, computed_vectors):
            vector_by_id[chunk["chunk_id"]] = vector

        matrix = (
            np.asarray(
                [vector_by_id[chunk["chunk_id"]] for chunk in chunks],
                dtype=np.float32,
            )
            if chunks
            else np.zeros((0, 0), dtype=np.float32)
        )

        version_dir = self._version_dir(version)
        version_dir.mkdir(parents=True)
        (version_dir / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        np.savez(
            version_dir / "vectors.npz",
            chunk_ids=np.asarray([chunk["chunk_id"] for chunk in chunks]),
            vectors=matrix,
        )

        manifest = {
            "version": version,
            "created_at": _now(),
            "documents": changes["documents"],
            "changes": {
                "added": changes["added"],
                "modified": changes["modified"],
                "deleted": changes["deleted"],
            },
            "chunk_count": len(chunks),
            "embedding": {
                "reused": reused,
                "computed": len(pending),
            },
        }
        (version_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.save_manifest(changes["documents"])

        if activate:
            self._write_alias(version)

        return {
            "version": version,
            "manifest": manifest,
            "chunk_count": len(chunks),
            "reused": reused,
            "computed": len(pending),
            "changes": changes,
        }

    # ---------- 检索 ----------
    def load_version(
        self, version: str | None = None
    ) -> tuple[list[dict], np.ndarray, dict]:
        version = version or self.active_version()
        if version is None:
            raise RuntimeError("没有活动索引，请先 build_version()")
        version_dir = self._version_dir(version)
        chunks = json.loads(
            (version_dir / "chunks.json").read_text(encoding="utf-8")
        )
        stored = np.load(version_dir / "vectors.npz")
        manifest = json.loads(
            (version_dir / "manifest.json").read_text(encoding="utf-8")
        )
        return chunks, stored["vectors"], manifest

    def search(
        self, query: str, k: int = 5, version: str | None = None
    ) -> list[tuple[float, dict]]:
        chunks, vectors, _ = self.load_version(version)
        query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
        scores = vectors @ query_vector
        order = np.argsort(-scores)[:k]
        return [(float(scores[idx]), chunks[idx]) for idx in order]
