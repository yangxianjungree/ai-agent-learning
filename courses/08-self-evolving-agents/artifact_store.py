"""版本化产物存储：content hash + parent lineage + evidence + cost

自进化系统的基本要求：
- 每次修改都产生一个可寻址的版本（内容哈希）
- 记录父版本，形成血缘链
- 记录支持证据（评测指标、验证结果）和成本
- 版本不可变；接受/拒绝通过 metadata 与部署指针表达

生产环境应放在对象存储 / 数据库，并加签名与访问控制；
本模块用 JSON 文件演示最小结构。
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.jsonl"

    def save(
        self,
        kind: str,
        content: dict,
        parent: str | None = None,
        evidence: dict | None = None,
        cost: dict | None = None,
        accepted: bool = True,
    ) -> dict:
        canonical = json.dumps(content, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        version = f"{kind}-{digest[:10]}"

        kind_dir = self.root / kind
        kind_dir.mkdir(parents=True, exist_ok=True)
        path = kind_dir / f"{version}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

        record = {
            "version": version,
            "kind": kind,
            "content_hash": digest,
            "parent": parent,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "accepted": accepted,
            "evidence": evidence or {},
            "cost": cost or {},
            "content": content,
        }
        path.write_text(
            json.dumps(record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        index_record = {
            key: record[key]
            for key in (
                "version",
                "kind",
                "content_hash",
                "parent",
                "created_at",
                "accepted",
            )
        }
        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(index_record, ensure_ascii=False) + "\n")
        return record

    def load(self, version: str) -> dict:
        matches = list(self.root.glob(f"*/{version}.json"))
        if not matches:
            raise FileNotFoundError(version)
        return json.loads(matches[0].read_text(encoding="utf-8"))

    def list(self, kind: str | None = None) -> list[dict]:
        pattern = f"{kind}/*.json" if kind else "*/*.json"
        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(self.root.glob(pattern))
        ]
        return sorted(records, key=lambda record: record["created_at"])

    def lineage(self, version: str) -> list[dict]:
        chain = []
        seen = set()
        current = self.load(version)
        while current and current["version"] not in seen:
            seen.add(current["version"])
            chain.append(current)
            parent = current.get("parent")
            current = self.load(parent) if parent else None
        return list(reversed(chain))


def show_record(record: dict, indent: str = "  ") -> None:
    print(f"{indent}version : {record['version']}")
    print(f"{indent}parent  : {record.get('parent')}")
    print(f"{indent}hash    : {record['content_hash'][:16]}")
    print(f"{indent}created : {record['created_at']}")
    print(f"{indent}accepted: {record['accepted']}")
    if record.get("evidence"):
        print(f"{indent}evidence: {record['evidence']}")
    if record.get("cost"):
        print(f"{indent}cost    : {record['cost']}")
