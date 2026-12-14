"""下载并解压 BEIR SciFact 数据集。

数据来源：
https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip

运行：
    HTTPS_PROXY=http://127.0.0.1:7890 uv run python prepare_data.py
"""

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace"
ARCHIVE = WORKSPACE / "scifact.zip"
DATA_DIR = WORKSPACE / "scifact"
URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/"
    "BEIR/datasets/scifact.zip"
)


def build_opener() -> urllib.request.OpenerDirector:
    proxy = (
        os.getenv("HTTPS_PROXY")
        or os.getenv("https_proxy")
        or os.getenv("HTTP_PROXY")
        or os.getenv("http_proxy")
    )
    if not proxy:
        return urllib.request.build_opener()
    handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    return urllib.request.build_opener(handler)


def safe_extract(archive: zipfile.ZipFile, target: Path) -> None:
    target = target.resolve()
    for member in archive.infolist():
        destination = (target / member.filename).resolve()
        if destination != target and target not in destination.parents:
            raise ValueError(f"不安全的压缩路径：{member.filename}")
        if member.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, open(destination, "wb") as output:
            shutil.copyfileobj(source, output)


def main() -> None:
    if (DATA_DIR / "corpus.jsonl").exists() and (
        DATA_DIR / "qrels" / "test.tsv"
    ).exists():
        print(f"数据已存在：{DATA_DIR}")
        return

    WORKSPACE.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print(f"下载 {URL}")
        opener = build_opener()
        with opener.open(URL, timeout=120) as response, open(
            ARCHIVE, "wb"
        ) as output:
            shutil.copyfileobj(response, output)
        print(f"已下载：{ARCHIVE}（{ARCHIVE.stat().st_size / 1024 / 1024:.1f} MB）")

    print(f"解压到 {WORKSPACE}")
    with zipfile.ZipFile(ARCHIVE) as archive:
        safe_extract(archive, WORKSPACE)

    required = [
        DATA_DIR / "corpus.jsonl",
        DATA_DIR / "queries.jsonl",
        DATA_DIR / "qrels" / "test.tsv",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"缺少文件：{missing}")
    print("数据准备完成。")


if __name__ == "__main__":
    main()
