"""按句子和长度切分文本。"""

import re


def split_sentences(text):
    """按中文标点或换行切分句子。"""
    parts = re.split(r"(?<=[。！？!?；;])|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def chunk_text(text, size=400, overlap=80):
    """把文本切成目标长度，相邻块保留 overlap 个字符。"""
    sentences = split_sentences(text)
    chunks = []
    current = ""

    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap else ""
            current = f"{tail}\n{sentence}" if tail else sentence
        else:
            current = f"{current}\n{sentence}" if current else sentence

    if current.strip():
        chunks.append(current.strip())
    return chunks
