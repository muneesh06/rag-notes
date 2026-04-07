from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


@dataclass
class RagIndex:
    vectorizer: TfidfVectorizer
    matrix: object
    chunks: List[Chunk]


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_texts(root: Path) -> List[Tuple[str, str]]:
    """Return (text, source) for .txt/.md files under root."""
    texts: List[Tuple[str, str]] = []
    for file_path in root.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in {".txt", ".md"}:
            texts.append((_read_text_file(file_path), str(file_path)))
    return texts


def chunk_text(text: str, source: str, chunk_size: int = 400, overlap: int = 80) -> List[Chunk]:
    words = text.split()
    chunks: List[Chunk] = []
    if not words:
        return chunks

    start = 0
    chunk_id = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append(Chunk(text=chunk_text, source=source, chunk_id=chunk_id))
        chunk_id += 1
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def build_index(chunks: Iterable[Chunk]) -> RagIndex:
    chunk_list = list(chunks)
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform([c.text for c in chunk_list])
    return RagIndex(vectorizer=vectorizer, matrix=matrix, chunks=chunk_list)


def save_index(index: RagIndex, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.pkl"
    with path.open("wb") as f:
        pickle.dump(index, f)
    return path


def build_index_from_dir(data_dir: Path, out_dir: Path) -> RagIndex:
    texts = load_texts(data_dir)
    chunks: List[Chunk] = []
    for text, source in texts:
        chunks.extend(chunk_text(text, source))
    if not chunks:
        raise ValueError(f"No .txt/.md files found in {data_dir}")
    index = build_index(chunks)
    save_index(index, out_dir)
    return index
