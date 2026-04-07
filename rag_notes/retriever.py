from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .indexer import Chunk, RagIndex


@dataclass
class Match:
    score: float
    chunk: Chunk


def load_index(index_dir: Path) -> RagIndex:
    path = index_dir / "index.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Index not found at {path}")
    with path.open("rb") as f:
        return pickle.load(f)


def search(index: RagIndex, question: str, top_k: int = 3) -> List[Match]:
    query_vec = index.vectorizer.transform([question])
    scores = cosine_similarity(query_vec, index.matrix).flatten()
    if scores.size == 0:
        return []

    top_indices = np.argsort(scores)[::-1][:top_k]
    matches = [Match(score=float(scores[i]), chunk=index.chunks[i]) for i in top_indices]
    return matches


def _sentence_split(text: str) -> List[str]:
    sentences = []
    current = []
    for char in text:
        current.append(char)
        if char in {".", "!", "?"}:
            sentence = "".join(current).strip()
            if sentence:
                sentences.append(sentence)
            current = []
    tail = "".join(current).strip()
    if tail:
        sentences.append(tail)
    return sentences


def extractive_answer(matches: List[Match], max_sentences: int = 3) -> str:
    if not matches:
        return "I couldn't find relevant notes yet. Try ingesting more files."

    sentences: List[str] = []
    for match in matches:
        for sentence in _sentence_split(match.chunk.text):
            sentences.append(sentence)
            if len(sentences) >= max_sentences:
                break
        if len(sentences) >= max_sentences:
            break

    return " ".join(sentences)
