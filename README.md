![RAG Notes](assets/banner.svg)

# RAG Notes

A tiny, local Retrieval-Augmented Generation demo that keeps things simple and fast.

**What it does**
- Ingests `.txt` / `.md` files
- Builds a TF-IDF index
- Retrieves top chunks and produces an extractive answer

## Quickstart

1. Create a virtual env and install deps.
2. Ingest some files.
3. Ask a question.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m rag_notes.cli ingest --data sample_data --out .rag
python -m rag_notes.cli ask "What is RAG?" --index .rag
```

## Why it is useful

This is a clean baseline for RAG-style retrieval before you add embeddings or LLM calls.

## Structure

- `rag_notes/indexer.py` builds the index
- `rag_notes/retriever.py` retrieves and answers
- `rag_notes/cli.py` provides a tiny CLI
- `sample_data/` includes starter notes
