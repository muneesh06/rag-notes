from __future__ import annotations

import argparse
from pathlib import Path

from .indexer import build_index_from_dir
from .retriever import extractive_answer, load_index, search


def ingest_cmd(args: argparse.Namespace) -> None:
    data_dir = Path(args.data).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    build_index_from_dir(data_dir, out_dir)
    print(f"Indexed notes from {data_dir}")
    print(f"Saved index to {out_dir}")


def ask_cmd(args: argparse.Namespace) -> None:
    index_dir = Path(args.index).expanduser().resolve()
    index = load_index(index_dir)
    matches = search(index, args.question, top_k=args.top_k)
    answer = extractive_answer(matches)

    print("\nAnswer")
    print(answer)

    print("\nTop matches")
    for match in matches:
        print(f"- score={match.score:.3f} | {match.chunk.source}#chunk{match.chunk.chunk_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Notes: tiny local Q&A")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index a folder of notes")
    ingest.add_argument("--data", required=True, help="Folder with .txt/.md files")
    ingest.add_argument("--out", default=".rag", help="Output index folder")
    ingest.set_defaults(func=ingest_cmd)

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("question", help="Question text")
    ask.add_argument("--index", default=".rag", help="Index folder")
    ask.add_argument("--top-k", type=int, default=3, help="Top matches")
    ask.set_defaults(func=ask_cmd)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
