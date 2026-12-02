"""Command line.

    python -m uniassist build-index [--corpus PATH]   # chunk, embed and save the index
    python -m uniassist ask "Quand ferme la bibliothèque ?"
    python -m uniassist evaluate [--output docs/eval_results_lite.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import Settings
from .logging_setup import configure_logging
from .pipeline import RAGPipeline, build_index, make_embedder


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="uniassist")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-index", help="chunk, embed and save the corpus")
    build.add_argument("--corpus", type=Path, default=None, help="JSONL file or folder of pages")
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full JSON response")
    sub.add_parser("evaluate", help="run the evaluation (see python -m uniassist.evaluate -h)",
                   add_help=False)
    args, rest = parser.parse_known_args(argv)

    settings = Settings.from_env()
    configure_logging(settings.log_level)

    if args.command == "build-index":
        index = build_index(settings, args.corpus, make_embedder(settings))
        index.save(settings.index_dir)
        print(f"Indexed {len(index)} chunks from {len({c.url for c in index.chunks})} pages -> {settings.index_dir}")
    elif args.command == "ask":
        answer = RAGPipeline.from_settings(settings).ask(args.question)
        if args.json:
            print(json.dumps(answer.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(answer.answer)
            for source in answer.sources:
                print(f"  [Source {source.number}] {source.title} - {source.url}")
    elif args.command == "evaluate":
        from .evaluate import main as evaluate_main

        evaluate_main(rest)


if __name__ == "__main__":
    main()
