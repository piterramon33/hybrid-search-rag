"""Command line: `hybrid-rag ingest`, `hybrid-rag ask "question"`, `hybrid-rag serve`."""

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hybrid-rag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="chunk DOCS_DIR, embed into Pinecone, rebuild BM25")
    p_ingest.add_argument("--force", action="store_true", help="re-embed every chunk")

    p_ask = sub.add_parser("ask", help="answer a question with verified citations")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=None)
    p_ask.add_argument("--json", action="store_true", help="print the full verification report")

    p_serve = sub.add_parser("serve", help="run the FastAPI service")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("hybrid_search_rag.api:app", host=args.host, port=args.port)
        return 0

    from .config import get_settings
    from .pipeline import build_pipeline

    pipeline = build_pipeline(get_settings())

    if args.command == "ingest":
        stats = pipeline.ingest(force=args.force)
        print(json.dumps(stats.__dict__, indent=2))
        return 0

    out = pipeline.answer(args.question, args.top_k)
    r = out.result
    if args.json:
        from dataclasses import asdict

        print(json.dumps(asdict(r), indent=2, ensure_ascii=False))
        return 0

    print(r.answer, end="\n\n")
    print("Sources:")
    for i, s in enumerate(out.sources, start=1):
        print(f"  [{i}] {s.chunk.source} > {s.chunk.section or s.chunk.title}  (rerank {s.score:.3f})")
    bad = [c for c in r.claims if c.status == "unsupported"]
    weak = [c for c in r.claims if c.status == "weak"]
    print(
        f"\nVerification: {len(r.claims)} claims, {len(weak)} weak, {len(bad)} unsupported"
        f" -> {'VERIFIED' if r.verified else 'NOT VERIFIED'}"
    )
    for c in bad:
        print(f"  unsupported: {c.claim[:120]}")
    return 0 if r.verified else 2


if __name__ == "__main__":
    sys.exit(main())
