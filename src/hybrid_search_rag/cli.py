"""Command line: `hybrid-rag ingest`, `ask "question"`, `serve`, `eval`, `fusion-sweep`."""

import argparse
import ipaddress
import json
import os
import sys
from pathlib import Path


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

    p_eval = sub.add_parser("eval", help="score retrieval and answers on a labelled question set")
    p_eval.add_argument("--cases", type=Path, default=None, help="JSONL question set")
    p_eval.add_argument("--k", default="1,3,5", help="cutoffs for hit@k and recall@k (default 1,3,5)")
    p_eval.add_argument(
        "--retrieval-only", action="store_true", help="skip Claude: only Cohere and Pinecone calls"
    )
    p_eval.add_argument("--repeats", type=int, default=1, help="answers per question, to see variance")
    p_eval.add_argument("--out", type=Path, help="write the full report with per-question rankings as JSON")
    p_eval.add_argument(
        "--min-hit1", type=_share, help="fail (exit 3) if reranked hit@1 is below this share, 0-1"
    )
    p_eval.add_argument("--min-mrr", type=_share, help="fail (exit 3) if reranked MRR is below this, 0-1")

    p_sweep = sub.add_parser(
        "fusion-sweep", help="re-fuse a saved eval report under other RRF weights (no API calls)"
    )
    p_sweep.add_argument("--report", type=Path, required=True, help="JSON from `hybrid-rag eval --out`")
    p_sweep.add_argument(
        "--sparse-weights", default=None, help="comma-separated sparse weights (dense is held at 1)"
    )
    p_sweep.add_argument("--rrf-k", default=None, help="comma-separated rrf_k values (default: the report's)")
    p_sweep.add_argument("--k", default="1,3,5", help="cutoffs for hit@k (default 1,3,5)")

    args = parser.parse_args(argv)

    if args.command == "serve":
        return _serve(args)

    from .config import get_settings
    from .pipeline import build_pipeline

    if args.command == "eval":
        return _run_eval(args, get_settings, build_pipeline)
    if args.command == "fusion-sweep":
        return _run_fusion_sweep(args, get_settings)

    pipeline = build_pipeline(get_settings(), generate=args.command != "ingest")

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


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _serve(args) -> int:
    import uvicorn

    from .config import NO_API_KEY, Settings, auth_unconfigured

    # A fresh Settings: nothing may have cached the settings before the app reads them.
    if auth_unconfigured(Settings()):
        if not _is_loopback(args.host):
            print(f"serve: refusing to listen on {args.host}. {NO_API_KEY}", file=sys.stderr)
            return 1
        # Only this machine can connect, so serving without a key is the local-dev default.
        os.environ["ALLOW_UNAUTHENTICATED"] = "true"
        print(f"serve: no RAG_API_KEY set; serving without a key on {args.host} only.", file=sys.stderr)
    uvicorn.run("hybrid_search_rag.api:app", host=args.host, port=args.port)
    return 0


def _share(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def _run_eval(args, get_settings, build_pipeline) -> int:
    from .evaluation import (
        DEFAULT_CASES,
        EvalSetError,
        check_thresholds,
        format_report,
        load_cases,
        run_eval,
    )

    gated = args.min_hit1 is not None or args.min_mrr is not None
    try:
        ks = [int(k) for k in args.k.split(",") if k.strip()]
        if args.min_hit1 is not None and 1 not in ks:
            ks = [1, *ks]
        cases = load_cases(args.cases or DEFAULT_CASES)
        pipeline = build_pipeline(get_settings(), generate=not args.retrieval_only)

        def progress(n, result):
            status = "error" if result.error else "ok"
            print(f"[{n}/{len(cases)}] {result.id}: {status}", file=sys.stderr, flush=True)

        report = run_eval(
            pipeline,
            cases,
            ks=ks,
            generate=not args.retrieval_only,
            repeats=args.repeats,
            progress=progress,
        )
    except (EvalSetError, ValueError, OSError) as e:
        print(f"eval: {e}", file=sys.stderr)
        return 1

    summary = report.to_dict()
    print(format_report(report, summary["summary"]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nFull report: {args.out}")
    if gated:
        failures = check_thresholds(summary["summary"], args.min_hit1, args.min_mrr)
        if failures:
            print("\nRetrieval check FAILED:", *failures, sep="\n  - ", file=sys.stderr)
            return 3
        print("\nRetrieval check passed.")
    return 0


def _numbers(text: str | None, cast):
    return [cast(x) for x in text.split(",") if x.strip()] if text else None


def _run_fusion_sweep(args, get_settings) -> int:
    """Offline: reads the saved report and the local chunk store; builds no API clients."""
    from .fusion_sweep import DEFAULT_SPARSE_WEIGHTS, SweepError, format_sweep, sweep
    from .store import ChunkStore

    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        store = ChunkStore(get_settings().chunk_store_path)
        if not len(store):
            raise SweepError("the chunk store is empty: run `hybrid-rag ingest` first")
        rows = sweep(
            report,
            {c.id: c for c in store.all()},
            sparse_weights=_numbers(args.sparse_weights, float) or DEFAULT_SPARSE_WEIGHTS,
            rrf_ks=_numbers(args.rrf_k, int),
            ks=_numbers(args.k, int) or (1, 3, 5),
        )
    except (SweepError, ValueError, KeyError, OSError) as e:
        print(f"fusion-sweep: {e}", file=sys.stderr)
        return 1
    print(format_sweep(rows, report, source=str(args.report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
