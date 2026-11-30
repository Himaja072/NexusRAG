"""Command line entry point: ``nexusrag <command>``."""

from __future__ import annotations

import argparse
import json
import sys

from nexusrag import __version__


def _service():
    from nexusrag.service import get_service

    return get_service()


def cmd_index(args: argparse.Namespace) -> int:
    service = _service()
    bundle = service.ensure_index(force=args.force)
    info = service.system_info()
    print(json.dumps({"documents": len(bundle.documents), "chunks": len(bundle.chunks), **info}, indent=2))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from nexusrag.models import Role

    answer = _service().query(args.question, Role(args.role), top_k=args.top_k)
    print(answer.answer)
    if answer.citations:
        print("\nSources")
        for citation in answer.citations:
            print(f"  [{citation.marker}] {citation.doc_title} p.{citation.page}")
    report = answer.guardrails
    print(
        f"\nconfidence={report.confidence:.3f} refused={report.refused} "
        f"faithfulness={report.faithfulness} latency={answer.latency_ms:.0f}ms"
    )
    return 0 if not report.refused else 2


def cmd_eval(args: argparse.Namespace) -> int:
    from nexusrag.evaluation.runner import AblationRunner, default_grid, run_quick

    def progress(done: int, total: int, label: str) -> None:
        print(f"[{done}/{total}] {label}", flush=True)

    report = run_quick(progress=progress) if args.quick else AblationRunner().run(
        default_grid(), progress=progress
    )
    print(f"\n{report.test_set_size} pairs, {len(report.rows)} configurations")
    print(f"security suite: {'PASS' if report.security.passed else 'FAIL'}")
    print(f"report written to {args.output or 'data/eval/report.json'}")
    return 0 if report.security.passed else 1


def cmd_corpus(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for script in ("build_corpus.py", "build_eval_set.py", "make_users.py"):
        subprocess.run([sys.executable, str(root / "scripts" / script)], check=True)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("nexusrag.api.main:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nexusrag", description="Evaluated, secure enterprise RAG")
    parser.add_argument("--version", action="version", version=f"nexusrag {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="build the retrieval index")
    index.add_argument("--force", action="store_true")
    index.set_defaults(func=cmd_index)

    ask = sub.add_parser("ask", help="ask a single question")
    ask.add_argument("question")
    ask.add_argument("--role", default="employee", choices=["employee", "hr", "finance", "admin"])
    ask.add_argument("--top-k", type=int, default=None)
    ask.set_defaults(func=cmd_ask)

    evaluate = sub.add_parser("eval", help="run the evaluation lab")
    evaluate.add_argument("--quick", action="store_true")
    evaluate.add_argument("--output", default=None)
    evaluate.set_defaults(func=cmd_eval)

    corpus = sub.add_parser("corpus", help="regenerate the demo corpus, gold set and users")
    corpus.set_defaults(func=cmd_corpus)

    serve = sub.add_parser("serve", help="run the FastAPI backend")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=12001)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
