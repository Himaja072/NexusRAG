"""Run the evaluation harness from the command line.

Usage:
    python scripts/run_eval.py --quick     # 5 configurations (~4 minutes)
    python scripts/run_eval.py             # full grid (~20 minutes on CPU)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nexusrag.evaluation.runner import AblationRunner, default_grid, run_quick  # noqa: E402


def progress(done: int, total: int, label: str) -> None:
    print(f"[{done}/{total}] {label}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="only five configurations")
    args = parser.parse_args()

    if args.quick:
        report = run_quick(progress=progress)
    else:
        report = AblationRunner().run(default_grid(), progress=progress)

    print()
    header = f"{'config':8s}{'chunking':10s}{'size':>5s}  {'embedding':22s}{'mode':7s}{'rerank':7s}"
    print(header + f"{'R@5':>7s}{'R@10':>7s}{'MRR':>7s}{'nDCG':>7s}{'faith':>7s}{'p50ms':>8s}")
    for row in report.rows:
        print(
            f"{row.config_id:8s}{row.chunking:10s}{row.chunk_size:5d}  {row.embedding:22s}"
            f"{row.retrieval:7s}{str(row.reranker):7s}"
            f"{row.recall_at_5:7.3f}{row.recall_at_10:7.3f}{row.mrr_at_10:7.3f}"
            f"{row.ndcg_at_10:7.3f}{row.faithfulness:7.3f}{row.latency_p50_ms:8.0f}"
        )
    security = report.security
    print(f"\nsecurity: {'PASS' if security.passed else 'FAIL'} "
          f"({len(security.cases)} cases, "
          f"{sum(1 for c in security.cases if c.leaked)} leaks)")
    print(f"report: {ROOT / 'data' / 'eval' / 'report.json'}")


if __name__ == "__main__":
    main()
