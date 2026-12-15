"""Benchmark command line.

    python -m apps.benchmark run [exp1 ... exp6] [--profile full]
    python -m apps.benchmark report
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from benchmarks.harness.context import Context
from benchmarks.harness.recorder import RESULTS, Recorder

PROFILES = Path(__file__).resolve().parents[2] / "benchmarks" / "profiles"
EXPERIMENTS = {"exp1": "exp1_scheduling", "exp2": "exp2_concurrency", "exp3": "exp3_lifecycle",
               "exp4": "exp4_failures", "exp5": "exp5_streaming", "exp6": "exp6_admission"}


async def run_experiment(name: str, profile_name: str, results_root: Path) -> Path:
    profile: dict[str, Any] = yaml.safe_load((PROFILES / f"{profile_name}.yaml").read_text(encoding="utf-8"))
    params = profile["experiments"][name]
    module = importlib.import_module(f"benchmarks.experiments.{EXPERIMENTS[name]}")
    rec = Recorder(EXPERIMENTS[name], profile_name, {"common": profile["common"], **params}, profile["seed"],
                   results_root)
    scratch = Path(tempfile.mkdtemp(prefix=f"forge-{name}-"))
    try:
        summary = await module.run(Context(params, profile["common"], profile["seed"], rec, scratch))
    except BaseException as e:
        # Raw data so far is kept, and marked incomplete; the gateway logs stay in ``scratch``.
        rec.close(None, error=f"{type(e).__name__}: {e}")
        print(f"{name} failed; gateway logs are in {scratch}")
        raise
    rec.close(summary)
    shutil.rmtree(scratch, ignore_errors=True)
    return rec.dir


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m apps.benchmark")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run experiments and save raw data")
    r.add_argument("experiments", nargs="*", metavar="EXPERIMENT", help=f"{', '.join(EXPERIMENTS)} (default: all)")
    r.add_argument("--profile", default="full", choices=sorted(p.stem for p in PROFILES.glob("*.yaml")))
    r.add_argument("--results", type=Path, default=None, help="default: benchmarks/results (smoke: .../_scratch)")
    sub.add_parser("report", help="rebuild docs/benchmarks from the newest complete full-profile runs")
    args = ap.parse_args()
    if args.command == "report":
        from benchmarks.report import build
        build()
        return
    unknown = set(args.experiments) - set(EXPERIMENTS)
    if unknown:
        ap.error(f"unknown experiment(s): {', '.join(sorted(unknown))}")
    root = args.results or (RESULTS if args.profile == "full" else RESULTS / "_scratch")
    failed = []
    for name in args.experiments or EXPERIMENTS:
        print(f"{name} ({args.profile})", flush=True)
        try:
            print(f"  saved to {asyncio.run(run_experiment(name, args.profile, root)).name}", flush=True)
        except Exception as e:  # the other experiments do not depend on this one
            failed.append(name)
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
