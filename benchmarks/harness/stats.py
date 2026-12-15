"""Summary statistics over raw request records (plain dicts, as saved to disk)."""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any, Iterable, Sequence


def percentile(xs: Sequence[float], q: float) -> float | None:
    """Linear interpolation between closest ranks; None for no data."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def describe(xs: Iterable[float | None]) -> dict[str, float | int | None]:
    v = [x for x in xs if x is not None]
    if not v:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "min": None, "max": None}
    return {"n": len(v), "mean": statistics.fmean(v), "p50": percentile(v, 0.5), "p95": percentile(v, 0.95),
            "p99": percentile(v, 0.99), "min": min(v), "max": max(v)}


def summarise(records: Sequence[dict[str, Any]], duration_s: float) -> dict[str, Any]:
    """Latency covers successful requests only; refusals are fast and would flatter it.

    Throughput counts completions inside the measurement window, not the ones
    that finish while the load generator drains.
    """
    ok = [r for r in records if r["outcome"] == "success"]
    done = [r for r in ok if r["end_s"] <= duration_s]
    n = len(records)
    return {
        "requests": n,
        "success": len(ok),
        "outcomes": dict(Counter(r["outcome"] for r in records)),
        "error_codes": dict(Counter(r["code"] for r in records if r["code"])),
        "success_rate": len(ok) / n if n else None,
        "throughput_rps": len(done) / duration_s,
        "output_tokens_per_s": sum(r["completion_tokens"] or 0 for r in done) / duration_s,
        "latency_s": describe(r["total_s"] for r in ok),
        "ttft_s": describe(r["ttft_s"] for r in ok),
        "queue_wait_s": describe((r.get("server") or {}).get("queue_wait_s") for r in ok),
        "inference_s": describe((r.get("server") or {}).get("inference_s") for r in ok),
        "rejection_latency_s": describe(r["total_s"] for r in records if r["outcome"] == "rejected"),
        "outside_server_s": describe(_outside(r) for r in ok),
        "send_lag_s": describe(r["send_lag_s"] for r in records),
        "retried": sum(1 for r in records if ((r.get("server") or {}).get("attempts") or 1) > 1),
    }


def _outside(r: dict[str, Any]) -> float | None:
    """Time between sending and the last byte that the gateway does not account for."""
    s = r.get("server")
    return r["wire_s"] - s["duration_s"] if s else None


def generator_limited(summary: dict[str, Any]) -> bool:
    """True if the load generator (or the network) added enough delay to distort the latencies."""
    out, lat = summary["outside_server_s"]["p95"], summary["latency_s"]["p95"]
    return out is not None and out > max(0.02, 0.1 * lat)


def across(values: Iterable[float | None]) -> dict[str, float | int | None]:
    """Median and range over repeated trials."""
    v = [x for x in values if x is not None]
    if not v:
        return {"median": None, "min": None, "max": None, "trials": 0}
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "trials": len(v)}
