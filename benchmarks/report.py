"""Build ``docs/benchmarks/results.md`` and its charts from saved runs. No number here is typed by hand.

    python -m apps.benchmark report

Uses the newest complete run of each experiment with the ``full`` profile. Values are medians over
repeated trials with the range in brackets, unless a table says otherwise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from benchmarks.harness.recorder import RESULTS, read_jsonl
from benchmarks.harness.stats import across
from forge_core.config import REPO_ROOT

OUT = REPO_ROOT / "docs" / "benchmarks"
NAMES = {"exp1_scheduling": "Experiment 1: scheduling policies", "exp2_concurrency": "Experiment 2: concurrency",
         "exp3_lifecycle": "Experiment 3: model lifecycle", "exp4_failures": "Experiment 4: failure recovery",
         "exp5_streaming": "Experiment 5: streaming", "exp6_admission": "Experiment 6: admission control"}
Cell = dict[str, Any]


# ------------------------------------------------------------------ data access
def latest_runs(root: Path = RESULTS) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for d in sorted(p for p in root.iterdir() if (p / "metadata.json").is_file()):
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        if meta.get("completed") and meta.get("profile") == "full" and (d / "summary.json").is_file():
            runs[meta["experiment"]] = d
    return runs


def get(c: Cell, path: str) -> Any:
    for k in path.split("."):
        c = c[k] if c is not None else None  # type: ignore[assignment]
    return c


def pick(cells: Iterable[Cell], **match: Any) -> list[Cell]:
    return [c for c in cells if all(c[k] == v for k, v in match.items())]


def trials(cells: Iterable[Cell], path: str) -> dict[str, Any]:
    return across(get(c, path) for c in cells)


def unique(cells: Iterable[Cell], key: str) -> list[Any]:
    return list(dict.fromkeys(c[key] for c in cells))


# ------------------------------------------------------------------ formatting
def num(x: float | None, digits: int = 3) -> str:
    """Three significant digits, without scientific notation."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if x == 0:
        return "0"
    if isinstance(x, int):
        return f"{x:,}"
    x = float(f"{x:.{digits}g}")  # first, so that 9.999 becomes 10.0 and not 10.00
    if x.is_integer() and abs(x) < 10:
        return f"{x:.0f}"
    return f"{x:,.{max(0, digits - 1 - math.floor(math.log10(abs(x))))}f}"


def spread(a: dict[str, Any], scale: float = 1.0) -> str:
    if a["median"] is None:
        return "n/a"
    if a["trials"] == 1 or a["min"] == a["max"]:
        return num(a["median"] * scale)
    return f"{num(a['median'] * scale)} ({num(a['min'] * scale)}–{num(a['max'] * scale)})"


def dist(d: dict[str, Any], scale: float = 1.0) -> str:
    """Median and full range of individual measurements."""
    if not d["n"]:
        return "n/a"
    return f"{num(d['p50'] * scale)} ({num(d['min'] * scale)}–{num(d['max'] * scale)})"


def table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(x) for x in r) + " |" for r in rows), ""]


def counts(d: dict[str, int]) -> str:
    return ", ".join(f"{v} {k}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "none"


# ------------------------------------------------------------------ charts (static PNG; every value is also in a table)
SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")  # fixed order; assigned to entities, never to ranks
MARKERS = ("o", "s", "D", "^")


def figure(panels: int, width: float = 4.1, height: float = 3.5) -> tuple[Any, list[Any]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": GRID, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, panels, figsize=(width * panels, height), squeeze=False)
    for ax in axes[0]:
        ax.grid(True, axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    return fig, list(axes[0])


def line(ax: Any, i: int, xs: Sequence[float], stats: Sequence[dict[str, Any]], label: str, scale: float = 1.0) -> None:
    pts = [(x, s) for x, s in zip(xs, stats) if s["median"] is not None]
    x = [p[0] for p in pts]
    ax.fill_between(x, [p[1]["min"] * scale for p in pts], [p[1]["max"] * scale for p in pts], color=SERIES[i],
                    alpha=0.1, linewidth=0)
    ax.plot(x, [p[1]["median"] * scale for p in pts], color=SERIES[i], linewidth=2, marker=MARKERS[i], markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, solid_capstyle="round", solid_joinstyle="round")


def save(fig: Any, axes: list[Any], name: str, out: Path, legend: bool = True) -> list[str]:
    if legend:
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08 if legend else 0, 1, 1))
    fig.savefig(out / name, dpi=130, metadata={"Software": None})
    import matplotlib.pyplot as plt
    plt.close(fig)
    return [f"![{name.removesuffix('.png')}]({name})", ""]


# ------------------------------------------------------------------ sections
def exp1(s: Cell, run: Path, out: Path) -> list[str]:
    cells = s["cells"]
    scenarios, policies = unique(cells, "scenario"), unique(sorted(cells, key=lambda c: c["policy"]), "policy")
    title = {"one_slot": "1 slot per worker, 60% load", "two_slots": "2 slots per worker, 60% load",
             "saturated": "Saturated, 12 clients"}
    fig, axes = figure(len(scenarios))
    for ax, sc in zip(axes, scenarios):
        for i, po in enumerate(policies):
            for j, q in enumerate(("p50", "p95", "p99")):
                a = trials(pick(cells, scenario=sc, policy=po), f"latency_s.{q}")
                x = j + (i - 1) * 0.2
                ax.plot([x, x], [a["min"] * 1000, a["max"] * 1000], color=SERIES[i], linewidth=2, alpha=0.45)
                ax.plot(x, a["median"] * 1000, MARKERS[i], color=SERIES[i], markersize=8, markeredgecolor=SURFACE,
                        markeredgewidth=1.2, label=po if j == 0 else None)
        ax.set(title=title.get(sc, sc), xticks=range(3), xticklabels=["p50", "p95", "p99"], ylim=(0, None))
    axes[0].set_ylabel("end-to-end latency, ms")
    md = save(fig, axes, "exp1-latency.png", out)
    for sc in scenarios:
        rate = s["offered_rps"].get(sc)
        md += [f"**{title.get(sc, sc)}**" + (f" ({num(rate)} requests/s offered)" if rate else ""), ""]
        rows = []
        for po in policies:
            cs = pick(cells, scenario=sc, policy=po)
            shares = [sorted(c["worker_utilisation"].items()) for c in cs]
            each = " / ".join(f"{100 * across(x[k][1] for x in shares)['median']:.0f}%" for k in range(len(shares[0])))
            rows.append([f"`{po}`", spread(trials(cs, "latency_s.p50"), 1e3), spread(trials(cs, "latency_s.p95"), 1e3),
                         spread(trials(cs, "latency_s.p99"), 1e3), spread(trials(cs, "queue_wait_s.mean"), 1e3),
                         spread(trials(cs, "inference_s.p50"), 1e3), spread(trials(cs, "throughput_rps")),
                         spread(trials(cs, "success_rate"), 100), each,
                         spread(trials(cs, "other_cpu_percent"))])
        md += table(["Policy", "p50 ms", "p95 ms", "p99 ms", "Mean queue wait ms", "Inference p50 ms", "Requests/s",
                     "Success %", "Utilisation per worker", "Other programs' CPU %"], rows)
    return md


def exp2(s: Cell, run: Path, out: Path) -> list[str]:
    cells = s["cells"]
    deps, clients = unique(cells, "deployment"), unique(cells, "clients")
    label = {d: f"{w} worker{'s' if w > 1 else ''} × {t} thread{'s' if t > 1 else ''}"
             for d, w, t in {(c["deployment"], c["workers"], c["threads"]) for c in cells}}
    fig, axes = figure(3)
    deps = sorted(deps)
    for i, d in enumerate(deps):
        per = [pick(cells, deployment=d, clients=n) for n in clients]
        line(axes[0], i, clients, [trials(c, "throughput_rps") for c in per], label[d])
        line(axes[1], i, clients, [trials(c, "latency_s.p99") for c in per], label[d])
        line(axes[2], i, clients, [across(x["outcomes"].get("rejected", 0) / x["requests"] for x in c) for c in per],
             label[d], 100)
    for ax, t in zip(axes, ("Successful requests/s", "p99 latency of successful requests, s", "Refused requests, %")):
        ax.set(title=t, xlabel="concurrent clients", ylim=(0, None))
        ax.set_xscale("log", base=2)
        ax.set_xticks(clients, [str(c) for c in clients])
        ax.minorticks_off()
    md = save(fig, axes, "exp2-concurrency.png", out)
    for d in deps:
        md += [f"**{label[d]}**", ""]
        rows = []
        for n in clients:
            cs = pick(cells, deployment=d, clients=n)
            rows.append([n, spread(trials(cs, "throughput_rps")), num(trials(cs, "output_tokens_per_s")["median"]),
                         num(trials(cs, "latency_s.p50")["median"] * 1e3), spread(trials(cs, "latency_s.p99"), 1e3),
                         num(trials(cs, "waiting.max")["max"]),
                         spread(across(100 * c["outcomes"].get("rejected", 0) / c["requests"] for c in cs)),
                         sum(c["requests"] - c["success"] - c["outcomes"].get("rejected", 0) for c in cs),
                         f"{100 * trials(cs, 'utilisation')['median']:.0f}%",
                         num(trials(cs, "cpu_percent.mean")["median"]), num(trials(cs, "workers_rss_mb.max")["max"]),
                         num(trials(cs, "outside_server_s.p95")["max"] * 1e3)])
        md += table(["Clients", "Requests/s", "Tokens/s", "p50 ms", "p99 ms", "Max waiting", "Refused %",
                     "Other failures", "Slot utilisation", "Host CPU %", "Workers' RSS MB", "Outside gateway p95 ms"], rows)
    return md + ["Refused clients wait 0.25 s and try again, so the refused share depends on that wait. *Outside gateway* is "
                 "the worst trial's p95 of time spent in the load generator and the network.", ""]


def exp3(s: Cell, run: Path, out: Path) -> list[str]:
    u, r = s["load_unload"], s["replacement"]
    md = [f"**Load and unload**, {s['cycles']} cycles, one worker. Median (range).", ""]
    md += table(["Measure", "Value"], [
        ["Load, request to ready", dist(u["load_s"]) + " s"],
        ["of which: in the worker (import PyTorch, verify checksums, read the weights)", dist(u["worker_load_s"]) + " s"],
        ["of which: everything else (check the registry, start the Python process, connect)", dist(u["process_start_s"]) + " s"],
        ["Unload, including process exit", dist(u["unload_s"]) + " s"],
        ["Worker memory after loading (RSS)", dist(u["worker_rss_mb"]) + " MB"],
        ["Drop in the host's free memory on loading", dist(u["used_by_load_mb"]) + " MB"],
        ["Rise in the host's free memory on unloading", dist(u["released_mb"]) + " MB"],
        ["Worker process gone after every unload", "yes" if s["all_worker_processes_gone"] else "**no**"]])
    rows = [x for x in read_jsonl(run / "requests.jsonl.gz") if x.get("phase") == "replacement"]
    swaps = [x for x in read_jsonl(run / "events.jsonl.gz") if x["kind"] == "replacement"]
    fig, (ax,) = figure(1, 9, 3.2)
    for i, w in enumerate(swaps):
        ax.axvspan(w["start_s"], w["switched_s"] + (w["old_workers_gone_after_s"] or 0), color=SERIES[1], alpha=0.15,
                   linewidth=0, label="switch in progress" if i == 0 else None)
    ok = [x for x in rows if x["outcome"] == "success"]
    ax.plot([x["start_s"] for x in ok], [x["total_s"] * 1000 for x in ok], "o", color=SERIES[0], markersize=3, alpha=0.5,
            markeredgewidth=0, label="successful request")
    ax.set(xlabel="seconds", ylabel="latency, ms", title="Requests while the model version is switched", ylim=(0, None))
    md += save(fig, [ax], "exp3-replacement.png", out)
    md += [f"**Version switch under load**, {r['swaps']} switches, 2 workers, constant load from 4 clients.", ""]
    md += table(["Measure", "During a switch", "Otherwise"], [
        ["Requests", r["during"]["requests"], r["outside"]["requests"]],
        ["Failed", r["during"]["requests"] - r["during"]["success"], r["outside"]["requests"] - r["outside"]["success"]],
        *([f"{q} latency, ms", num(r["during"]["latency_s"][q] * 1e3), num(r["outside"]["latency_s"][q] * 1e3)]
          for q in ("p50", "p95", "p99"))])
    md += [f"New version ready after {dist(r['switch_took_s'])} s; old workers gone "
           f"{dist(r['old_workers_gone_after_s'])} s after that. Workers' total RSS: median "
           f"{num(r['workers_rss_mb']['p50'])} MB, peak {num(r['workers_rss_mb']['max'])} MB.", ""]
    return md


def exp4(s: Cell, run: Path, out: Path) -> list[str]:
    k, h, c = s["worker_kill"], s["worker_hang"], s["crash_retry"]
    inv, lf, q, m, cc = (s[x] for x in ("invalid_checkpoint", "load_failure", "queue_saturation", "malformed_requests",
                                        "client_cancellation"))
    md = [f"**Worker killed under load** ({k['kills']} kills, real model, 2 workers, 4 clients). Detected after "
          f"{dist(k['detection_s'], 1e3)} ms; the worker was serving again after {dist(k['recovery_s'])} s. "
          f"{k['lost']} of {k['requests']} requests were lost ({counts(k['error_codes'])}); {k['retried']} were retried.", ""]
    rows = []
    for title, f in ((f"Hang (stall timeout {h['stall_timeout_s']} s)", h), ("Crash", c)):
        for v in ("before_first_token", "mid_stream"):
            x = f[v]
            rows.append([title, v.replace("_", " "), x["n"], counts(x["outcomes"]), counts(x["codes"]),
                         num(x["attempts"]["max"]), dist(x["client_total_s"]), dist(x["recovery_s"])])
    md += ["**Worker faults at a known token** (fake backend). Median (range).", ""]
    md += table(["Fault", "When", "n", "Client saw", "Error", "Attempts", "Client waited, s", "All workers ready again, s"], rows)
    md += ["**Other faults.** Median (range).", ""]
    md += table(["Fault", "n", "Response", "Reported after", "Effect on other requests"], [
        ["Damaged checkpoint (real model)", inv["n"], counts(inv["codes"]), dist(inv["detection_s"], 1e3) + " ms",
         f"{'none' if inv['other_model_still_serves'] else '**failed**'}; {inv['worker_processes_started']} workers started"],
        ["Model cannot load", lf["load"]["n"], counts(lf["load"]["codes"]), dist(lf["load"]["reported_after_s"]) + " s",
         "none" if lf["load"]["other_requests_ok"] else "**failed**"],
        ["Version switch to a model that cannot load", lf["replace"]["n"], counts(lf["replace"]["codes"]),
         dist(lf["replace"]["reported_after_s"]) + " s",
         "none; old version kept serving" if lf["replace"]["other_requests_ok"] else "**failed**"],
        [f"Burst of {q['burst_size']} requests into 2 slots + 16 queue places", q["bursts"], counts(q["outcomes"]),
         dist(q["rejection_latency_s"], 1e3) + " ms", f"accepted ones all finished; drained in {dist(q['drained_after_s'])} s"],
        ["Client leaves while its request runs", cc["running"]["n"], "generation stopped",
         dist(cc["running"]["slot_released_after_s"], 1e3) + " ms until the slot was free", "none"],
        ["Client leaves while its request is queued", cc["queued"]["n"],
         "left the queue" if cc["queued"]["before_other_finished"] else "**stayed in the queue**",
         dist(cc["queued"]["left_queue_after_s"], 1e3) + " ms",
         "none" if cc["queued"]["other_request_unaffected"] else "**failed**"]])
    md += [f"**Malformed requests.** {m['completed_by_a_worker']} were executed by a worker; the next valid request: "
           f"{m['next_request']}.", ""]
    md += table(["Case", "Status", "Code", "p50 ms", "Max ms"], [
        [n.replace("_", " "), counts(x["statuses"]).split(" ", 1)[1], counts(x["codes"]).split(" ", 1)[1],
         num(x["took_s"]["p50"] * 1e3), num(x["took_s"]["max"] * 1e3)] for n, x in m["cases"].items()])
    return md


def exp5(s: Cell, run: Path, out: Path) -> list[str]:
    g = s["grid"]
    md = []
    fig, axes = figure(3)
    for i, length in enumerate(unique(g, "prompt")):
        clients = unique(g, "clients")
        tokens = pick(g, prompt=length)[0]["prompt_tokens"]["p50"]
        for ax, path in zip(axes, ("ttft_s.p50", "gap_ms.p50", "latency_s.p50")):
            line(ax, i, clients, [trials(pick(g, prompt=length, clients=n), path) for n in clients],
                 f"{length} prompt ({num(tokens)} tokens)", 1 if path.startswith("gap") else 1e3)
    for ax, t in zip(axes, ("Time to first token, median ms", "Gap between tokens, median ms", "Total time, median ms")):
        ax.set(title=t, xlabel="concurrent clients (2 workers)", ylim=(0, None))
        ax.set_xscale("log", base=2)
        ax.set_xticks(clients, [str(c) for c in clients])
        ax.minorticks_off()
    md += save(fig, axes, "exp5-streaming.png", out)
    rows = []
    for length in unique(g, "prompt"):
        for n in unique(g, "clients"):
            cs = pick(g, prompt=length, clients=n)
            rows.append([length, n, spread(trials(cs, "ttft_s.p50"), 1e3), spread(trials(cs, "ttft_s.p95"), 1e3),
                         spread(trials(cs, "gap_ms.p50")), spread(trials(cs, "gap_ms.p95")),
                         spread(trials(cs, "latency_s.p50"), 1e3)])
    md += table(["Prompt", "Clients", "First token p50 ms", "First token p95 ms", "Gap p50 ms", "Gap p95 ms",
                 "Total p50 ms"], rows)
    d = s["delivery"]
    md += ["**Streamed or not**, one request at a time. Median (range), ms.", ""]
    md += table(["", "First output", "Total"], [[n.replace("_", " "), dist(x["first_output_s"], 1e3), dist(x["total_s"], 1e3)]
                                                for n, x in d.items()])
    md += ["**Where the client's time goes**, 16-token request. Median (range), ms.", ""]
    md += table(["Client", "Seen by client", "Inside the gateway", "Difference"], [
        [n.replace("_", " "), dist(x["client_total_s"], 1e3), dist(x["server_total_s"], 1e3),
         dist(x["outside_server_s"], 1e3)] for n, x in s["connection"].items()])
    x = s["disconnect"]
    md += [f"**Client leaves mid-stream** ({x['n']} times, after 5 tokens of a 200-token request, real model). "
           f"{x['cancelled_in_worker']} generations were cancelled in the worker, after {dist(x['tokens_generated'])} "
           f"tokens. The slot was free after {dist(x['slot_released_after_s'], 1e3)} ms.", ""]
    return md


def exp6(s: Cell, run: Path, out: Path) -> list[str]:
    o = s["overload"]
    cells = o["cells"]
    arms, loads = ["unprotected", "queue_bound", "admission"], unique(cells, "load_factor")
    label = {"unprotected": "no protection", "queue_bound": "queue limit 16",
             "admission": f"admission control, {o['max_in_flight']} in flight"}
    fig, axes = figure(3)
    for i, a in enumerate(arms):
        per = [pick(cells, arm=a, load_factor=x) for x in loads]
        line(axes[0], i, loads, [trials(c, "within_target_rps") for c in per], label[a])
        line(axes[1], i, loads, [trials(c, "latency_s.p95") for c in per], label[a])
        line(axes[2], i, loads, [trials(c, "waiting.max") for c in per], label[a])
    for ax, t in zip(axes, (f"Answers within {o['target_s']} s, per second", "p95 latency of successful requests, s",
                            "Longest queue, requests")):
        ax.set(title=t, xlabel="offered load, multiple of capacity", ylim=(0, None), xticks=loads)
    md = save(fig, axes, "exp6-overload.png", out)
    md += [f"**Overload.** Measured capacity {num(o['capacity_rps'])} requests/s; deadline {o['deadline_s']} s.", ""]
    rows = []
    for x in loads:
        for a in arms:
            cs = pick(cells, arm=a, load_factor=x)
            n = sum(c["requests"] for c in cs)

            def share(k: str) -> str:
                return f"{100 * sum(c['outcomes'].get(k, 0) for c in cs) / n:.0f}%"
            rows.append([f"{x:g}×", label[a], share("success"), share("rejected"), share("timeout"),
                         spread(trials(cs, "within_target_rps")), spread(trials(cs, "latency_s.p50")),
                         spread(trials(cs, "latency_s.p95")), num(trials(cs, "waiting.max")["max"]),
                         num(trials(cs, "gateway_rss_mb.max")["max"]), num(trials(cs, "workers_rss_mb.max")["max"])])
    md += table(["Load", "Protection", "Succeeded", "Refused", "Timed out", f"Within {o['target_s']} s, per s", "p50 s",
                 "p95 s", "Longest queue", "Gateway RSS MB", "Workers' RSS MB"], rows)
    mem = s["memory"]
    md += ["**Memory pressure.** Another program takes memory in steps while 4 clients keep sending.", ""]
    if mem["skipped"]:
        return md + [f"Skipped: only {num(mem['available_mb'])} MB was free.", ""]
    rows = []
    for arm, c in mem["arms"].items():
        for st in c["steps"]:
            rows.append([f"{arm} admission control", num(st["ballast_mb"]), num(st["available_mb"]["p50"]),
                         num(c["floor_mb"]) if arm == "with" else "none", st["requests"], st["success"], st["rejected"]])
    return md + table(["Arm", "Taken MB", "Free MB (median)", "Floor MB", "Requests", "Succeeded", "Refused"], rows)


SECTIONS: dict[str, Callable[[Cell, Path, Path], list[str]]] = {
    "exp1_scheduling": exp1, "exp2_concurrency": exp2, "exp3_lifecycle": exp3, "exp4_failures": exp4,
    "exp5_streaming": exp5, "exp6_admission": exp6}

STARTS_WORKERS = {"exp3_lifecycle", "exp4_failures"}


def build(results: Path = RESULTS, out: Path = OUT) -> Path:
    runs = latest_runs(results)
    if not runs:
        raise SystemExit("no complete full-profile runs found; run `python -m apps.benchmark run` first")
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Benchmark results", "",
          "Generated by `python -m apps.benchmark report` from the raw data; do not edit by hand.",
          "Interpretation and caveats are in [`../benchmark_report.md`](../benchmark_report.md).", "",
          "Unless a table says otherwise, values are the median over repeated trials with the range over trials in "
          "brackets. Latencies cover successful requests only.", ""]
    metas = {n: json.loads((d / "metadata.json").read_text(encoding="utf-8")) for n, d in runs.items()}
    m = next(iter(metas.values()))["machine"]
    md += [f"Machine: {m['physical_cores']} cores / {m['logical_cores']} threads, {num(m['ram_total_mb'] / 1024)} GB RAM, "
           f"{m['platform']}, Python {m['python']}, PyTorch {m['packages']['torch']}.", ""]
    md += table(["Experiment", "Run", "Commit", "Minutes", "Free RAM at start", "Mains power", "Repeated trials"], [
        [NAMES[n].split(":")[0], f"`{runs[n].name}`", f"`{(x['git_commit'] or 'unknown')[:7]}`"
         + (" + local changes" if x["git_dirty"] else ""), num(x["duration_s"] / 60),
         f"{num(x['machine']['ram_available_mb_at_start'])} MB",
         {True: "yes", False: "**no**", None: "unknown"}[x["machine"]["on_mains_power"]], len(x.get("repeated", []))]
        for n, x in metas.items()])
    limit = next(iter(metas.values()))["params"]["common"].get("max_other_cpu_percent")
    md += [f"*Repeated trials*: if other programs used more than {limit}% of the CPU during a trial of Experiment 1, 2, 5 "
           "or 6 (overload), it was repeated. The discarded attempts are listed in `metadata.json` and kept in the raw data.", ""]
    for n, section in SECTIONS.items():
        md += [f"## {NAMES[n]}", ""]
        if n not in runs:
            md += ["No complete run.", ""]
            continue
        md += section(json.loads((runs[n] / "summary.json").read_text(encoding="utf-8")), runs[n], out)
        notes = metas[n]["notes"]
        if n in STARTS_WORKERS and any("other programs" in note for note in notes):
            notes = [*notes, "Workers started during this measurement count as other programs, so this is an upper limit."]
        md += ["\n>\n".join(f"> {note}" for note in notes), ""] if notes else []
    path = out / "results.md"
    path.write_text("\n".join(md).rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")
    return path
