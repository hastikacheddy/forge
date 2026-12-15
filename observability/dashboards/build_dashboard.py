"""Generate ``forge-overview.json`` (Grafana dashboard).

    python -m observability.dashboards.build_dashboard

The JSON is committed; a unit test fails if it is out of date or if a query
uses a metric that the gateway does not export.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).with_name("forge-overview.json")
DS = {"type": "prometheus", "uid": "forge-prometheus"}
M = 'model=~"$model"'
RATE = "$__rate_interval"


def quantile(q: float, metric: str, match: str = M) -> str:
    return f"histogram_quantile({q}, sum by (le) (rate({metric}_bucket{{{match}}}[{RATE}])))"


def rate(metric: str, by: str = "", match: str = M) -> str:
    inner = f"rate({metric}{{{match}}}[{RATE}])"
    return f"sum by ({by}) ({inner})" if by else f"sum({inner})"


OUTCOME_COLOURS = {"success": "green", "error": "red", "rejected": "orange", "timeout": "purple",
                   "client_error": "yellow", "cancelled": "gray"}


def field_config(title: str, unit: str) -> dict[str, Any]:
    defaults: dict[str, Any] = {"unit": unit, "min": 0}
    overrides: list[dict[str, Any]] = []
    if title == "Requests by outcome":
        defaults["custom"] = {"scaleDistribution": {"type": "symlog", "log": 10, "linearThreshold": 1}}
        overrides = [{"matcher": {"id": "byName", "options": name},
                      "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": colour}}]}
                     for name, colour in OUTCOME_COLOURS.items()]
    elif title == "Timeouts and retries":
        defaults["custom"] = {"axisSoftMax": 1}  # otherwise an all-zero chart is scaled to 100
    return {"defaults": defaults, "overrides": overrides}


# (title, unit, description, [(expr, legend)])
Panel = tuple[str, str, str, list[tuple[str, str]]]

ROWS: list[tuple[str, list[Panel]]] = [
    ("Traffic", [
        ("Requests by outcome", "reqps", "Logarithmic above 1 req/s, so a burst of rejections does not hide the rest",
         [(rate("forge_requests_total", "status"), "{{status}}")]),
        ("Active requests and queue depth", "short", "Active counts queued and running requests",
         [(f"sum(forge_active_requests{{{M}}})", "active"), (f"sum(forge_queue_depth{{{M}}})", "queued")]),
        ("Output tokens per second", "short", "Total generation throughput",
         [(rate("forge_output_tokens_total", "model"), "{{model}}")]),
    ]),
    ("Latency (queue time and inference time are measured separately)", [
        ("Queue wait", "s", "Time spent waiting for a worker slot; no inference time included",
         [(quantile(q, "forge_queue_wait_seconds"), f"p{int(q * 100)}") for q in (0.5, 0.95)]),
        ("Inference duration", "s", "Execution start to completion; no queue time included",
         [(quantile(q, "forge_inference_duration_seconds"), f"p{int(q * 100)}") for q in (0.5, 0.95)]),
        ("Time to first token", "s", "From request receipt, so it includes queue wait",
         [(quantile(q, "forge_time_to_first_token_seconds"), f"p{int(q * 100)}") for q in (0.5, 0.95)]),
        ("Inter-token latency", "s", "Gap between tokens as seen by the gateway",
         [(quantile(q, "forge_inter_token_latency_seconds"), f"p{int(q * 100)}") for q in (0.5, 0.95)]),
        ("Decode speed per request", "short", "Tokens per second after the first token",
         [(quantile(0.5, "forge_request_tokens_per_second"), "median")]),
        # Refusals finish in milliseconds; including them would make an overloaded gateway look fast.
        ("End-to-end duration (successful)", "s", "Request receipt to last byte, successful requests only",
         [(quantile(q, "forge_request_duration_seconds", f'{M}, status="success"'), f"p{int(q * 100)}") for q in (0.5, 0.95)]),
    ]),
    ("Workers", [
        ("Worker utilisation", "percentunit", "Share of slot time spent on requests",
         [(f"rate(forge_worker_busy_slot_seconds_total{{{M}}}[{RATE}]) / forge_worker_slots{{{M}}}",
           "{{worker_id}}")]),
        ("Worker memory (RSS)", "bytes", "From worker heartbeats",
         [(f"forge_worker_memory_rss_bytes{{{M}}}", "{{worker_id}}")]),
        ("Worker up", "short", "1 = READY or BUSY", [(f"forge_worker_up{{{M}}}", "{{worker_id}}")]),
        ("Worker restarts", "short", "Cumulative", [(f"forge_worker_restarts_total{{{M}}}", "{{worker_id}}")]),
        ("Model load duration (mean)", "s", "Time the worker spent loading the model",
         [(f"sum by (model, version) (forge_model_load_duration_seconds_sum{{{M}}})"
           f" / sum by (model, version) (forge_model_load_duration_seconds_count{{{M}}})", "{{model}} {{version}}")]),
    ]),
    ("Overload and reliability", [
        ("Rejections by reason", "reqps", "Rejected before execution",
         [(f"sum by (reason) (rate(forge_request_rejections_total[{RATE}]))", "{{reason}}")]),
        ("Timeouts and retries", "reqps", "",
         [(rate("forge_request_timeouts_total"), "deadline exceeded"),
          (rate("forge_worker_execution_timeouts_total"), "worker stalled"),
          (rate("forge_request_retries_total"), "retried")]),
        ("Circuit breaker open", "short", "1 = open",
         [(f'forge_circuit_state{{{M}, state="open"}}', "{{model}}")]),
        ("Host memory available", "bytes", "Whole machine, not only FORGE",
         [("forge_system_memory_available_bytes", "available")]),
        ("Host CPU", "percent", "Whole machine, not only FORGE", [("forge_system_cpu_percent", "cpu")]),
    ]),
]


def build() -> dict[str, Any]:
    panels: list[dict[str, Any]] = []
    y, pid = 0, 1
    for title, items in ROWS:
        panels.append({"id": pid, "type": "row", "title": title, "collapsed": False, "panels": [],
                       "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}})
        pid, y = pid + 1, y + 1
        for i, (name, unit, desc, targets) in enumerate(items):
            panels.append({
                "id": pid, "type": "timeseries", "title": name, "description": desc, "datasource": DS,
                "gridPos": {"h": 8, "w": 8, "x": (i % 3) * 8, "y": y + (i // 3) * 8},
                "fieldConfig": field_config(name, unit),
                "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
                "targets": [{"refId": chr(65 + j), "datasource": DS, "expr": expr, "legendFormat": legend}
                            for j, (expr, legend) in enumerate(targets)],
            })
            pid += 1
        y += ((len(items) + 2) // 3) * 8
    return {
        "uid": "forge-overview", "title": "FORGE overview", "tags": ["forge"], "schemaVersion": 39, "version": 1,
        "editable": True, "refresh": "5s", "time": {"from": "now-15m", "to": "now"}, "timezone": "browser",
        "templating": {"list": [{
            "name": "model", "label": "Model", "type": "query", "datasource": DS, "includeAll": True, "multi": True,
            "allValue": ".*", "current": {"text": "All", "value": "$__all"}, "refresh": 2,
            "query": {"query": "label_values(forge_queue_depth, model)", "refId": "model"},
        }]},
        "panels": panels,
    }


def render() -> str:
    return json.dumps(build(), indent=2) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
