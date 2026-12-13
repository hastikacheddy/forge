"""Gateway-level Prometheus metrics (initial set; Milestone 6 extends this).

Each app instance owns its own ``CollectorRegistry`` so tests can build
several apps in one process without duplicate-registration errors.

Queue wait and inference time are separate histograms, never summed into one.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
TOKEN_BUCKETS = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1)


class GatewayMetrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests_total = Counter("forge_requests_total", "Chat completion requests by outcome",
                                      ["model", "status"], registry=r)
        self.active_requests = Gauge("forge_active_requests", "Requests currently being served",
                                     ["model"], registry=r)
        self.queue_wait = Histogram("forge_queue_wait_seconds", "Time from admission to execution start",
                                    ["model"], buckets=LATENCY_BUCKETS, registry=r)
        self.ttft = Histogram("forge_time_to_first_token_seconds", "Request receipt to first content token",
                              ["model"], buckets=LATENCY_BUCKETS, registry=r)
        self.inter_token = Histogram("forge_inter_token_latency_seconds", "Gap between streamed tokens",
                                     ["model"], buckets=TOKEN_BUCKETS, registry=r)
        self.inference_duration = Histogram("forge_inference_duration_seconds",
                                            "Execution start to completion (excludes queue wait)",
                                            ["model"], buckets=LATENCY_BUCKETS, registry=r)
        self.e2e_duration = Histogram("forge_request_duration_seconds", "End-to-end request duration",
                                      ["model"], buckets=LATENCY_BUCKETS, registry=r)
        self.output_tokens = Counter("forge_output_tokens_total", "Generated tokens", ["model"], registry=r)
        self.timeouts = Counter("forge_request_timeouts_total", "Requests that exceeded their deadline",
                                ["model"], registry=r)
        self.rejections = Counter("forge_request_rejections_total", "Requests rejected before execution",
                                  ["reason"], registry=r)
