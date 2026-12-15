"""Request-level Prometheus metrics recorded by the gateway.

Each app instance owns its own ``CollectorRegistry`` so tests can build
several apps in one process without duplicate-registration errors.

Queue wait and inference time are separate histograms, never summed into one.

``model`` labels are always ids of known models or ``"unknown"`` (never the raw
string sent by a client), so clients cannot create unbounded time series.
State owned by the control plane (queues, workers, memory) is exported by
``ControlPlaneCollector``.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
TOKEN_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1)
RATE_BUCKETS = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500, 750, 1000, 2000)
LOAD_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 30, 60, 120)

UNKNOWN_MODEL = "unknown"
# Every value of the ``status`` label; pre-created so failure ratios are defined from the first scrape.
STATUSES = ("success", "error", "rejected", "timeout", "cancelled", "client_error")


class GatewayMetrics:
    def __init__(self) -> None:
        r = self.registry = CollectorRegistry()
        self.requests_total = Counter("forge_requests_total", "Chat completion requests by outcome",
                                      ["model", "status"], registry=r)
        self.active_requests = Gauge("forge_active_requests", "Requests in the gateway (queued or running)",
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
        self.e2e_duration = Histogram("forge_request_duration_seconds", "End-to-end request duration by outcome",
                                      ["model", "status"], buckets=LATENCY_BUCKETS, registry=r)
        self.output_tokens = Counter("forge_output_tokens_total", "Generated tokens", ["model"], registry=r)
        self.tokens_per_second = Histogram("forge_request_tokens_per_second",
                                           "Per-request decode speed after the first token (2+ tokens)",
                                           ["model"], buckets=RATE_BUCKETS, registry=r)
        self.timeouts = Counter("forge_request_timeouts_total", "Requests that exceeded their deadline",
                                ["model"], registry=r)
        self.rejections = Counter("forge_request_rejections_total", "Requests rejected before execution",
                                  ["reason"], registry=r)
        self.model_load = Histogram("forge_model_load_duration_seconds", "Time a worker spent loading its model",
                                    ["model", "version"], buckets=LOAD_BUCKETS, registry=r)

    def init_model(self, model: str) -> None:
        """Create zero-valued series for a model, so rates work from its first request."""
        for s in STATUSES:
            self.requests_total.labels(model, s)
        for c in (self.output_tokens, self.timeouts, self.active_requests):
            c.labels(model)

    def observe_model_load(self, model: str, version: str, seconds: float) -> None:
        self.model_load.labels(model, version).observe(seconds)
