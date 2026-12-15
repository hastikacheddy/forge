import asyncio
import json
import re
import time
from pathlib import Path

import pytest
import yaml
from prometheus_client import generate_latest

from apps.gateway.app import _RequestTracker, _status_for
from forge_core.config import RestartPolicyConfig
from forge_core.errors import DeadlineExceeded, ForgeError, InvalidRequest, Overloaded, ServiceUnavailable
from forge_core.execution.base import Started
from observability.dashboards import build_dashboard
from observability.metrics.gateway_metrics import GatewayMetrics
from tests.integration.test_workers import workers_app
from workers.supervisor.state import RestartPolicy
from workers.supervisor.supervisor import WorkerHandle

OBS = Path(build_dashboard.__file__).resolve().parents[1]


@pytest.mark.parametrize("exc,status", [
    (ServiceUnavailable("x", code="worker_failed"), "error"),  # a 503, but the execution failed
    (ServiceUnavailable("x", code="worker_timeout"), "error"),
    (ForgeError("x", code="backend_error"), "error"),
    (Overloaded("x", code="queue_full"), "rejected"),
    (ServiceUnavailable("x", code="circuit_open"), "rejected"),
    (DeadlineExceeded("x"), "timeout"),
    (InvalidRequest("x"), "client_error"),
    (asyncio.CancelledError(), "cancelled"),
])
def test_outcome_classification(exc: BaseException, status: str) -> None:
    assert _status_for(exc) == status


def test_tracker_separates_queue_and_inference_time() -> None:
    m = GatewayMetrics()
    now = time.perf_counter()
    t = _RequestTracker(m, "m", now - 3.0, "m")  # received 3 s ago, queued 2 s, executing for 1 s
    t.started(Started(prompt_tokens=4, queue_wait_s=2.0, exec_started_at=now - 1.0))
    t.token()
    time.sleep(0.05)
    t.token()
    t.finish("success", 2)
    t.finish("error")  # a second call must not count again
    get = m.registry.get_sample_value
    assert get("forge_queue_wait_seconds_sum", {"model": "m"}) == 2.0
    assert 1.0 <= get("forge_inference_duration_seconds_sum", {"model": "m"}) < 1.5
    assert 3.0 <= get("forge_request_duration_seconds_sum", {"model": "m", "status": "success"}) < 3.5
    assert 3 < get("forge_request_tokens_per_second_sum", {"model": "m"}) <= 21  # one token after >= 50 ms
    assert get("forge_requests_total", {"model": "m", "status": "success"}) == 1
    assert get("forge_requests_total", {"model": "m", "status": "error"}) is None


def test_refusals_do_not_count_as_fast_requests() -> None:
    # Refusals finish in milliseconds. Mixed with real requests, they made the duration percentiles
    # drop to almost zero when the gateway was overloaded.
    m = GatewayMetrics()
    _RequestTracker(m, "m", time.perf_counter() - 2.0, "m").finish("success", 1)
    for _ in range(50):
        _RequestTracker(m, "m", time.perf_counter(), "m").finish("rejected", code="queue_full")
    get = m.registry.get_sample_value
    assert get("forge_request_duration_seconds_count", {"model": "m", "status": "success"}) == 1
    assert get("forge_request_duration_seconds_count", {"model": "m", "status": "rejected"}) == 50
    panel = next(p for p in build_dashboard.build()["panels"] if p["title"].startswith("End-to-end duration"))
    assert all('status="success"' in t["expr"] for t in panel["targets"])


async def test_busy_slot_seconds_integrates_occupied_slots() -> None:
    h = WorkerHandle("w", "m", "1", {}, 2, RestartPolicy(RestartPolicyConfig()), lambda _: None)
    h.active["a"] = h.active["b"] = asyncio.Queue()
    h._busy_since = time.perf_counter() - 10  # two slots busy for 10 s
    assert h.busy_slot_seconds() == pytest.approx(20, abs=0.5)
    h.release("a")
    h._busy_since -= 5  # one slot for 5 s more
    h.release("b")
    assert h.busy_slot_seconds() == pytest.approx(25, abs=0.5)
    assert h.busy_slot_seconds() == h.busy_slot_seconds()  # idle: no longer grows


def _exported(tmp_path: Path) -> set[str]:
    app = workers_app(tmp_path)
    names = set()
    for name, kind in re.findall(r"^# TYPE (\S+) (\S+)$", generate_latest(app.state.metrics.registry).decode(), re.M):
        names |= {f"{name}_bucket", f"{name}_sum", f"{name}_count"} if kind == "histogram" else {name}
    app.state.executor.registry.close()
    return names


def test_dashboard_and_alerts_use_only_exported_metrics(tmp_path: Path) -> None:
    exported = _exported(tmp_path)
    dash = json.loads(build_dashboard.OUT.read_text(encoding="utf-8"))
    exprs = [t["expr"] for p in dash["panels"] for t in p.get("targets", [])]
    rules = yaml.safe_load((OBS / "prometheus/alerts.yml").read_text())["groups"][0]["rules"]
    exprs += [r["expr"] for r in rules]
    used = {n for e in exprs for n in re.findall(r"\bforge_[a-z_]+", e)}
    assert len(used) > 20 and used <= exported, used - exported


def test_dashboard_json_is_up_to_date() -> None:
    assert build_dashboard.OUT.read_text(encoding="utf-8") == build_dashboard.render()


def test_provisioning_files_are_consistent() -> None:
    prom = yaml.safe_load((OBS / "prometheus/prometheus.yml").read_text())
    assert (OBS / "prometheus" / prom["rule_files"][0]).exists()
    ds = yaml.safe_load((OBS / "grafana/provisioning/datasources/prometheus.yml").read_text())
    assert ds["datasources"][0]["uid"] == build_dashboard.DS["uid"]
