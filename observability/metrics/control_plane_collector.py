"""Prometheus collector for control-plane state.

Values are read from the live control plane at scrape time instead of being
mirrored into separate gauges, so ``/metrics`` cannot drift from what
``/admin/*`` reports. The ``/metrics`` handler runs on the event loop, which
is the only writer of this state, so a scrape sees a consistent snapshot.

Worker counters restart from zero when a worker handle is re-created (model
unloaded and loaded again); Prometheus' ``rate``/``increase`` handle resets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric

from forge_core.reliability.circuit_breaker import CircuitState
from workers.supervisor.state import SERVING, WorkerState

if TYPE_CHECKING:
    from forge_core.control_plane.control_plane import ControlPlane

MB = 2**20


class ControlPlaneCollector:
    def __init__(self, cp: "ControlPlane") -> None:
        self.cp = cp

    def collect(self) -> Iterator[Metric]:
        yield from self._models()
        yield from self._workers()
        yield from self._resources()

    # ------------------------------------------------------------------ models / queues
    def _models(self) -> Iterator[Metric]:
        L = ["model"]
        depth = GaugeMetricFamily("forge_queue_depth", "Requests waiting for a worker slot", labels=L)
        limit = GaugeMetricFamily("forge_queue_limit", "Maximum number of waiting requests", labels=L)
        oldest = GaugeMetricFamily("forge_queue_oldest_wait_seconds", "Age of the oldest waiting request", labels=L)
        loaded = GaugeMetricFamily("forge_model_serving", "1 if at least one worker serves this model version",
                                   labels=["model", "version"])
        dispatched = CounterMetricFamily("forge_scheduler_dispatched", "Requests handed to a worker", labels=L)
        rejected = CounterMetricFamily("forge_scheduler_queue_rejections", "Requests rejected: queue full", labels=L)
        expired = CounterMetricFamily("forge_scheduler_queue_expirations", "Deadlines that expired while queued",
                                      labels=L)
        circuit = GaugeMetricFamily("forge_circuit_state", "1 for the circuit breaker's current state",
                                    labels=["model", "state"])
        opened = CounterMetricFamily("forge_circuit_opened", "Times the circuit breaker opened", labels=L)
        retries = CounterMetricFamily("forge_request_retries", "Requests re-dispatched to another worker", labels=L)
        stalls = CounterMetricFamily("forge_worker_execution_timeouts", "Running requests whose worker stalled",
                                     labels=L)
        recycles = CounterMetricFamily("forge_worker_cancel_recycles",
                                       "Workers killed because a cancelled request did not end", labels=L)
        for q in self.cp.queue_snapshot():
            m = [q["model_id"]]
            depth.add_metric(m, q["waiting"])
            limit.add_metric(m, q["max_queue"])
            oldest.add_metric(m, q["oldest_wait_s"])
            dispatched.add_metric(m, q["dispatched_total"])
            rejected.add_metric(m, q["rejected_total"])
            expired.add_metric(m, q["expired_total"])
            for st in CircuitState:
                circuit.add_metric([*m, st.value], float(q["circuit"]["state"] == st.value))
            opened.add_metric(m, q["circuit"]["opened_total"])
            rel = q["reliability"]
            retries.add_metric(m, rel["retries_total"])
            stalls.add_metric(m, rel["worker_timeouts_total"])
            recycles.add_metric(m, rel["cancel_recycles_total"])
        for dep in self.cp.deployments.values():
            loaded.add_metric([dep.model_id, dep.version], float(dep.serving()))
        yield from (depth, limit, oldest, loaded, dispatched, rejected, expired, circuit, opened, retries, stalls,
                    recycles)

    # ------------------------------------------------------------------ workers
    def _workers(self) -> Iterator[Metric]:
        L = ["worker_id", "model"]
        state = GaugeMetricFamily("forge_worker_state", "1 for the worker's current state", labels=[*L, "state"])
        up = GaugeMetricFamily("forge_worker_up", "1 if the worker is READY or BUSY", labels=L)
        active = GaugeMetricFamily("forge_worker_active_requests", "Requests running on the worker", labels=L)
        slots = GaugeMetricFamily("forge_worker_slots", "Concurrent requests the worker accepts", labels=L)
        busy = CounterMetricFamily("forge_worker_busy_slot_seconds",
                                   "Slot-seconds spent on requests; rate() / slots = utilisation", labels=L)
        completed = CounterMetricFamily("forge_worker_completed_requests", "Requests completed by the worker",
                                        labels=L)
        restarts = CounterMetricFamily("forge_worker_restarts", "Times the supervisor restarted the worker", labels=L)
        rss = GaugeMetricFamily("forge_worker_memory_rss_bytes", "Worker resident memory (last heartbeat)", labels=L)
        cpu = GaugeMetricFamily("forge_worker_cpu_percent", "Worker CPU, 100 = one core (last heartbeat)", labels=L)
        for h in self.cp.sup.handles.values():
            w = [h.worker_id, h.model_id]
            for st in WorkerState:
                state.add_metric([*w, st.value], float(h.state == st))
            up.add_metric(w, float(h.state in SERVING))
            active.add_metric(w, len(h.active))
            slots.add_metric(w, h.max_concurrency)
            busy.add_metric(w, h.busy_slot_seconds())
            completed.add_metric(w, h.completed)
            restarts.add_metric(w, h.restarts)
            if h.rss_mb is not None:  # no telemetry yet: no sample, rather than a false zero
                rss.add_metric(w, h.rss_mb * MB)
            if h.cpu_percent is not None:
                cpu.add_metric(w, h.cpu_percent)
        yield from (state, up, active, slots, busy, completed, restarts, rss, cpu)

    # ------------------------------------------------------------------ host resources / admission
    def _resources(self) -> Iterator[Metric]:
        s = self.cp.monitor.snapshot()
        yield GaugeMetricFamily("forge_system_memory_total_bytes", "Host memory", value=s.memory_total_mb * MB)
        yield GaugeMetricFamily("forge_system_memory_available_bytes", "Host memory available to new work",
                                value=s.memory_available_mb * MB)
        yield GaugeMetricFamily("forge_system_cpu_percent", "Host CPU averaged over resources.cpu_window_s",
                                value=s.cpu_percent_avg)
        yield GaugeMetricFamily("forge_gateway_memory_rss_bytes", "Gateway resident memory",
                                value=s.gateway_rss_mb * MB)
        if s.gpus:
            util = GaugeMetricFamily("forge_gpu_utilization_percent", "GPU utilisation (nvidia-smi)", labels=["gpu"])
            mem = GaugeMetricFamily("forge_gpu_memory_used_bytes", "GPU memory in use (nvidia-smi)", labels=["gpu"])
            for g in s.gpus:
                util.add_metric([str(g.index)], g.utilization_percent)
                mem.add_metric([str(g.index)], g.memory_used_mb * MB)
            yield from (util, mem)
        yield CounterMetricFamily("forge_admission_admitted", "Requests that passed admission control",
                                  value=self.cp.admission.stats.admitted)
        rejected = CounterMetricFamily("forge_admission_rejections", "Requests or model loads refused by admission",
                                       labels=["reason"])
        for reason, n in self.cp.admission.stats.rejected.items():
            rejected.add_metric([reason], n)
        yield rejected
