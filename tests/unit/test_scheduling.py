import asyncio
from types import SimpleNamespace

import pytest

from forge_core.config import AdmissionConfig, PriorityConfig, ResourcesConfig, SchedulerConfig
from forge_core.errors import Conflict, DeadlineExceeded, InvalidRequest, NotFound, Overloaded, ServiceUnavailable
from forge_core.resource_manager.admission import AdmissionController
from forge_core.resource_manager.monitor import ResourceMonitor, ResourceSnapshot, query_nvidia_smi
from forge_core.router.router import ModelRouter
from forge_core.scheduler.policies import (
    FifoPolicy,
    LeastLoadedPolicy,
    PriorityPolicy,
    RequestView,
    ResourceAwarePolicy,
    WorkerView,
    make_policy,
)
from forge_core.scheduler.scheduler import Scheduler


def rv(i: str, seq: int, prio: int = 5, t: float = 0.0) -> RequestView:
    return RequestView(i, seq, prio, t, 1e9)


def wv(i: str, active: int = 0, cap: int = 1, rss: float | None = None, cpu: float | None = None,
       done: int = 0) -> WorkerView:
    return WorkerView(i, active, cap, rss, cpu, done)


# --------------------------------------------------------------------------- policies
def test_fifo_takes_oldest_and_fixed_worker_order() -> None:
    p = FifoPolicy()
    assert p.pick_request([rv("b", 2, 9), rv("a", 1, 0)], 0).req_id == "a"  # ignores priority
    assert p.pick_worker(rv("a", 1), [wv("w2"), wv("w1", active=1, cap=4)]).worker_id == "w1"  # ignores load


def test_least_loaded_prefers_low_ratio_then_fewer_completed() -> None:
    p = LeastLoadedPolicy()
    free = [wv("w1", active=1, cap=2), wv("w2", active=0, cap=2, done=50), wv("w3", active=0, cap=2, done=3)]
    assert p.pick_worker(rv("a", 1), free).worker_id == "w3"


def test_resource_aware_avoids_hot_or_fat_workers() -> None:
    cfg = SchedulerConfig()
    p = ResourceAwarePolicy(cfg)
    free = [wv("w1", cpu=95.0, rss=200), wv("w2", cpu=10.0, rss=200), wv("w3", cpu=5.0, rss=5000)]
    assert p.pick_worker(rv("a", 1), free).worker_id == "w2"  # w1 over CPU ceiling, w3 over RSS ceiling
    assert p.pick_worker(rv("a", 1), [wv("w1", cpu=95.0), wv("w3", rss=5000)]) is not None  # never starves
    assert p.pick_worker(rv("a", 1), [wv("w1"), wv("w2", cpu=20.0)]).worker_id == "w1"  # unknown telemetry = idle


def test_priority_order_fifo_within_level_and_aging() -> None:
    no_aging = PriorityPolicy(SchedulerConfig(priority=PriorityConfig(aging_s=0)))
    q = [rv("low", 1, 1, t=0), rv("hi1", 2, 8, t=1), rv("hi2", 3, 8, t=2)]
    assert no_aging.pick_request(q, now=100).req_id == "hi1"
    aging = PriorityPolicy(SchedulerConfig(priority=PriorityConfig(aging_s=10)))
    # low has waited 100 s -> effective 1 + 10 = 11 > 8 + ~10: still the oldest wins once aged enough
    assert aging.pick_request([rv("low", 1, 1, t=0), rv("hi", 2, 8, t=95)], now=100).req_id == "low"
    assert aging.pick_request([rv("low", 1, 1, t=90), rv("hi", 2, 8, t=95)], now=100).req_id == "hi"


def test_all_policies_handle_empty_inputs() -> None:
    for name in ("fifo", "least_loaded", "resource_aware", "priority"):
        p = make_policy(name, SchedulerConfig())
        assert p.pick_request([], 0) is None and p.pick_worker(rv("a", 1), []) is None
    with pytest.raises(ValueError):
        make_policy("random", SchedulerConfig())


# --------------------------------------------------------------------------- scheduler
class FW:
    def __init__(self, wid: str, cap: int = 1) -> None:
        self.worker_id, self.max_concurrency = wid, cap
        self.rss_mb = self.cpu_percent = None
        self.completed = 0
        self.active: dict = {}

    @property
    def has_capacity(self) -> bool:
        return len(self.active) < self.max_concurrency

    def assign(self, req_id: str, q) -> None:
        self.active[req_id] = q

    def release(self, req_id: str) -> None:
        self.active.pop(req_id, None)


def make_sched(workers: list[FW], **kw) -> Scheduler:
    return Scheduler(SchedulerConfig(**kw), lambda m: workers)


async def far() -> float:
    return asyncio.get_running_loop().time() + 30


async def test_immediate_dispatch_even_with_zero_queue() -> None:
    w = FW("w1")
    s = make_sched([w], max_queue_per_model=0)
    got = await s.acquire("m", "r1", 5, await far(), asyncio.Queue())
    assert got is w and "r1" in w.active


async def test_contended_requests_follow_policy_order() -> None:
    w = FW("w1")
    s = make_sched([w], policy="priority", priority={"aging_s": 0})
    first = await s.acquire("m", "blocker", 5, await far(), asyncio.Queue())
    order: list[str] = []

    async def req(rid: str, prio: int) -> None:
        worker = await s.acquire("m", rid, prio, await far(), asyncio.Queue())
        order.append(rid)
        worker.release(rid)
        s.dispatch("m")

    tasks = [asyncio.create_task(req("low1", 1)), asyncio.create_task(req("low2", 1))]
    await asyncio.sleep(0)
    tasks.append(asyncio.create_task(req("high", 9)))
    await asyncio.sleep(0.01)
    assert s.snapshot("m")["waiting"] == 3
    first.release("blocker")
    s.dispatch("m")
    await asyncio.gather(*tasks)
    assert order == ["high", "low1", "low2"]


async def test_queue_full_rejects_with_retry_after() -> None:
    s = make_sched([FW("w1")], max_queue_per_model=1)
    await s.acquire("m", "running", 5, await far(), asyncio.Queue())
    waiting = asyncio.create_task(s.acquire("m", "waiting", 5, await far(), asyncio.Queue()))
    await asyncio.sleep(0)
    with pytest.raises(Overloaded) as e:
        await s.acquire("m", "rejected", 5, await far(), asyncio.Queue())
    assert e.value.code == "queue_full" and e.value.retry_after_s >= 1
    assert s.snapshot("m")["rejected_total"] == 1
    waiting.cancel()


async def test_deadline_expires_in_queue_and_is_removed() -> None:
    s = make_sched([FW("w1")])
    await s.acquire("m", "running", 5, await far(), asyncio.Queue())
    loop = asyncio.get_running_loop()
    with pytest.raises(DeadlineExceeded):
        await s.acquire("m", "late", 5, loop.time() + 0.05, asyncio.Queue())
    assert s.queued("m") == 0 and s.snapshot("m")["expired_total"] == 1


async def test_cancelled_waiter_leaves_queue_and_granted_slot_is_released() -> None:
    w = FW("w1")
    s = make_sched([w])
    await s.acquire("m", "running", 5, await far(), asyncio.Queue())
    t = asyncio.create_task(s.acquire("m", "gone", 5, await far(), asyncio.Queue()))
    await asyncio.sleep(0)
    w.release("running")
    s.dispatch("m")  # grants the slot to "gone" ...
    t.cancel()       # ... whose client disappears before using it
    with pytest.raises(asyncio.CancelledError):
        await t
    assert w.active == {} and s.queued("m") == 0


async def test_fail_all_wakes_waiters_with_error() -> None:
    s = make_sched([FW("w1")])
    await s.acquire("m", "running", 5, await far(), asyncio.Queue())
    t = asyncio.create_task(s.acquire("m", "w", 5, await far(), asyncio.Queue()))
    await asyncio.sleep(0)
    s.fail_all("m", ServiceUnavailable("unloading"))
    with pytest.raises(ServiceUnavailable):
        await t


async def test_policy_switch_at_runtime() -> None:
    s = make_sched([FW("w1")])
    s.set_policy("fifo")
    assert s.policy.name == "fifo"
    with pytest.raises(ValueError):
        s.set_policy("nope")


# --------------------------------------------------------------------------- router
def dep(version: str = "1.0.0", live: bool = True, unloading: bool = False, ctx: int = 64):
    return SimpleNamespace(model_id="m", version=version, unloading=unloading, record=SimpleNamespace(context_length=ctx),
                           live=lambda: live, serving=lambda: live)


def router(deps: dict, registered: set[str] = frozenset(), aliases: dict | None = None) -> ModelRouter:
    return ModelRouter(lambda: deps, lambda m: m in registered, aliases)


def test_router_rules() -> None:
    r = router({"m": dep()}, {"m", "other"}, {"default": "m"})
    assert r.route("m", 8).rule == "exact"
    assert r.route("default", 8).rule == "alias"
    assert r.route("m@1.0.0", 8).rule == "pinned"
    assert r.route("default@1.0.0", 8).rule == "alias+pinned"
    with pytest.raises(NotFound) as e:
        r.route("m@2.0.0", 8)
    assert e.value.code == "model_version_not_deployed"
    with pytest.raises(ServiceUnavailable) as e2:
        r.route("other", 8)
    assert e2.value.code == "model_not_loaded"
    with pytest.raises(NotFound):
        r.route("ghost", 8)
    with pytest.raises(InvalidRequest) as e3:
        r.route("m", 64)
    assert e3.value.code == "context_length_exceeded"
    for bad in ("M", "m@@1", "../m", "m@"):
        with pytest.raises((InvalidRequest, NotFound)):
            r.route(bad, 8)


def test_router_rejects_dead_or_unloading() -> None:
    with pytest.raises(ServiceUnavailable):
        router({"m": dep(live=False)}).route("m", 8)
    with pytest.raises(ServiceUnavailable):
        router({"m": dep(unloading=True)}).route("m", 8)


# --------------------------------------------------------------------------- admission
def snap(avail: float = 8000, pct: float = 50, cpu: float = 10) -> ResourceSnapshot:
    return ResourceSnapshot(0, cpu, cpu, 12, 16000, avail, pct, 100)


@pytest.mark.parametrize("kw,s,code", [
    ({"max_in_flight": 2}, snap(), "overloaded"),
    ({"min_available_memory_mb": 1000}, snap(avail=900), "resource_exhausted"),
    ({"max_memory_percent": 90}, snap(pct=91), "resource_exhausted"),
    ({"max_cpu_percent": 80}, snap(cpu=85), "resource_exhausted"),
])
def test_admission_rejections(kw: dict, s: ResourceSnapshot, code: str) -> None:
    a = AdmissionController(AdmissionConfig(**kw))
    with pytest.raises(Overloaded) as e:
        a.check_request(s, in_flight=2)
    assert e.value.code == code and e.value.retry_after_s
    AdmissionController(AdmissionConfig(enabled=False, **kw)).check_request(s, in_flight=2)  # disabled: admits


def test_admission_load_uses_observed_worker_rss() -> None:
    a = AdmissionController(AdmissionConfig(min_available_memory_mb=500, worker_memory_estimate_mb=300))
    assert a.check_load(snap(avail=1200), 2, []) == 300  # 1200 - 600 = 600 >= 500
    with pytest.raises(Conflict) as e:
        a.check_load(snap(avail=1200), 2, [250.0, 400.0])  # 1200 - 800 = 400 < 500
    assert e.value.code == "insufficient_memory"


# --------------------------------------------------------------------------- monitor
async def test_monitor_snapshot_is_sane() -> None:
    m = ResourceMonitor(ResourcesConfig(sample_interval_s=0.05, gpu="auto", gpu_interval_s=0.01))
    await m.start()
    await asyncio.sleep(0.3)
    s = m.snapshot()
    await m.stop()
    assert 0 < s.memory_available_mb <= s.memory_total_mb and 0 <= s.cpu_percent_avg <= 100
    assert s.gateway_rss_mb > 10 and s.logical_cpus >= 1
    assert isinstance(s.gpu_available, bool)
    gpus = query_nvidia_smi()
    assert gpus is None or all(g.memory_total_mb > 0 for g in gpus)
