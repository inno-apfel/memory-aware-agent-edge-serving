"""Discrete-event model of a CPU llama.cpp server with a *shared* KV pool.

Why a simulator
---------------
Phase 1 showed that with per-slot preallocated KV the process footprint does
not respond to admission. Phase 2 therefore studies a *shared* pool
(``--kv-unified``) smaller than worst-case demand, where admission decides
whether requests complete or hit KV exhaustion. The simulator lets us run the
hundreds of (policy x load x mix x pool) cells needed for a fair comparison
with identical, seeded workloads. It is **not** a measurement of llama.cpp:
its constants are calibrated against Phase 1 CPU numbers (see
``experiments/p2_calibrate.py``) and must be re-validated on the real server
with ``experiments/run_phase2_real.py``.

Engine model (continuous batching, iteration level)
---------------------------------------------------
* One iteration = at most one prefill chunk (``chunk`` tokens of the oldest
  prefilling request) plus one decoded token for every decoding request.
* Decode time ``t0 + t1*b + t_kv*sum(ctx)``: ``t0`` is the weight-streaming
  cost that batching amortises (decode is memory-bandwidth bound), ``t1`` the
  per-sequence compute, ``t_kv`` the attention read of resident context.
* Prefill time ``chunk / prefill_tps`` (compute bound).
* KV pool: ``pool`` tokens shared by running and *retained* (tool-waiting)
  contexts. Allocation that does not fit first evicts retained contexts in the
  policy's order; if still short the allocating request fails (no retry, as in
  the Phase 1 runner) - the observable failure mode of an exhausted pool.
* Tool waits: the agent step finishes, the context is retained or dropped
  according to the policy, and the next step becomes ready after the delay.
  A dropped context is re-prefilled in full on resume.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from dataclasses import dataclass, field

from src.policies import INF, Item, PoolView, RetInfo, RunInfo


# ---------------------------------------------------------------------------
# Hardware constants
# ---------------------------------------------------------------------------
@dataclass
class HW:
    t0: float = 0.045               # s per decode iteration, batch-independent
    t1: float = 0.018               # s per decoding sequence per iteration
    t_kv: float = 0.9e-6            # s per resident context token per sequence
    prefill_tps: float = 170.0
    chunk: int = 256
    slots: int = 24
    kv_bytes_per_token: int = 36864  # Qwen2.5-3B: 36 layers * 2 KV heads * 128 * 2 (K,V) * 2 B
    static_mib: float = 2310.0       # weights + compute buffers (3750 MiB boundary - 1440 MiB KV)

    def kv_mib(self, tokens):
        return tokens * self.kv_bytes_per_token / 2**20


# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------
@dataclass
class StepSpec:
    new_tokens: int
    gen_tokens: int
    max_tokens: int
    tool_delay: float = 0.0         # delay *after* this step (0 for the last)


@dataclass
class TaskSpec:
    task_id: str
    task_type: str
    arrival: float
    steps: list

    def total_gen(self):
        return sum(s.gen_tokens for s in self.steps)

    def hist_before(self, k):
        return sum(s.new_tokens + s.gen_tokens for s in self.steps[:k])

    def max_ctx(self):
        return self.hist_before(len(self.steps))


MIXES = {
    # Phase 1 mix: four types, 25% each
    "base": dict(short=.25, long_ctx=.25, long_out=.25, chain3=.25),
    # tool-heavy agents with growing context
    "agent": dict(agent=.50, short=.20, chain3=.20, long_ctx=.10),
    # many long contexts
    "ctxheavy": dict(long_ctx=.40, agent=.30, long_out=.15, short=.15),
    # light: policy should give little benefit
    "light": dict(short=.70, chain3=.20, long_out=.10),
}


def _task(kind, rng, tool_delay, ctx_scale):
    j = lambda a, b: rng.randint(a, b)
    if kind == "short":
        return [StepSpec(j(55, 70), j(10, 18), 768)]
    if kind == "long_ctx":
        return [StepSpec(int(j(1180, 1280) * ctx_scale), j(10, 18), 768)]
    if kind == "long_out":
        g = int(min(1024, max(300, rng.gauss(430, 50))))
        return [StepSpec(j(140, 160), g, 1024)]
    if kind == "chain3":
        d = lambda: tool_delay
        return [StepSpec(j(55, 70), j(12, 16), 768, d()),
                StepSpec(j(40, 50), j(10, 14), 128, d()),
                StepSpec(j(40, 50), j(10, 14), 128, 0.0)]
    if kind == "agent":
        n = j(4, 7)
        steps = [StepSpec(int(j(250, 350)), j(40, 110), 256,
                          tool_delay * math.exp(rng.gauss(0, .5) - .125))]
        for k in range(1, n):
            last = k == n - 1
            steps.append(StepSpec(int(j(100, 450) * ctx_scale), j(150, 220) if last else j(40, 110), 256,
                                  0.0 if last else tool_delay * math.exp(rng.gauss(0, .5) - .125)))
        return steps
    raise ValueError(kind)


def make_workload(mix="base", n=120, seed=0, rate=None, tool_delay=0.1, ctx_scale=1.0,
                  burst_spacing=0.02):
    """Seeded workload. ``rate`` (tasks/s) gives Poisson arrivals; ``None`` is the
    Phase 1 style burst with ``burst_spacing`` between arrivals. Task content is
    drawn from a stream independent of the arrival stream so that the same seed
    yields identical tasks at every rate."""
    rc = random.Random(f"content-{seed}-{mix}")
    ra = random.Random(f"arrival-{seed}")
    kinds, probs = zip(*MIXES[mix].items())
    t = 0.0
    out = []
    for i in range(n):
        # the Phase 1 mix cycles types in a fixed order; other mixes sample i.i.d.
        kind = kinds[i % len(kinds)] if mix == "base" else rc.choices(kinds, probs)[0]
        steps = _task(kind, rc, tool_delay, ctx_scale)
        if rate is None:
            arr = i * burst_spacing
        else:
            t += ra.expovariate(rate)
            arr = t
        out.append(TaskSpec(f"t{i:04d}", kind, arr, steps))
    return out


def ideal_latency(spec: TaskSpec, hw: HW):
    """Latency with no contention and no re-prefill (retained context)."""
    t = 0.0
    for s in spec.steps:
        t += s.new_tokens / hw.prefill_tps + s.gen_tokens * (hw.t0 + hw.t1) + s.tool_delay
    return t


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class _Run:
    __slots__ = ("item", "spec_step", "ctx", "need_prefill", "gen_left", "gen_total",
                 "phase", "start", "ttft", "order", "reprefill")


class _Task:
    __slots__ = ("spec", "step", "resident", "retained", "last_used", "expect_return",
                 "queue_s", "tool_wait_s", "status", "end", "reprefill_tokens", "gen_done_tokens",
                 "ret_epoch", "evicted_before_resume", "resumes", "resumes_hit", "ready_time")


@dataclass
class Result:
    policy: str
    pool: int
    tasks: list
    requests: list
    stats: dict


class Engine:
    def __init__(self, specs, policy, pool, hw=None, deadline=None):
        self.hw = hw or HW()
        self.policy, self.pool = policy, int(pool)
        self.specs = specs
        self.deadline = deadline

    # -- pool helpers ------------------------------------------------------
    def _view(self):
        return PoolView(self.now, self.pool, self.used, self.hw.slots - len(self.running),
                        [RunInfo(r.item, r.ctx, r.gen_total - r.gen_left, 0) for r in self.running.values()],
                        [RetInfo(tid, (t.spec.task_type, t.step), t.resident, t.last_used, t.expect_return)
                         for tid, t in self.tasks.items() if t.retained])

    def _pcall(self, fn, *a, **k):
        t = time.perf_counter()
        r = fn(*a, **k)
        self.policy_time += time.perf_counter() - t
        self.policy_calls += 1
        return r

    def _drop_retained(self, tid, reason):
        t = self.tasks[tid]
        self.used -= t.resident
        t.resident, t.retained = 0, False
        t.evicted_before_resume = True
        self.n_evict += 1

    def _ensure_space(self, k, protect=None):
        while self.used + k > self.pool:
            ret = [RetInfo(tid, (t.spec.task_type, t.step), t.resident, t.last_used, t.expect_return)
                   for tid, t in self.tasks.items() if t.retained and tid != protect]
            if not ret:
                return False
            order = self._pcall(self.policy.evict_order, ret, self._view())
            self._drop_retained(order[0].task_id, "pressure")
        return True

    def _fail(self, r, status="kv_fail"):
        self.used -= r.ctx
        del self.running[r.item.task_id]
        t = self.tasks[r.item.task_id]
        t.status, t.end = status, self.now
        self.done += 1
        self.n_kvfail += 1
        self._pcall(self.policy.on_fail, r.item)
        self.dirty = True

    # -- event handling ----------------------------------------------------
    def _make_item(self, t):
        sp, k = t.spec, t.step
        return Item(sp.task_id, k, sp.task_type, t.ready_time, sp.arrival,
                    sp.steps[k].new_tokens, sp.hist_before(k), t.resident if t.retained else 0,
                    sp.steps[k].max_tokens)

    def _release_events(self):
        while self.arr_i < len(self.specs) and self.specs[self.arr_i].arrival <= self.now:
            sp = self.specs[self.arr_i]
            self.arr_i += 1
            t = self.tasks[sp.task_id]
            t.ready_time = sp.arrival
            self._pcall(self.policy.enqueue, self._make_item(t))
            self.dirty = True
        while self.tool_heap and self.tool_heap[0][0] <= self.now:
            rt, _, tid = heapq.heappop(self.tool_heap)
            t = self.tasks[tid]
            t.ready_time = rt
            self._pcall(self.policy.enqueue, self._make_item(t))
            self.dirty = True
        while self.exp_heap and self.exp_heap[0][0] <= self.now:
            _, _, tid, epoch = heapq.heappop(self.exp_heap)
            t = self.tasks[tid]
            if t.retained and t.ret_epoch == epoch:
                self._drop_retained(tid, "ttl")
                self.n_ttl_expire += 1

    def _next_event_time(self):
        c = []
        if self.arr_i < len(self.specs):
            c.append(self.specs[self.arr_i].arrival)
        if self.tool_heap:
            c.append(self.tool_heap[0][0])
        if self.exp_heap:
            c.append(self.exp_heap[0][0])
        return min(c) if c else INF

    def _start(self, it):
        t = self.tasks[it.task_id]
        r = _Run()
        r.item, r.spec_step = it, t.spec.steps[it.step]
        resumed_hit = t.retained
        if it.step > 0:
            t.resumes += 1
            t.resumes_hit += int(resumed_hit)
        if t.retained:
            r.ctx, r.need_prefill = t.resident, it.new_tokens
            t.retained = False
            t.resident = 0
        else:
            # make a slot if needed (retained contexts hold slots too)
            r.ctx, r.need_prefill = 0, it.prompt_total
            if it.step > 0:
                t.reprefill_tokens += it.hist_tokens
        # ctx tokens of a resumed run were already counted in `used` while retained
        r.gen_left = r.gen_total = r.spec_step.gen_tokens
        r.phase, r.start, r.ttft, r.order = "pre", self.now, None, next(self.seq)
        t.queue_s += self.now - it.ready
        r.reprefill = it.hist_tokens if not resumed_hit else 0
        self.running[it.task_id] = r
        while len(self.running) + sum(1 for x in self.tasks.values() if x.retained) > self.hw.slots:
            ret = [RetInfo(tid, (x.spec.task_type, x.step), x.resident, x.last_used, x.expect_return)
                   for tid, x in self.tasks.items() if x.retained]
            order = self._pcall(self.policy.evict_order, ret, self._view())
            self._drop_retained(order[0].task_id, "slot")
        self.dirty = True

    def _complete(self, r):
        it = r.item
        t = self.tasks[it.task_id]
        del self.running[it.task_id]
        t.gen_done_tokens += r.gen_total
        self.requests.append(dict(task_id=it.task_id, step=it.step, task_type=it.task_type, ready=it.ready,
                                  start=r.start, end=self.now, ttft=r.ttft, queue_s=r.start - it.ready,
                                  prompt_tokens=it.prompt_total, prefilled=r.reprefill + it.new_tokens
                                  if r.reprefill else it.new_tokens, gen_tokens=r.gen_total))
        self._pcall(self.policy.on_complete, it, r.gen_total)
        t.step += 1
        self.dirty = True
        if t.step == len(t.spec.steps):
            self.used -= r.ctx
            t.status, t.end = "ok", self.now
            self.done += 1
            return
        delay = r.spec_step.tool_delay
        t.tool_wait_s += delay
        self._pcall(self.policy.on_tool_wait, (it.task_type, it.step), delay)
        view = self._view()
        ttl = self._pcall(self.policy.retain, r.ctx, (it.task_type, it.step), view,
                          delay if self.policy.oracle_delay else None)
        if ttl > 0:
            t.retained, t.resident, t.last_used = True, r.ctx, self.now
            t.expect_return = self.now + self._pcall(self.policy.expect_delay, (it.task_type, it.step),
                                                     delay if self.policy.oracle_delay else None)
            t.ret_epoch += 1
            t.evicted_before_resume = False
            if ttl != INF:
                heapq.heappush(self.exp_heap, (self.now + ttl, next(self.seq), it.task_id, t.ret_epoch))
        else:
            self.used -= r.ctx
            t.resident, t.retained = 0, False
        heapq.heappush(self.tool_heap, (self.now + delay, next(self.seq), it.task_id))

    # -- main loop ---------------------------------------------------------
    def run(self) -> Result:
        wall0 = time.perf_counter()
        hw = self.hw
        self.now = 0.0
        self.used = 0
        self.running: dict = {}
        self.tasks = {}
        for sp in self.specs:
            t = _Task()
            t.spec, t.step, t.resident, t.retained = sp, 0, 0, False
            t.last_used = t.expect_return = 0.0
            t.queue_s = t.tool_wait_s = 0.0
            t.status, t.end, t.reprefill_tokens, t.gen_done_tokens = None, None, 0, 0
            t.ret_epoch, t.evicted_before_resume, t.resumes, t.resumes_hit = 0, False, 0, 0
            t.ready_time = sp.arrival
            self.tasks[sp.task_id] = t
        self.specs = sorted(self.specs, key=lambda s: s.arrival)
        self.arr_i, self.done = 0, 0
        self.tool_heap, self.exp_heap = [], []
        self.seq = itertools.count()
        self.requests = []
        self.n_evict = self.n_kvfail = self.n_ttl_expire = 0
        self.policy_time, self.policy_calls = 0.0, 0
        self.peak_used = 0
        self.area_used = 0.0
        self.dirty = True
        iters = 0
        total = len(self.specs)

        while self.done < total:
            self._release_events()
            if self.dirty:
                self.dirty = False
                started = self._pcall(self.policy.select, self._view())
                for it in started:
                    self._start(it)
                if started:
                    self.dirty = False
            if not self.running:
                nxt = self._next_event_time()
                if nxt == INF:
                    if self.policy.queue:      # nothing can run, nothing will change: deadlock guard
                        raise RuntimeError("scheduler deadlock: queue non-empty but no admission")
                    break
                self.now = max(self.now, nxt)
                self.dirty = True
                continue

            iters += 1
            runs = list(self.running.values())
            pre = next((r for r in sorted(runs, key=lambda r: r.order) if r.phase == "pre"), None)
            dec = [r for r in runs if r.phase == "dec"]
            dt_pre = 0.0
            chunk = 0
            if pre is not None:
                chunk = min(hw.chunk, pre.need_prefill)
                if not self._ensure_space(chunk, protect=None):
                    self._fail(pre)
                    continue
                self.used += chunk
                pre.ctx += chunk
                pre.need_prefill -= chunk
                dt_pre = chunk / hw.prefill_tps
            n = 1
            if dec:
                b = len(dec)
                if pre is None:
                    # decode-only: jump n iterations at once
                    n = min(r.gen_left for r in dec)
                    if any(r.ttft is None for r in dec):
                        n = 1                       # first token must be timed exactly
                    free = self.pool - self.used
                    if free < b:
                        # need eviction (or failure) for the next token: single iteration
                        n = 1
                        while not self._ensure_space(b):
                            victim = max(dec, key=lambda r: r.order)
                            self._fail(victim)
                            dec.remove(victim)
                            b = len(dec)
                            if not dec:
                                break
                        if not dec:
                            continue
                    else:
                        n = max(1, min(n, free // b))
                        dt0 = hw.t0 + hw.t1 * b + hw.t_kv * sum(r.ctx for r in dec)
                        nxt = self._next_event_time()
                        if nxt < INF:
                            n = max(1, min(n, int((nxt - self.now) / dt0)))
                else:
                    while not self._ensure_space(b):
                        victim = max(dec, key=lambda r: r.order)
                        self._fail(victim)
                        dec.remove(victim)
                        b = len(dec)
                        if not dec:
                            break
                    if not dec:
                        self.now += dt_pre
                        continue
                sctx = sum(r.ctx for r in dec) + b * (n - 1) / 2.0
                dt_dec = n * (hw.t0 + hw.t1 * b + hw.t_kv * sctx)
                self.used += b * n
                for r in dec:
                    r.ctx += n
                    r.gen_left -= n
            else:
                dt_dec = 0.0
            dt = dt_pre + dt_dec
            self.area_used += self.used * dt
            self.now += dt
            self.peak_used = max(self.peak_used, self.used)
            for r in dec:
                if r.ttft is None:
                    r.ttft = self.now - r.start
            if pre is not None and pre.need_prefill == 0 and pre.item.task_id in self.running:
                pre.phase = "dec"
            for r in dec:
                if r.gen_left == 0 and r.item.task_id in self.running:
                    self._complete(r)
            # progress guard
            if dt <= 0:
                raise RuntimeError("no progress")

        makespan = max((t.end for t in self.tasks.values() if t.end is not None), default=0.0)
        first = min(s.arrival for s in self.specs)
        rows = []
        for tid, t in self.tasks.items():
            sp = t.spec
            rows.append(dict(task_id=tid, task_type=sp.task_type, arrival=sp.arrival, end=t.end,
                             status=t.status, latency=(t.end - sp.arrival) if t.end is not None else None,
                             queue_s=t.queue_s, tool_wait_s=t.tool_wait_s, steps=len(sp.steps),
                             steps_done=t.step, gen_tokens_spec=sp.total_gen(),
                             gen_tokens_done=t.gen_done_tokens, reprefill_tokens=t.reprefill_tokens,
                             resumes=t.resumes, resumes_hit=t.resumes_hit,
                             ideal=ideal_latency(sp, hw)))
        stats = dict(makespan=makespan - first, peak_used=self.peak_used,
                     peak_util=self.peak_used / self.pool,
                     mean_util=self.area_used / max(1e-9, makespan) / self.pool,
                     peak_total_mib=hw.static_mib + hw.kv_mib(self.pool),
                     peak_kv_mib=hw.kv_mib(self.peak_used),
                     n_kvfail=self.n_kvfail, n_evict=self.n_evict, n_ttl_expire=self.n_ttl_expire,
                     policy_time_s=self.policy_time, policy_calls=self.policy_calls,
                     iterations=iters, sim_wall_s=time.perf_counter() - wall0)
        return Result(self.policy.name, self.pool, rows, self.requests, stats)


def simulate(specs, policy, pool, hw=None):
    return Engine(list(specs), policy, pool, hw).run()


def check_invariants(res: Result, specs):
    """Quality guards: no skipped tasks, no shortened outputs.

    Every submitted task has exactly one terminal status; a task counted as
    completed executed *all* its steps and generated exactly the pre-sampled
    number of tokens, identical for every policy.
    """
    by = {s.task_id: s for s in specs}
    assert len(res.tasks) == len(specs)
    for r in res.tasks:
        assert r["status"] in ("ok", "kv_fail"), r
        sp = by[r["task_id"]]
        if r["status"] == "ok":
            assert r["steps_done"] == len(sp.steps)
            assert r["gen_tokens_done"] == sp.total_gen()
    return True
