"""Scheduling policies for memory-aware agent serving (Phase 2).

This module is pure logic: no HTTP, no clocks, no threads. The same classes
drive (a) the discrete-event simulator in :mod:`src.kvsim` and (b) the real
llama.cpp runner in :mod:`src.runner_p2`, so a policy is evaluated in exactly
the form that is deployed.

One idea, three decisions
-------------------------
The scarce resource is the shared KV pool, measured in token-seconds. Every
decision is derived from "who holds how many pool tokens for how long":

1. **Admission** (``MemoryAwarePolicy.select``): admit a model request only if
   the *committed final* context of all running requests plus the new request's
   predicted final context fits in ``pool * (1 - headroom)``. Predicted output
   length is learned online (p90 of recent completions per step kind); an
   overrun switches that request to worst-case (``max_tokens``) accounting;
   ``headroom`` adapts AIMD-style to KV-exhaustion failures.
2. **Ordering** (``continuation_bonus_s``): a tool continuation already owns
   history (possibly resident KV) and is closest to releasing it. Its queue
   key is ``ready - bonus``; a new task is therefore delayed by at most
   ``bonus`` seconds behind continuations (bounded unfairness, no starvation).
3. **Retention** (``retain``): keep a context resident during a tool wait only
   if the predicted idle time is below a break-even time ``T*(u)`` that shrinks
   as pool utilisation ``u`` rises. Benefit (re-prefill avoided) and cost
   (pool tokens held) are both linear in context length, so to first order the
   break-even depends on idle time and pressure only, not on context size.

Baselines (:class:`FifoPolicy`) reproduce Phase 1: FIFO by ready time with a
fixed in-flight cap ``K``; the retention mode is explicit
(``never`` = Phase 1, ``always``, or a fixed TTL).
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

INF = float("inf")


@dataclass
class Item:
    """One ready model request (one agent step)."""

    task_id: str
    step: int
    task_type: str
    ready: float            # time the step became ready (arrival or tool return)
    arrival: float          # task arrival time
    new_tokens: int         # tokens appended this step (prompt / tool result)
    hist_tokens: int        # full history before this step
    resident: int           # tokens of history still resident in KV (retained)
    max_tokens: int
    bypass: int = 0         # times a later request was admitted ahead of this

    @property
    def continuation(self) -> bool:
        return self.step > 0

    @property
    def key(self):
        return (self.task_type, self.step)

    @property
    def prompt_total(self) -> int:
        return self.hist_tokens + self.new_tokens


@dataclass
class RunInfo:
    item: Item
    ctx: int                # tokens currently resident for this request
    gen_done: int
    pred_gen: int


@dataclass
class RetInfo:
    task_id: str
    key: tuple
    ctx: int
    last_used: float
    expect_return: float    # predicted resume time


@dataclass
class PoolView:
    now: float
    pool: int
    used: int
    free_slots: int         # slots not held by running requests
    running: list
    retained: list


class Estimator:
    """Online p-quantile estimator over a sliding window per key."""

    def __init__(self, q=0.9, window=32, min_obs=3):
        self.q, self.window, self.min_obs = q, window, min_obs
        self.obs = defaultdict(lambda: deque(maxlen=window))

    def add(self, key, value):
        self.obs[key].append(value)

    def predict(self, key, default, q=None):
        d = self.obs.get(key)
        if not d or len(d) < self.min_obs:
            return default
        s = sorted(d)
        q = self.q if q is None else q
        return s[min(len(s) - 1, math.ceil(len(s) * q) - 1)]


def lru_order(retained, now):
    return sorted(retained, key=lambda r: r.last_used)


class Policy:
    """Interface used by the engine / runner."""

    name = "policy"
    oracle_delay = False        # if True the engine passes the true next tool delay

    def __init__(self):
        self.queue: list[Item] = []
        self.decisions = 0

    # -- queue -------------------------------------------------------------
    def enqueue(self, item: Item):
        self.queue.append(item)

    def select(self, view: PoolView) -> list[Item]:
        raise NotImplementedError

    # -- feedback ----------------------------------------------------------
    def on_complete(self, item: Item, gen_tokens: int):
        pass

    def on_tool_wait(self, key, delay_s: float):
        pass

    def on_fail(self, item: Item):
        pass

    # -- retention ---------------------------------------------------------
    def retain(self, ctx: int, key, view: PoolView, true_delay=None) -> float:
        """Return a TTL in seconds: 0 = drop now, INF = keep until evicted."""
        return 0.0

    def expect_delay(self, key, true_delay=None) -> float:
        return 0.0

    def evict_order(self, retained, view):
        return lru_order(retained, view.now)


# ---------------------------------------------------------------------------
# Baseline: Phase 1 FIFO with fixed in-flight cap K
# ---------------------------------------------------------------------------
class FifoPolicy(Policy):
    """FIFO by ready time, at most ``k`` in-flight requests.

    ``retention``: ``"never"`` (Phase 1: tool-waiting tasks free their KV and
    re-prefill on resume), ``"always"`` (keep until evicted, LRU), or a number
    (fixed TTL in seconds). The engine evicts retained contexts LRU only when
    an allocation would otherwise fail - the cheapest possible cache policy.
    """

    def __init__(self, k: int, retention="never"):
        super().__init__()
        self.k, self.retention = int(k), retention
        tag = retention if isinstance(retention, str) else f"ttl{retention:g}"
        self.name = f"fifo-k{self.k}-{tag}"

    def select(self, view):
        out = []
        self.queue.sort(key=lambda i: (i.ready, i.task_id, i.step))
        room = min(self.k - len(view.running), view.free_slots)
        while self.queue and room > 0:
            out.append(self.queue.pop(0))
            room -= 1
        self.decisions += 1
        return out

    def retain(self, ctx, key, view, true_delay=None):
        if self.retention == "never":
            return 0.0
        if self.retention == "always":
            return INF
        return float(self.retention)


# ---------------------------------------------------------------------------
# Memory-aware policy
# ---------------------------------------------------------------------------
@dataclass
class MASConfig:
    kmax: int = 16                  # hard cap on in-flight requests (decode-bandwidth knee)
    headroom0: float = 0.05         # initial fraction of pool kept free
    headroom_max: float = 0.40
    q_gen: float = 0.90             # quantile of predicted output length
    bypass_limit: int = 8           # backfill: later requests may skip a blocked head at most this often
    continuation_bonus_s: float = 20.0
    use_admission: bool = True
    use_priority: bool = True
    retention: str = "adaptive"     # "adaptive" | "never" | "always" | "ttl"
    ttl_s: float = 5.0
    t0_break_even_s: float = 8.0    # break-even idle time at zero pressure
    u_lo: float = 0.55              # below this utilisation retention is always cheap
    u_hi: float = 0.90              # above this nothing is retained
    safety_ttl_mult: float = 3.0
    evict: str = "belady"           # "belady" (farthest predicted resume) | "lru"
    pressure: str = "running"       # "used" (running+retained) | "running" (non-evictable only)
    name: str = "mas"


class MemoryAwarePolicy(Policy):
    def __init__(self, cfg: MASConfig | None = None):
        super().__init__()
        self.cfg = cfg or MASConfig()
        self.name = self.cfg.name
        self.gen_est = Estimator(self.cfg.q_gen)
        self.delay_est = Estimator(0.5)      # median idle time per step kind
        self.headroom = self.cfg.headroom0
        self._ok_since_fail = 0
        self.pred: dict = {}
        self.n_fail = 0

    # -- helpers -----------------------------------------------------------
    def _predict_gen(self, item: Item) -> int:
        return int(min(item.max_tokens, self.gen_est.predict(item.key, item.max_tokens)))

    def _committed(self, view: PoolView) -> int:
        total = 0
        for r in view.running:
            p = self.pred.get((r.item.task_id, r.item.step), r.item.max_tokens)
            if r.gen_done >= p:                       # overrun: worst-case accounting
                p = r.item.max_tokens
            total += r.item.prompt_total + p
        return total

    def _key(self, i: Item) -> float:
        bonus = self.cfg.continuation_bonus_s if (self.cfg.use_priority and i.continuation) else 0.0
        return i.ready - bonus

    # -- admission ---------------------------------------------------------
    def select(self, view):
        self.decisions += 1
        out = []
        if not self.queue:
            return out
        self.queue.sort(key=lambda i: (self._key(i), i.task_id, i.step))
        budget = view.pool * (1.0 - self.headroom)
        committed = self._committed(view)
        n_run = len(view.running)
        slots = view.free_slots
        head = None                      # first request that did not fit
        for it in list(self.queue):
            if n_run >= self.cfg.kmax or slots <= 0:
                break
            pred = self._predict_gen(it)
            need = it.prompt_total + pred
            fits = (not self.cfg.use_admission) or (n_run == 0) or committed + need <= budget
            if not fits:
                if head is None:
                    head = it
                continue
            if head is not None and head.bypass >= self.cfg.bypass_limit:
                break                    # the blocked head has been skipped enough: wait for it
            self.queue.remove(it)
            self.pred[(it.task_id, it.step)] = pred
            committed += need
            n_run += 1
            slots -= 1
            if head is not None:
                head.bypass += 1
            out.append(it)
        return out

    # -- feedback ----------------------------------------------------------
    def on_complete(self, item, gen_tokens):
        self.gen_est.add(item.key, gen_tokens)
        self.pred.pop((item.task_id, item.step), None)
        self._ok_since_fail += 1
        if self._ok_since_fail >= 25 and self.headroom > self.cfg.headroom0:
            self.headroom = max(self.cfg.headroom0, self.headroom - 0.01)
            self._ok_since_fail = 0

    def on_tool_wait(self, key, delay_s):
        self.delay_est.add(key, delay_s)

    def on_fail(self, item):
        self.pred.pop((item.task_id, item.step), None)
        self.n_fail += 1
        self._ok_since_fail = 0
        self.headroom = min(self.cfg.headroom_max, self.headroom * 2 + 0.05)

    # -- retention ---------------------------------------------------------
    def expect_delay(self, key, true_delay=None):
        if self.oracle_delay and true_delay is not None:
            return true_delay
        return self.delay_est.predict(key, 1.0)

    def break_even_s(self, u: float) -> float:
        c = self.cfg
        if u <= c.u_lo:
            return c.t0_break_even_s
        if u >= c.u_hi:
            return 0.0
        return c.t0_break_even_s * (c.u_hi - u) / (c.u_hi - c.u_lo)

    def retain(self, ctx, key, view, true_delay=None):
        c = self.cfg
        if c.retention == "never":
            return 0.0
        if c.retention == "always":
            return INF
        if c.retention == "ttl":
            return c.ttl_s
        d = self.expect_delay(key, true_delay)
        used = view.used
        if c.pressure == "running":
            # retained contexts are evictable, so only running demand is real pressure;
            # the context being retained right now is no longer running.
            used = view.used - sum(r.ctx for r in view.retained)
        u = used / view.pool
        if d <= self.break_even_s(u):
            return d * c.safety_ttl_mult + 1.0
        return 0.0

    def evict_order(self, retained, view):
        if self.cfg.evict == "lru":
            return lru_order(retained, view.now)
        # farthest predicted resume first (Belady-style); overdue entries are
        # least trustworthy, so they go before anything that is still on time.
        def k(r):
            overdue = r.expect_return < view.now
            return (0 if overdue else 1, -(r.expect_return))
        return sorted(retained, key=k)


# ---------------------------------------------------------------------------
# Named configurations used by the experiments
# ---------------------------------------------------------------------------
def make_policy(spec: str) -> Policy:
    """Build a policy from a short name, e.g. ``fifo:4:never`` or ``mas:full``.

    ``fifo:<K>:<never|always|ttl<seconds>>``
    ``mas:<core|adm|adm+prio|full|full-oracle|prio+ret|adm+prio+always|adm+prio+ttl5|full-noadm>``
    Optional ``@key=value`` suffixes override :class:`MASConfig` fields.
    """
    base, *over = spec.split("@")
    parts = base.split(":")
    if parts[0] == "fifo":
        ret = parts[2] if len(parts) > 2 else "never"
        if ret.startswith("ttl"):
            ret = float(ret[3:])
        return FifoPolicy(int(parts[1]), ret)
    if parts[0] != "mas":
        raise ValueError(spec)
    variant = parts[1] if len(parts) > 1 else "full"
    table = {
        "adm": dict(use_priority=False, retention="never"),
        "adm+prio": dict(use_priority=True, retention="never"),
        "adm+prio+always": dict(use_priority=True, retention="always"),
        "core": dict(use_priority=True, retention="always"),          # final policy: see docs/phase2-design.md
        "adm+prio+ttl5": dict(use_priority=True, retention="ttl", ttl_s=5.0),
        "full": dict(use_priority=True, retention="adaptive"),
        "full-oracle": dict(use_priority=True, retention="adaptive"),
        "full-noadm": dict(use_admission=False, use_priority=True, retention="adaptive"),
        "adm+ret": dict(use_priority=False, retention="adaptive"),
    }
    cfg = MASConfig(**table[variant])
    cfg.name = spec
    for o in over:
        k, v = o.split("=")
        cur = getattr(cfg, k)
        setattr(cfg, k, type(cur)(v) if not isinstance(cur, bool) else v in ("1", "true", "True"))
    pol = MemoryAwarePolicy(cfg)
    pol.oracle_delay = variant == "full-oracle"
    return pol
