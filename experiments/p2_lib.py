"""Shared helpers for Phase 2 simulation experiments.

Cells, metrics and the development/held-out seed split live here so that the
tuning script and the evaluation script cannot disagree.

Seed discipline: DEV_SEEDS are the only seeds ever used to choose the best fixed
K, the retention break-even, or any other hyper-parameter. HELDOUT_SEEDS are
used once, in ``p2_eval.py``.
"""

from __future__ import annotations

import functools
import json
import math
import os
import statistics
from pathlib import Path

from src.kvsim import HW, TaskSpec, check_invariants, make_workload, simulate
from src.policies import make_policy

DEV_SEEDS = [1, 2, 3, 4]
HELDOUT_SEEDS = list(range(101, 111))
N_TASKS = 120
FAIL_PENALTY_S = 3600.0      # a failed task counts as this latency in cost
SLO_S = 300.0                # per-task latency SLO used for the on-time rate
MAIN_POOL = 12288            # tokens (~432 MiB KV; ~2.7 GiB process total)


def _load_hw():
    """Simulator constants. ``P2_HW_JSON=<file from scripts/fit_hw.py>`` replaces the Phase 1-derived defaults."""
    base = HW()
    p = os.environ.get("P2_HW_JSON")
    if p:
        fit = json.loads(Path(p).read_text())
        for k in ("t0", "t1", "t_kv", "prefill_tps", "chunk"):
            if k in fit:
                setattr(base, k, fit[k])
    return base


HW0 = _load_hw()
OUT = Path(os.environ.get("P2_OUT", "results/phase2"))   # set P2_OUT to keep a re-calibrated run separate


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(len(xs) * q) - 1)] if xs else float("nan")


@functools.lru_cache(maxsize=None)
def capacity(mix, tool_delay, ctx_scale=1.0):
    """Reference throughput (tasks/s): burst, unlimited pool, FIFO K=12 always-retain.

    Used only to express arrival rates as a load factor rho; it is not a bound
    on what any policy can do."""
    specs = make_workload(mix, 100, seed=0, rate=None, tool_delay=tool_delay, ctx_scale=ctx_scale)
    r = simulate(specs, make_policy("fifo:12:always"), 10**8, HW0)
    return 100 / r.stats["makespan"]


def run_cell(policy_spec, mix, seed, pool, rho=None, tool_delay=2.0, ctx_scale=1.0, n=N_TASKS,
             hw=None, check=True):
    """Run one (policy, workload, pool) cell and return a flat metrics dict."""
    rate = None if rho is None else rho * capacity(mix, tool_delay, ctx_scale)
    specs = make_workload(mix, n, seed, rate=rate, tool_delay=tool_delay, ctx_scale=ctx_scale)
    pol = make_policy(policy_spec)
    res = simulate(specs, pol, pool, hw or HW0)
    if check:
        check_invariants(res, specs)
    return summarize(res, dict(policy=policy_spec, mix=mix, seed=seed, pool=pool, rho=rho,
                               tool_delay=tool_delay, ctx_scale=ctx_scale), hw or HW0), res


def summarize(res, meta, hw):
    t = res.tasks
    ok = [x for x in t if x["status"] == "ok"]
    lat = [x["latency"] for x in ok]
    all_lat = [x["latency"] if x["status"] == "ok" else FAIL_PENALTY_S for x in t]
    slow = [x["latency"] / x["ideal"] for x in ok]
    req = [q for q in res.requests]
    cont = [q["queue_s"] for q in req if q["step"] > 0]
    ttft = [q["ttft"] for q in req if q["ttft"] is not None]
    st = res.stats
    row = dict(meta)
    row.update(
        n=len(t), completed=len(ok), failed=len(t) - len(ok),
        fail_rate=(len(t) - len(ok)) / len(t),
        makespan=st["makespan"], goodput=len(ok) / st["makespan"],
        tok_per_s=sum(x["gen_tokens_done"] for x in ok) / st["makespan"],
        p50=pct(lat, .5), p95=pct(lat, .95), p99=pct(lat, .99), mean_lat=statistics.fmean(lat) if lat else float("nan"),
        cost_p95=pct(all_lat, .95), cost_mean=statistics.fmean(all_lat),
        slo_rate=sum(1 for x in t if x["status"] == "ok" and x["latency"] <= SLO_S) / len(t),
        queue_mean=statistics.fmean(x["queue_s"] for x in ok) if ok else float("nan"),
        cont_wait_p95=pct(cont, .95) if cont else 0.0, cont_wait_max=max(cont) if cont else 0.0,
        ttft_p50=pct(ttft, .5), ttft_p95=pct(ttft, .95),
        slow_mean=statistics.fmean(slow) if slow else float("nan"), slow_p95=pct(slow, .95),
        reprefill_tokens=sum(x["reprefill_tokens"] for x in t),
        resume_hit_rate=(sum(x["resumes_hit"] for x in t) / max(1, sum(x["resumes"] for x in t))),
        peak_util=st["peak_util"], mean_util=st["mean_util"], peak_kv_mib=st["peak_kv_mib"],
        pool_total_mib=st["peak_total_mib"], n_evict=st["n_evict"], n_kvfail=st["n_kvfail"],
        policy_time_s=st["policy_time_s"], policy_calls=st["policy_calls"],
        policy_us_per_call=1e6 * st["policy_time_s"] / max(1, st["policy_calls"]),
        iterations=st["iterations"],
    )
    # per-type mean slowdown (fairness)
    for kind in ("short", "long_ctx", "long_out", "chain3", "agent"):
        s = [x["latency"] / x["ideal"] for x in ok if x["task_type"] == kind]
        row[f"slow_{kind}"] = statistics.fmean(s) if s else float("nan")
        row[f"n_{kind}"] = sum(1 for x in t if x["task_type"] == kind)
        row[f"fail_{kind}"] = sum(1 for x in t if x["task_type"] == kind and x["status"] != "ok")
    return row
