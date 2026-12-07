"""Simulator calibration report against Phase 1 CPU numbers (Table 3 of the Phase 1 writeup).

What is *fitted* vs *predicted* is stated explicitly in the output:
  fitted     K=2 drain / TTFT P50 / TTFT P95 (these were used to pick t0, t1, prefill_tps)
  derived    static footprint 2310 MiB = 3750 MiB (smallest passing cap) - 1440 MiB (40960 tok * 36 KiB)
  predicted  K-dependence of drain time (no Phase 1 CPU K sweep exists) -> must be measured on the real server
"""
import json
from pathlib import Path

from experiments.p2_lib import HW0, OUT, pct
from src.kvsim import HW, make_workload, simulate
from src.policies import FifoPolicy

REAL = dict(drain_s=(236.98, 239.30), ttft_p50=(1.28, 1.31), ttft_p95=(7.57, 7.68), gen_tokens=3937, tasks_per_run=32)


def main():
    hw = HW0
    out = dict(hw=hw.__dict__, real_phase1_cpu_k2=REAL, sim={}, derived={})
    out["derived"]["kv_mib_40960_tokens"] = hw.kv_mib(40960)
    out["derived"]["static_mib"] = hw.static_mib
    out["derived"]["boundary_check_mib"] = hw.static_mib + hw.kv_mib(40960)
    for k in (1, 2, 4, 8):
        rs = []
        for seed in (20261103, 20261104, 20261105):
            specs = make_workload("base", 32, seed, rate=None, tool_delay=0.1)
            r = simulate(specs, FifoPolicy(k, "never"), 40960, hw)
            tt = [q["ttft"] for q in r.requests]
            rs.append(dict(drain=r.stats["makespan"], p50=pct(tt, .5), p95=pct(tt, .95),
                           gen=sum(t["gen_tokens_done"] for t in r.tasks)))
        out["sim"][f"K={k}"] = {m: sum(x[m] for x in rs) / len(rs) for m in rs[0]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
