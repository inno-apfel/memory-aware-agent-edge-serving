"""Choose the best fixed-K baselines and MAS hyper-parameters on DEV seeds only.

Selection criterion: geometric mean over dev cells of ``cost_p95`` (P95 latency
with every failed task charged ``FAIL_PENALTY_S``), so a configuration cannot
win by failing tasks. Writes ``results/phase2/dev_tuning.csv`` and
``dev_selection.json``.
"""

import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from experiments.p2_lib import OUT, DEV_SEEDS, MAIN_POOL, run_cell

DEV_CELLS = [(mix, d, rho) for mix in ("agent", "ctxheavy", "base")
             for d in (0.5, 2.0, 10.0, 30.0) for rho in (0.8, 1.3)]
KS = [1, 2, 3, 4, 6, 8, 12, 16]
RETENTIONS = ["never", "always", "ttl5"]


def evaluate(spec, tag, rows):
    logs = []
    for mix, d, rho in DEV_CELLS:
        for seed in DEV_SEEDS:
            r, _ = run_cell(spec, mix, seed, MAIN_POOL, rho=rho, tool_delay=d)
            r["tag"] = tag
            rows.append(r)
            logs.append(math.log(r["cost_p95"]))
    return math.exp(sum(logs) / len(logs))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, score = [], {}
    for ret, k in itertools.product(RETENTIONS, KS):
        spec = f"fifo:{k}:{ret}"
        score[spec] = evaluate(spec, "fixed", rows)
        print(f"{spec:18s} {score[spec]:9.1f}", flush=True)
    best_fixed = {ret: min((s for s in score if s.endswith(":" + ret)), key=score.get) for ret in RETENTIONS}
    best_any = min(score, key=score.get)

    # MAS core: tune kmax, eviction order, initial headroom, then the continuation bonus (dev only).
    core_score = {}
    for km, ev, h0 in itertools.product((4, 5, 6, 8, 10, 12, 16), ("belady", "lru"), (0.02, 0.05, 0.10)):
        spec = f"mas:core@kmax={km}@evict={ev}@headroom0={h0}"
        core_score[spec] = evaluate(spec, "mas-core-grid", rows)
    best_core = min(core_score, key=core_score.get)
    bonus_score = {}
    for b in (0, 20, 60, 200):
        spec = best_core + f"@continuation_bonus_s={b}"
        bonus_score[spec] = evaluate(spec, "mas-bonus", rows)
    best_bonus = min(bonus_score, key=bonus_score.get)
    # ablations on the tuned core: drop admission, drop priority, adaptive retention (negative result)
    abl = {"no_admission": best_bonus + "@use_admission=0", "no_priority": best_bonus + "@use_priority=0"}
    abl_score = {k: evaluate(v, "ablation", rows) for k, v in abl.items()}
    adaptive_score = {}
    for t0 in (3, 8, 15, 30, 60):
        spec = best_bonus.replace("mas:core", "mas:full") + f"@t0_break_even_s={t0}@u_lo=0.85@u_hi=0.98"
        adaptive_score[spec] = evaluate(spec, "adaptive-retention", rows)

    keys = sorted({k for r in rows for k in r})
    with (OUT / "dev_tuning.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (OUT / "dev_selection.json").write_text(json.dumps(dict(
        dev_seeds=DEV_SEEDS, pool=MAIN_POOL, cells=DEV_CELLS, criterion="geomean cost_p95",
        fixed_scores=score, best_fixed_per_retention=best_fixed, best_fixed_overall=best_any,
        core_grid_scores=core_score, best_core=best_core, bonus_scores=bonus_score,
        best_mas=best_bonus, ablation_scores=abl_score, ablation_specs=abl,
        adaptive_retention_scores=adaptive_score), indent=2))
    print(json.dumps(dict(best_fixed=best_fixed, best_any=best_any, best_core=best_core,
                          best_mas=best_bonus, ablations=abl_score, adaptive=adaptive_score), indent=2))


if __name__ == "__main__":
    sys.exit(main())
