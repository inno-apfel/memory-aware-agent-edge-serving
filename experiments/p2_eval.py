"""Held-out evaluation. Policies are the ones frozen by ``p2_tune.py`` on DEV seeds.

Experiments (``--exp`` selects; default all):
  load      mix x load factor (+ burst)          -> eval_load.csv
  delay     tool-delay sweep                     -> eval_delay.csv
  pool      KV-pool (memory budget) sweep        -> eval_pool.csv
  ctx       context-size sweep                   -> eval_ctx.csv
  hw        simulator-constant sensitivity       -> eval_hw.csv

``FIFO-oracleK`` is the best fixed K chosen *on the held-out seeds themselves*
for each scenario: an optimistic upper bound for any fixed-K scheme, reported
so that beating the dev-tuned baseline is not mistaken for beating every K.
"""

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from experiments.p2_lib import OUT, HELDOUT_SEEDS, HW0, MAIN_POOL, run_cell
from src.kvsim import HW

ORACLE_KS = [2, 3, 4, 6, 8, 12, 16]


def policies():
    sel = json.loads((OUT / "dev_selection.json").read_text())
    adaptive = min(sel["adaptive_retention_scores"], key=sel["adaptive_retention_scores"].get)
    return {
        "FIFO-K* never (Phase 1)": sel["best_fixed_per_retention"]["never"],
        "FIFO-K* ttl5": sel["best_fixed_per_retention"]["ttl5"],
        "FIFO-K* always": sel["best_fixed_per_retention"]["always"],
        "MAS core": sel["best_mas"],
        "MAS -admission": sel["ablation_specs"]["no_admission"],
        "MAS -priority": sel["ablation_specs"]["no_priority"],
        "MAS +adaptive retention": adaptive,
    }


def write(name, rows):
    keys = sorted({k for r in rows for k in r})
    with (OUT / f"eval_{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "rows", flush=True)


def sweep(scenarios, pols, oracle=True, hw=None):
    """scenarios: list of dicts(mix, rho, tool_delay, pool, ctx_scale, tag...)."""
    rows = []
    for sc in scenarios:
        kw = {k: sc[k] for k in ("mix", "rho", "tool_delay", "pool", "ctx_scale") if k in sc}
        kw.setdefault("pool", MAIN_POOL)
        cell_rows = defaultdict(list)
        for label, spec in pols.items():
            for seed in HELDOUT_SEEDS:
                r, _ = run_cell(spec, seed=seed, hw=hw, **kw)
                r.update(label=label, **{k: v for k, v in sc.items() if k not in r})
                rows.append(r)
        if oracle:
            by_k = {}
            for k in ORACLE_KS:
                rs = []
                for seed in HELDOUT_SEEDS:
                    r, _ = run_cell(f"fifo:{k}:always", seed=seed, hw=hw, **kw)
                    r.update(label="FIFO-oracleK", **{kk: v for kk, v in sc.items() if kk not in r})
                    rs.append(r)
                by_k[k] = rs
            best = min(by_k, key=lambda k: math.exp(sum(math.log(r["cost_p95"]) for r in by_k[k]) / len(by_k[k])))
            for r in by_k[best]:
                r["oracle_k"] = best
            rows.extend(by_k[best])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=["load", "delay", "pool", "ctx", "hw"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pols = policies()
    (OUT / "eval_policies.json").write_text(json.dumps(pols, indent=2))
    if "load" in a.exp:
        sc = [dict(mix=m, rho=r, tool_delay=2.0) for m in ("base", "agent", "ctxheavy", "light")
              for r in (0.5, 0.8, 1.1, 1.5, None)]
        write("load", sweep(sc, pols))
    if "delay" in a.exp:
        sc = [dict(mix="agent", rho=1.1, tool_delay=d) for d in (0.1, 0.5, 2.0, 10.0, 30.0, 60.0)]
        write("delay", sweep(sc, pols))
    if "pool" in a.exp:
        sc = [dict(mix="agent", rho=1.1, tool_delay=2.0, pool=p) for p in (6144, 8192, 12288, 16384, 24576, 40960)]
        write("pool", sweep(sc, pols))
    if "ctx" in a.exp:
        sc = [dict(mix="agent", rho=1.1, tool_delay=2.0, ctx_scale=c) for c in (0.5, 1.0, 1.5, 2.0)]
        write("ctx", sweep(sc, pols, oracle=False))
    if "hw" in a.exp:
        h = HW0
        variants = {"base": h, "prefill x0.5": replace(h, prefill_tps=h.prefill_tps / 2),
                    "prefill x2": replace(h, prefill_tps=h.prefill_tps * 2), "t0 x0.5": replace(h, t0=h.t0 / 2),
                    "t0 x2": replace(h, t0=h.t0 * 2), "t1 x2": replace(h, t1=h.t1 * 2)}
        rows = []
        for name, hw in variants.items():
            sc = [dict(mix="agent", rho=1.1, tool_delay=2.0, hw_variant=name)]
            rows += sweep(sc, pols, oracle=False, hw=hw)
        write("hw", rows)


if __name__ == "__main__":
    main()
