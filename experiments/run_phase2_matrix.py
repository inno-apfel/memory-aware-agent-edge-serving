"""Batch driver for the real-server Phase 2 evaluation (resumable; one fresh llama-server per run).

Stages (run in this order; each skips runs whose summary.json already exists):

  capacity  burst run of fifo:4:always -> capacity.json (tasks/s), used to turn a load factor rho into an arrival rate
  pressure  pool size x fixed K, burst -> pressure.csv   (pick a pool where large K fails but small K does not)
  pressure-mas  fifo:8 vs MAS(kmax=8) vs MAS without admission, burst, in the pools where fixed K fails -> pressure_mas.csv
  dev       choose best fixed K (never / always) and MAS kmax on DEV seeds only -> dev_select.json
  eval      4 policies x tool delays x loads x repeats on HELD-OUT seeds; order rotated per repeat

    python -m experiments.run_phase2_matrix --stage capacity --binary /path/llama-server
    python -m experiments.run_phase2_matrix --stage pressure --pools 3072 4096 6144
    python -m experiments.run_phase2_matrix --stage dev --pool 4096
    python -m experiments.run_phase2_matrix --stage eval --pool 4096 --repeats 3
Add --dry-run to list the runs and the estimated count without starting a server.
"""
import argparse
import csv
import itertools
import json
import random
from pathlib import Path

import yaml

from workloads.agent_chain import generate

DEV_SEEDS = [1]
EVAL_SEEDS = [101, 102, 103, 104, 105]
MAS_BASE = "mas:core@headroom0=0.1@continuation_bonus_s=200"
FAIL_COST = 3600.0


def cost(s):
    """Dev selection cost from a summary: P95 if nothing failed, else a large penalty ordered by #failures."""
    if s["completed"] == 0:
        return FAIL_COST * 2
    return s["p95_s"] if s["failed"] == 0 else FAIL_COST + s["failed"]


def cfg_for(root, base_cfg, pool, slots=16):
    path = root / f"config-pool{pool}.yml"
    c = yaml.safe_load(Path(base_cfg).read_text())
    c["server"]["context_size"] = pool
    c["server"]["parallel_slots"] = slots
    # Erase is our eviction primitive; llama-server refuses it without --slot-save-path.
    slots_dir = root / "slots"
    slots_dir.mkdir(parents=True, exist_ok=True)
    c["server"]["slot_save_path"] = str(slots_dir.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump(c)
    # Config is identical across runs at the same pool; avoid rewriting an existing file
    # (some sandboxes deny overwrites, which would abort an otherwise resumable matrix run).
    if not path.exists() or path.read_text() != content:
        path.write_text(content)
    return path


def eval_policies(sel):
    return {
        "p1-fifo-never": f"fifo:{sel['k_never']}:never",
        "fifo-always": f"fifo:{sel['k_always']}:always",
        "mas-core": f"{MAS_BASE}@kmax={sel['mas_kmax']}",
        "mas-noprio": f"{MAS_BASE}@kmax={sel['mas_kmax']}@use_priority=0",
    }


def plan(a, root):
    """Return a list of dicts(label, stage, policy, pool, seed, delay, rate/rho, count)."""
    runs = []
    cap = _load(root / "capacity.json")
    if a.stage == "capacity":
        runs.append(dict(stage="capacity", label="capacity", policy="fifo:4:always", pool=a.pool, seed=0,
                         delay=a.capacity_delay, rho=None, count=a.count))
    elif a.stage == "pressure":
        for pool, k in itertools.product(a.pools, a.ks):
            runs.append(dict(stage="pressure", label=f"p{pool}-k{k}", policy=f"fifo:{k}:always", pool=pool, seed=1,
                             delay=a.capacity_delay, rho=None, count=a.count))
    elif a.stage == "pressure-mas":
        # Same burst workload as the pressure stage. Only admission differs between mas8 and mas8-noadm; only the
        # scheduler differs between fifo8 and mas8. This is the real-hardware test of memory-aware admission.
        for pool, seed in itertools.product(a.pools, a.seeds):
            for name, spec in (("fifo8", "fifo:8:always"), ("mas8", f"{MAS_BASE}@kmax=8"),
                               ("mas8-noadm", f"{MAS_BASE}@kmax=8@use_admission=0")):
                runs.append(dict(stage="pressure-mas", label=f"p{pool}-{name}-s{seed}", policy=spec, pool=pool,
                                 seed=seed, delay=a.capacity_delay, rho=None, count=a.count, name=name))
    elif a.stage == "dev":
        for seed in DEV_SEEDS:
            for k in a.dev_k_always:
                runs.append(dict(stage="dev", label=f"always-k{k}-s{seed}", policy=f"fifo:{k}:always", pool=a.pool,
                                 seed=seed, delay=2.0, rho=a.loads[0], count=a.count))
            for k in a.dev_k_never:
                runs.append(dict(stage="dev", label=f"never-k{k}-s{seed}", policy=f"fifo:{k}:never", pool=a.pool,
                                 seed=seed, delay=2.0, rho=a.loads[0], count=a.count))
            for k in a.dev_kmax:
                runs.append(dict(stage="dev", label=f"mas-kmax{k}-s{seed}", policy=f"{MAS_BASE}@kmax={k}", pool=a.pool,
                                 seed=seed, delay=2.0, rho=a.loads[0], count=a.count))
    elif a.stage == "eval":
        sel = _load(root / "dev_select.json") or dict(k_never=4, k_always=4, mas_kmax=5)
        pols = eval_policies(sel)
        for rep in range(a.repeats):
            cells = [(n, d, r) for n in pols for d in a.delays for r in a.loads]
            random.Random(rep).shuffle(cells)             # rotated order: no policy always runs first/last
            for n, d, r in cells:
                runs.append(dict(stage="eval", label=f"{n}__d{d:g}__rho{r:g}__rep{rep}", policy=pols[n], pool=a.pool,
                                 seed=EVAL_SEEDS[rep % len(EVAL_SEEDS)], delay=d, rho=r, count=a.count,
                                 name=n, rep=rep))
    for r in runs:
        r["rate"] = None if r["rho"] is None else (r["rho"] * cap["capacity_tasks_per_s"] if cap else None)
    return runs


def _load(p):
    return json.loads(p.read_text()) if p.exists() else None


def execute(a, root, runs):
    from experiments.run_phase2_real import run_one
    for r in runs:
        out = root / r["stage"] / r["label"]
        if (out / "summary.json").exists():
            continue
        if r["rho"] is not None and r["rate"] is None:
            raise SystemExit("capacity.json missing: run --stage capacity first")
        tasks = generate(r["count"], r["seed"], a.mix, r["delay"], r["rate"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "workload.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
        (out / "run_spec.json").write_text(json.dumps(r, indent=2))
        print(f"[{r['stage']}] {r['label']}  policy={r['policy']} pool={r['pool']}", flush=True)
        s = run_one(r["policy"], tasks, out, cfg_for(root, a.config, r["pool"]), a.binary, a.library_path, a.timeout)
        print(f"    completed {s['completed']}/{s['tasks']}  p95={s['p95_s']}  drain={s['drain_s']:.1f}", flush=True)


def finish(a, root):
    """Post-process a stage once its runs exist."""
    summ = lambda d: json.loads((d / "summary.json").read_text())
    if a.stage == "capacity":
        s = summ(root / "capacity" / "capacity")
        (root / "capacity.json").write_text(json.dumps(dict(
            capacity_tasks_per_s=s["completed"] / s["drain_s"], source=s["policy"], note="burst, tool delay "
            f"{a.capacity_delay}s; not a bound for any policy")))
    elif a.stage == "pressure":
        rows = [dict(pool=int(r.name.split("-")[0][1:]), k=int(r.name.split("-k")[1]), **{
            k: summ(r)[k] for k in ("completed", "failed", "drain_s", "p95_s", "peak_rss_bytes")})
            for r in sorted((root / "pressure").glob("p*-k*")) if (r / "summary.json").exists()]
        with (root / "pressure.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    elif a.stage == "pressure-mas":
        rows = []
        for d in sorted((root / "pressure-mas").glob("p*-s*")):
            if (d / "summary.json").exists():
                sp = json.loads((d / "run_spec.json").read_text())
                rows.append(dict(pool=sp["pool"], seed=sp["seed"], name=sp["name"], **{k: summ(d)[k] for k in (
                    "completed", "failed", "drain_s", "p50_s", "p95_s", "evictions", "peak_rss_bytes")}))
        with (root / "pressure_mas.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    elif a.stage == "dev":
        best, costs = {}, {}
        for d in sorted((root / "dev").glob("*-s*")):
            if not (d / "summary.json").exists():
                continue
            fam, rest = d.name.split("-", 1)[0], d.name.split("-", 1)[1]        # always | never | mas
            num = int("".join(ch for ch in rest.split("-s")[0] if ch.isdigit()))
            costs.setdefault(fam, {}).setdefault(num, []).append(cost(summ(d)))
        for fam, key in (("always", "k_always"), ("never", "k_never"), ("mas", "mas_kmax")):
            if fam in costs:
                tot = {k: sum(v) / len(v) for k, v in costs[fam].items()}
                best[key] = min(tot, key=tot.get)
                best[key + "_costs"] = tot
        (root / "dev_select.json").write_text(json.dumps(best, indent=2))
        print(best)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["capacity", "pressure", "pressure-mas", "dev", "eval"])
    ap.add_argument("--root", default="results/p2-real")
    ap.add_argument("--config", default="phase2-cpu.yml")
    ap.add_argument("--binary")
    ap.add_argument("--library-path")
    ap.add_argument("--pool", type=int, default=4096)
    ap.add_argument("--pools", type=int, nargs="+", default=[3072, 4096, 6144, 12288])
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2], help="pressure-mas workload seeds")
    ap.add_argument("--count", type=int, default=32, help="tasks per run")
    ap.add_argument("--mix", default="agent")
    ap.add_argument("--delays", type=float, nargs="+", default=[0.1, 2.0, 10.0])
    ap.add_argument("--loads", type=float, nargs="+", default=[1.1])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--capacity-delay", type=float, default=2.0)
    ap.add_argument("--dev-k-always", type=int, nargs="+", default=[2, 4, 6, 8])
    ap.add_argument("--dev-k-never", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--dev-kmax", type=int, nargs="+", default=[4, 6])
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    runs = plan(a, root)
    todo = [r for r in runs if not (root / r["stage"] / r["label"] / "summary.json").exists()]
    print(f"{len(runs)} runs in stage '{a.stage}', {len(todo)} still to do")
    if a.dry_run:
        for r in todo:
            print("  ", r["label"], r["policy"], "pool", r["pool"], "rate", r["rate"])
        return
    execute(a, root, runs)
    finish(a, root)


if __name__ == "__main__":
    main()
