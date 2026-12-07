"""Aggregate real-server Phase 2 runs (results/p2-real) and overlay them on the simulation.

Outputs in results/p2-real/{tables,figures}:
  eval_summary.csv/.md   mean +- sd over repeats per (policy, tool delay, load)
  paired_ratios.csv      per-repeat P95 / re-prefill ratios vs fifo-always
  fig_real_vs_sim.png    ratios vs FIFO-K* always: real points (min-max over repeats) on the simulated lines
  fig_real_pressure.png  failed tasks per (pool, K) from the pressure stage
Ratios (not absolute seconds) are compared because the simulated agent steps generate more tokens than the
real copy/lookup steps; the claim under test is the *direction and rough size* of the effect.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/p2-real")
SIM = Path("results/phase2")
METRICS = ["completed", "failed", "drain_s", "goodput", "p50_s", "p95_s", "p99_s", "cont_wait_p95_s",
           "reprefill_tokens", "evictions", "peak_rss_mib", "policy_us_per_call"]
ORDER = ["p1-fifo-never", "fifo-always", "mas-noprio", "mas-core"]


def load():
    rows = []
    for d in sorted((ROOT / "eval").glob("*")):
        if not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        spec = json.loads((d / "run_spec.json").read_text())
        s.update(name=spec["name"], delay=spec["delay"], rho=spec["rho"], rep=spec["rep"], pool=spec["pool"])
        s["validation_failed"] = s["statuses"].get("validation_failed", 0)
        s["peak_rss_mib"] = (s["peak_rss_bytes"] or 0) / 2**20
        rows.append(s)
    return pd.DataFrame(rows)


def main():
    df = load()
    if df.empty:
        raise SystemExit(f"no eval runs under {ROOT}/eval")
    T, F = ROOT / "tables", ROOT / "figures"
    T.mkdir(exist_ok=True)
    F.mkdir(exist_ok=True)
    g = df.groupby(["name", "delay", "rho"])
    mean, sd, n = g[METRICS].mean(), g[METRICS].std(ddof=1), g.size()
    out = mean.add_suffix("_mean").join(sd.add_suffix("_sd")).join(n.rename("repeats")).reset_index()
    out["name"] = pd.Categorical(out["name"], ORDER, ordered=True)
    out = out.sort_values(["delay", "rho", "name"])
    out.to_csv(T / "eval_summary.csv", index=False)
    md = ["| policy | delay | load | n | completed | failed | P50 s | P95 s (=max, n=12) | P99 s | cont-wait P95 s | re-prefill tok | peak RSS MiB |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda r, c, d=1: f"{r[c + '_mean']:.{d}f} ± {0 if np.isnan(r[c + '_sd']) else r[c + '_sd']:.{d}f}"
    for _, r in out.iterrows():
        md.append(f"| {r['name']} | {r['delay']:g} | {r['rho']:g} | {int(r['repeats'])} | {f(r, 'completed')} | {f(r, 'failed')} | "
                  f"{f(r, 'p50_s')} | {f(r, 'p95_s')} | {f(r, 'p99_s')} | {f(r, 'cont_wait_p95_s')} | "
                  f"{f(r, 'reprefill_tokens', 0)} | {f(r, 'peak_rss_mib', 0)} |")
    (T / "eval_summary.md").write_text("\n".join(md))

    # paired ratios per repeat
    rat = []
    for (delay, rho, rep), s in df.groupby(["delay", "rho", "rep"]):
        base = s[s.name == "fifo-always"]
        if base.empty:
            continue
        b = base.iloc[0]
        for _, r in s.iterrows():
            rat.append(dict(delay=delay, rho=rho, rep=rep, name=r["name"],
                            p95_ratio=r["p95_s"] / b["p95_s"] if b["p95_s"] and r["p95_s"] else np.nan,
                            reprefill_ratio=(r["reprefill_tokens"] / b["reprefill_tokens"]) if b["reprefill_tokens"] else np.nan,
                            cont_wait_ratio=(r["cont_wait_p95_s"] / b["cont_wait_p95_s"])
                            if b.get("cont_wait_p95_s") and r.get("cont_wait_p95_s") else np.nan,
                            failed=r["failed"], base_failed=b["failed"]))
    rat = pd.DataFrame(rat)
    rat.to_csv(T / "paired_ratios.csv", index=False)

    # figure: real vs sim
    sim = pd.read_csv(SIM / "eval_delay.csv") if (SIM / "eval_delay.csv").exists() else None
    simname = {"p1-fifo-never": "FIFO-K* never (Phase 1)", "mas-core": "MAS core", "mas-noprio": "MAS -priority"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    # x axis: tool delay (main evaluation). If only one delay was run and the *load* varies (results/p2-real-loads),
    # use the load factor instead; pooling different loads into one point would be meaningless.
    xkey = "delay" if rat.delay.nunique() > 1 else "rho"
    delays = sorted(rat[xkey].unique())
    for name, col in (("p1-fifo-never", "#999999"), ("mas-noprio", "#e377c2"), ("mas-core", "#d62728")):
        # FIFO-always never re-prefills, so a reprefill ratio to it is 0/0 (NaN).
        # Use the continuation-wait ratio instead; absolute reprefill tokens are in eval_summary.md.
        for a_, metric, sim_col, ttl in ((ax[0], "p95_ratio", "p95", "P95 latency / FIFO-K* always"),
                                         (ax[1], "cont_wait_ratio", "cont_wait_p95",
                                          "Continuation wait P95 / FIFO-K* always")):
            if sim is not None and simname.get(name) and xkey == "delay":
                s = sim.groupby(["tool_delay", "label"])[sim_col].mean().unstack("label")
                s = s[s.index.isin(delays)] if xkey == "delay" else s.iloc[0:0]
                if simname[name] in s:
                    a_.plot(range(len(s)), (s[simname[name]] / s["FIFO-K* always"]).values, "-", color=col, alpha=.5,
                            label=f"{name} (sim)")
            r = rat[rat.name == name].groupby(xkey)[metric].agg([_gmean, "min", "max"]).reindex(delays)
            r = r.rename(columns={"_gmean": "mean"})   # geometric mean, same statistic as the tables
            a_.errorbar(range(len(delays)), r["mean"], yerr=[(r["mean"] - r["min"]).clip(lower=0), (r["max"] - r["mean"]).clip(lower=0)], fmt="o", color=col,
                        capsize=3, label=f"{name} (real)")
            a_.axhline(1, color="k", lw=.6)
            a_.set_xticks(range(len(delays)), [f"{d:g}" for d in delays]); a_.set_xlabel("tool delay (s)" if xkey == "delay" else "load factor rho")
            a_.set_title(ttl, fontsize=9); a_.set_yscale("log"); a_.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    fl = df.groupby([xkey, "name"])["failed"].mean().unstack("name").reindex(columns=ORDER)
    fl.plot.bar(ax=ax[2], color=["#999999", "#1f77b4", "#e377c2", "#d62728"], width=.8)
    ax[2].set_title("Failed tasks per run (real; mean over repeats)", fontsize=9); ax[2].set_xlabel("tool delay (s)" if xkey == "delay" else "load factor rho")
    fig.tight_layout(); fig.savefig(F / "fig_real_vs_sim.png", dpi=140); plt.close(fig)

    pr = ROOT / "pressure.csv"
    if pr.exists():
        p = pd.read_csv(pr)
        piv = p.pivot(index="pool", columns="k", values="failed")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.imshow(piv.values, cmap="Reds", aspect="auto")
        ax.set_xticks(range(len(piv.columns)), piv.columns); ax.set_yticks(range(len(piv.index)), piv.index)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center")
        ax.set_xlabel("fixed K"); ax.set_ylabel("KV pool (tokens)"); ax.set_title("Real: failed tasks (burst)")
        fig.tight_layout(); fig.savefig(F / "fig_real_pressure.png", dpi=140); plt.close(fig)
    tasks = task_table()
    if not tasks.empty:
        print(paired_stats(df, tasks, T).round(3).to_string(index=False))
        print(fairness_real(tasks, T).round(2).to_string(index=False))
    print(memory_table(df, T).round(1).to_string(index=False))
    g = pressure_mas(T, F)
    if g is not None:
        print(g.to_string())
    print("wrote", T, F)


def _gmean(x):
    """Geometric mean of positive ratios (NaN-safe); the ratio tables use the same statistic."""
    v = np.asarray(x, float)
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.exp(np.log(v).mean())) if len(v) else np.nan


def task_table():
    """Per-task rows from every eval run's tasks.jsonl (needed for means, fairness and paired tests)."""
    rows = []
    for d in sorted((ROOT / "eval").glob("*")):
        if not (d / "tasks.jsonl").exists():
            continue
        spec = json.loads((d / "run_spec.json").read_text())
        for line in (d / "tasks.jsonl").read_text().splitlines():
            t = json.loads(line)
            rows.append(dict(name=spec["name"], delay=spec["delay"], rho=spec["rho"], rep=spec["rep"], task_id=t["task_id"],
                             task_type=t.get("task_type"), status=t["status"], latency=t.get("latency_s")))
    return pd.DataFrame(rows)


def geo_ci(ratios, n=5000, seed=0):
    r = np.asarray(ratios, float)
    rng = np.random.default_rng(seed)
    bs = [np.exp(np.log(rng.choice(r, len(r))).mean()) for _ in range(n)]
    return float(np.exp(np.log(r).mean())), np.percentile(bs, [2.5, 97.5])


def paired_stats(df, tasks, T):
    """Geometric-mean ratio a/b over (delay, load, repeat) pairs, bootstrap 95% CI, wins.

    NOTE: with 12 tasks per run the nearest-rank P95 is the maximum latency, so p50 and mean latency are
    reported next to it. Pairs are (delay x rho x repeat); rho is kept separate so adding a second load
    cannot silently mix loads into one ratio. Pairs per load are unchanged (9 for delay x repeat)."""
    mean = (tasks[tasks.status == "completed"]
            .groupby(["name", "delay", "rho", "rep"]).latency.mean().rename("mean_lat").reset_index())
    d = df.merge(mean, on=["name", "delay", "rho", "rep"])
    out = []
    for a, b in (("mas-core", "fifo-always"), ("mas-noprio", "fifo-always"), ("mas-core", "mas-noprio"),
                 ("p1-fifo-never", "fifo-always")):
        for rho, sub in d.groupby("rho"):
            for m in ("mean_lat", "p50_s", "p95_s", "drain_s", "cont_wait_p95_s"):
                A = sub[sub.name == a].set_index(["delay", "rep"])[m]
                B = sub[sub.name == b].set_index(["delay", "rep"])[m]
                r = (A / B).replace([np.inf, -np.inf], np.nan).dropna()
                r = r[r > 0]
                if len(r) < 3:
                    continue
                g, (lo, hi) = geo_ci(r)
                out.append(dict(rho=rho, a=a, b=b, metric=m, geomean_ratio=g, ci_lo=lo, ci_hi=hi,
                                a_wins=int((r < 1).sum()), pairs=len(r),
                                significant=bool(hi < 1 or lo > 1)))
    res = pd.DataFrame(out)
    res.to_csv(T / "paired_stats.csv", index=False)
    return res


def fairness_real(tasks, T):
    ok = tasks[tasks.status == "completed"]
    by = ok.groupby(["task_type", "name"]).latency.agg(mean="mean", median="median", max="max", n="count").reset_index()
    by.to_csv(T / "fairness_real_by_type.csv", index=False)
    pv = ok.pivot_table(index=["delay", "rho", "rep", "task_id", "task_type"], columns="name", values="latency").dropna()
    rows = []
    for pol in ("mas-core", "mas-noprio"):
        pv[f"ratio_{pol}"] = pv[pol] / pv["fifo-always"]
        for tt, g in pv.groupby("task_type"):
            rows.append(dict(policy=pol, task_type=tt, n=len(g), geomean_ratio_vs_fifo_always=float(np.exp(np.log(g[f"ratio_{pol}"]).mean())),
                             share_slower=float((g[f"ratio_{pol}"] > 1).mean()), worst_ratio=float(g[f"ratio_{pol}"].max())))
        rows.append(dict(policy=pol, task_type="ALL", n=len(pv), geomean_ratio_vs_fifo_always=float(np.exp(np.log(pv[f"ratio_{pol}"]).mean())),
                         share_slower=float((pv[f"ratio_{pol}"] > 1).mean()), worst_ratio=float(pv[f"ratio_{pol}"].max())))
    pd.DataFrame(rows).to_csv(T / "fairness_real_paired.csv", index=False)
    return pd.DataFrame(rows)


def memory_table(df, T):
    """Peak process RSS vs KV pool: memory is bounded by (static + pool) by construction."""
    rows = []
    pr = ROOT / "pressure.csv"
    if pr.exists():
        p = pd.read_csv(pr)
        rows += [dict(source="pressure", pool=k, rss_mib=v / 2**20) for k, v in p.groupby("pool").peak_rss_bytes.mean().items()]
    rows += [dict(source="eval", pool=k, rss_mib=v / 2**20) for k, v in df.groupby("pool").peak_rss_bytes.mean().items()]
    m = pd.DataFrame(rows)
    base = m[m.source == "pressure"].sort_values("pool")
    if len(base) >= 2:
        slope = (base.rss_mib.iloc[-1] - base.rss_mib.iloc[0]) / (base.pool.iloc[-1] - base.pool.iloc[0])
        m["kv_kib_per_token_measured"] = slope * 1024
        m["kv_kib_per_token_theory"] = 36864 / 1024
    m.to_csv(T / "rss_vs_pool.csv", index=False)
    return m


def pressure_mas(T, F):
    """Admission check in the memory-pressure regime.

    Comparison metrics are completed-task counts and completed tasks per second (completed / drain). Makespan
    and the median latency of *completed* tasks are NOT comparable across policies here: a failed task ends
    early (shortening makespan) and the median of 3-4 survivors is not the median of 12 tasks."""
    pm = ROOT / "pressure_mas.csv"
    if not pm.exists():
        return None
    p = pd.read_csv(pm)
    p["tasks_per_s"] = p["completed"] / p["drain_s"]
    p.to_csv(T / "pressure_mas_runs.csv", index=False)
    g = p.groupby(["pool", "name"]).agg(
        completed_mean=("completed", "mean"), completed_min=("completed", "min"), completed_max=("completed", "max"),
        failed_mean=("failed", "mean"), drain_mean=("drain_s", "mean"),
        tasks_per_s_pooled=("completed", "sum"), evictions_mean=("evictions", "mean")).reset_index()
    tot = p.groupby(["pool", "name"]).drain_s.sum().reset_index(name="drain_total")
    g = g.merge(tot, on=["pool", "name"])
    g["tasks_per_s_pooled"] = g["tasks_per_s_pooled"] / g["drain_total"]
    g = g.drop(columns="drain_total").round(4)
    g.to_csv(T / "pressure_mas_summary.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    names = ["fifo8", "mas8-noadm", "mas8"]
    cols = ["#1f77b4", "#ff7f0e", "#d62728"]
    pools = sorted(p.pool.unique())
    w = .27
    for a_, metric, ttl in ((ax[0], "completed", "Completed tasks of 12 (burst, K=8 / kmax=8)"),
                            (ax[1], "tasks_per_s", "Completed tasks/s: bars pooled over seeds, dots per seed")):
        for i, (n, c) in enumerate(zip(names, cols)):
            # bars: completed count = mean over seeds; throughput = pooled (sum completed / sum drain), as in the report table
            sel = lambda q: p[(p.pool == q) & (p.name == n)]
            v = [sel(q)[metric].mean() if metric == "completed" else sel(q).completed.sum() / sel(q).drain_s.sum()
                 for q in pools]
            a_.bar(np.arange(len(pools)) + i * w, v, w, label=n, color=c)
            for j, q in enumerate(pools):
                pts = p[(p.pool == q) & (p.name == n)][metric].values
                a_.plot([j + i * w] * len(pts), pts, "k.", ms=4)
        a_.set_xticks(np.arange(len(pools)) + w, [str(q) for q in pools]); a_.set_xlabel("KV pool (tokens); dots = seeds")
        a_.set_title(ttl, fontsize=9)
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig_real_pressure_mas.png", dpi=140); plt.close(fig)
    return g


if __name__ == "__main__":
    main()
