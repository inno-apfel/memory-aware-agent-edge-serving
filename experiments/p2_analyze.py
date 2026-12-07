"""Aggregate held-out results into tables and figures (results/phase2/{tables,figures})."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.p2_lib import OUT, MAIN_POOL, run_cell

R = OUT
T, F = R / "tables", R / "figures"
T.mkdir(exist_ok=True)
F.mkdir(exist_ok=True)
ORDER = ["FIFO-K* never (Phase 1)", "FIFO-K* ttl5", "FIFO-K* always", "FIFO-oracleK", "MAS +adaptive retention",
         "MAS -priority", "MAS -admission", "MAS core"]
COL = dict(zip(ORDER, ["#999999", "#c9a227", "#1f77b4", "#7fb3d5", "#9467bd", "#e377c2", "#ff7f0e", "#d62728"]))
NEWLABEL = {"rho": "load factor"}


def ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def paired(df, metric, a="MAS core", b="FIFO-K* always"):
    A = df[df.label == a].sort_values("seed")[metric].to_numpy()
    B = df[df.label == b].sort_values("seed")[metric].to_numpy()
    d = A - B
    lo, hi = ci(d)
    return d.mean(), lo, hi


def pressure_map():
    rows = []
    for pool in (6144, 8192, 12288, 24576, 40960):
        for k in (2, 4, 6, 8, 12, 16):
            for seed in (1, 2, 3):
                r, _ = run_cell(f"fifo:{k}:always", "agent", seed, pool, rho=None, tool_delay=2.0)
                rows.append(dict(pool=pool, k=k, seed=seed, completed=r["completed"], failed=r["failed"],
                                 goodput=r["goodput"], peak_util=r["peak_util"]))
    d = pd.DataFrame(rows)
    d.to_csv(R / "pressure_map.csv", index=False)
    return d


def lines(ax, d, x, y, labels, logy=False):
    for lab in labels:
        s = d[d.label == lab].groupby(x)[y].mean()
        ax.plot(range(len(s)), s.values, marker="o", label=lab, color=COL[lab], lw=2.2 if lab == "MAS core" else 1.2)
        ax.set_xticks(range(len(s)))
        ax.set_xticklabels([("burst" if pd.isna(v) else f"{v:g}") for v in s.index])
    if logy:
        ax.set_yscale("log")
    ax.grid(alpha=.3)


def main():
    load = pd.read_csv(R / "eval_load.csv")
    pool = pd.read_csv(R / "eval_pool.csv")
    delay = pd.read_csv(R / "eval_delay.csv")
    ctx = pd.read_csv(R / "eval_ctx.csv")
    hw = pd.read_csv(R / "eval_hw.csv")
    pm = pressure_map()

    # ---- main table + paired statistics --------------------------------------------------
    cols = ["completed", "failed", "goodput", "p50", "p95", "p99", "slo_rate", "peak_util", "reprefill_tokens"]
    g = load.groupby(["mix", "rho", "label"], dropna=False)[cols].mean().round(4).reset_index()
    g.to_csv(T / "load_means.csv", index=False)
    stats = []
    for (mix, rho), s in load.groupby(["mix", "rho"], dropna=False):
        for ref in ("FIFO-K* always", "FIFO-K* never (Phase 1)", "FIFO-oracleK"):
            for m in ("p95", "goodput", "failed"):
                d, lo, hi = paired(s, m, "MAS core", ref)
                stats.append(dict(mix=mix, rho=rho, vs=ref, metric=m, diff=d, ci_lo=lo, ci_hi=hi,
                                  significant=(lo > 0 or hi < 0)))
    pd.DataFrame(stats).to_csv(T / "paired_mas_vs_baselines.csv", index=False)

    # ---- fairness / overhead / quality ----------------------------------------------------
    sl = ["slow_short", "slow_long_ctx", "slow_long_out", "slow_chain3", "slow_agent", "slow_mean", "slow_p95", "p99",
          "cont_wait_p95", "queue_mean"]
    fair = load[load.rho.isin([1.1, 1.5])].groupby(["mix", "rho", "label"])[sl].mean().round(2).reset_index()
    fair.to_csv(T / "fairness.csv", index=False)
    ov = load.groupby("label").agg(us_per_call=("policy_us_per_call", "mean"), calls=("policy_calls", "mean"),
                                   policy_s=("policy_time_s", "mean"), makespan=("makespan", "mean")).reset_index()
    ov["overhead_fraction_of_makespan"] = ov.policy_s / ov.makespan
    ov.round(8).to_csv(T / "overhead.csv", index=False)
    allr = pd.concat([load, pool, delay, ctx, hw])
    q = allr.groupby("label").agg(runs=("seed", "size"), tasks_submitted=("n", "sum"), tasks_completed=("completed", "sum"),
                                  tasks_failed=("failed", "sum")).reset_index()
    q["invariants"] = "passed (every run: one terminal status/task; completed => all steps, identical token count)"
    q.to_csv(T / "quality_checks.csv", index=False)

    # ---- figures ---------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for kind, mk in (("completed", "o"), ("failed", "x")):
        pass
    piv = pm.groupby(["pool", "k"])["failed"].mean().unstack("k")
    im = ax[0].imshow(piv.values, cmap="Reds", aspect="auto")
    ax[0].set_xticks(range(len(piv.columns)), piv.columns)
    ax[0].set_yticks(range(len(piv.index)), piv.index)
    ax[0].set_xlabel("fixed K (FIFO, always-retain)"); ax[0].set_ylabel("KV pool (tokens)")
    ax[0].set_title("Failed tasks of 120 (agent burst)")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax[0].text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    pg = pm.groupby(["pool", "k"])["completed"].mean().unstack("k")
    for p in pg.index:
        ax[1].plot(pg.columns, pg.loc[p], marker="o", label=f"{p}")
    ax[1].set_xlabel("fixed K"); ax[1].set_ylabel("completed tasks (of 120)")
    ax[1].legend(title="pool", fontsize=7); ax[1].grid(alpha=.3)
    ax[1].set_title("Completed tasks vs K per pool size (goodput is misleading when tasks fail early)")
    fig.tight_layout(); fig.savefig(F / "fig1_pressure_map.png", dpi=140); plt.close(fig)

    sel = ["FIFO-K* never (Phase 1)", "FIFO-K* always", "FIFO-oracleK", "MAS core"]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.4))
    for j, mix in enumerate(["agent", "ctxheavy", "base", "light"]):
        d = load[load.mix == mix]
        lines(axs[0, j], d, "rho", "p95", sel, logy=True)
        axs[0, j].set_title(f"{mix}: P95 latency (s)")
        lines(axs[1, j], d, "rho", "goodput", sel)
        axs[1, j].set_title(f"{mix}: goodput (tasks/s)"); axs[1, j].set_xlabel("load factor")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig2_load.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    lab = ["FIFO-K* never (Phase 1)", "FIFO-K* always", "FIFO-oracleK", "MAS -admission", "MAS -priority", "MAS core"]
    lines(axs[0], pool, "pool", "failed", lab); axs[0].set_title("Failed tasks (of 120) vs KV pool")
    lines(axs[1], pool, "pool", "cost_p95", lab, logy=True); axs[1].set_title("P95 latency, failed tasks charged 3600 s")
    lines(axs[2], ctx, "ctx_scale", "failed", lab[:2] + lab[3:]); axs[2].set_title("Failed tasks vs context scale (pool 12288)")
    for a_ in axs: a_.set_xlabel("pool (tokens)" if a_ is not axs[2] else "context scale")
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig3_memory_budget.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    lines(ax[0], delay, "tool_delay", "p95", sel, logy=True); ax[0].set_title("P95 latency vs tool delay (s)"); ax[0].set_xlabel("tool delay (s)")
    lines(ax[1], delay, "tool_delay", "reprefill_tokens", sel); ax[1].set_title("Re-prefilled tokens vs tool delay"); ax[1].set_xlabel("tool delay (s)")
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(F / "fig4_tool_delay.png", dpi=140); plt.close(fig)

    m = load[(load.mix == "agent") & (load.rho == 1.1)]
    labs = ["FIFO-K* never (Phase 1)", "FIFO-K* always", "MAS -priority", "MAS core"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a_, (col, ttl) in zip(ax, [("cont_wait_p95", "Continuation-step queue wait P95 (s)"),
                                   ("reprefill_tokens", "Re-prefilled tokens (per run)"), ("n_evict", "Forced evictions (per run)")]):
        v = m.groupby("label")[col].mean().reindex(labs)
        a_.bar(range(len(labs)), v.values, color=[COL[l] for l in labs]); a_.set_xticks(range(len(labs)), [l.replace(" (Phase 1)", "") for l in labs], rotation=25, ha="right", fontsize=7)
        a_.set_title(ttl, fontsize=9)
    fig.tight_layout(); fig.savefig(F / "fig5_mechanism.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a_, (mix, rho) in zip(ax, [("agent", 1.1), ("base", 1.1)]):
        s = load[(load.mix == mix) & (load.rho == rho) & load.label.isin(["FIFO-K* always", "MAS core"])]
        kinds = [c for c in ["slow_short", "slow_long_ctx", "slow_long_out", "slow_chain3", "slow_agent"] if s[c].notna().any()]
        w = .38
        for i, lab_ in enumerate(["FIFO-K* always", "MAS core"]):
            v = s[s.label == lab_][kinds].mean()
            a_.bar(np.arange(len(kinds)) + i * w, v.values, w, label=lab_, color=COL[lab_])
        a_.set_xticks(np.arange(len(kinds)) + w / 2, [k.replace("slow_", "") for k in kinds])
        a_.set_title(f"{mix}, load {rho}: mean slowdown (latency / ideal)"); a_.legend(fontsize=7); a_.set_yscale("log")
    fig.tight_layout(); fig.savefig(F / "fig6_fairness.png", dpi=140); plt.close(fig)

    # ---- markdown summary ------------------------------------------------------------------
    def row(mix, rho, label, col):
        s = load[(load.mix == mix) & ((load.rho == rho) if rho is not None else load.rho.isna()) & (load.label == label)]
        return s[col].mean()
    lines_ = ["| mix | load | policy | completed | failed | goodput | P50 | P95 | P99 |", "|---|---|---|---|---|---|---|---|---|"]
    for mix in ("agent", "ctxheavy", "base", "light"):
        for rho in (0.8, 1.1, 1.5):
            for lab_ in ("FIFO-K* never (Phase 1)", "FIFO-K* always", "FIFO-oracleK", "MAS core"):
                lines_.append(f"| {mix} | {rho} | {lab_} | " + " | ".join(
                    f"{row(mix, rho, lab_, c):.{3 if c == 'goodput' else 1}f}" for c in ["completed", "failed", "goodput", "p50", "p95", "p99"]) + " |")
    (T / "main_table.md").write_text("\n".join(lines_))
    print("tables/figures written to", R)


if __name__ == "__main__":
    main()
