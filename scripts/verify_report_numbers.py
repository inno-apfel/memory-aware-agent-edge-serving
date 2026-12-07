"""Recompute every headline number of docs/phase2-real-report.md from RAW data and compare.

Reads only raw run outputs (summary.json, tasks.jsonl, run_spec.json, dev_select.json, pressure*.csv,
hw_fit.json) and the simulation CSVs - never the derived tables - so it is an independent check of both
the tables and the report text.

    python scripts/verify_report_numbers.py            # from the repo root
    python scripts/verify_report_numbers.py --root results/p2-real --sim results/phase2

Exit code 0 = every claim reproduced within tolerance, 1 = at least one FAIL. If you change a number in the
report, change the EXPECTED value here in the same commit (the report and this file must agree).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = []


def check(name, got, expected, tol):
    ok = abs(got - expected) <= tol
    RESULTS.append((ok, name, got, expected, tol))


def geo(a, b):
    r = (a / b).replace([np.inf, -np.inf], np.nan).dropna()
    r = r[r > 0]
    return float(np.exp(np.log(r).mean())), len(r), int((r < 1).sum())


def load_eval(root):
    rows, trows = [], []
    for d in sorted(glob.glob(f"{root}/eval/*")):
        s = json.load(open(f"{d}/summary.json"))
        sp = json.load(open(f"{d}/run_spec.json"))
        rows.append(dict(name=sp["name"], delay=sp["delay"], rep=sp["rep"], p50=s["p50_s"], p95=s["p95_s"],
                         drain=s["drain_s"], cont=s["cont_wait_p95_s"], failed=s["failed"],
                         vfail=s["statuses"].get("validation_failed", 0), reprefill=s["reprefill_tokens"],
                         evictions=s["evictions"], pool=sp["pool"], rss=(s["peak_rss_bytes"] or 0) / 2**20,
                         us=s["policy_us_per_call"]))
        for line in open(f"{d}/tasks.jsonl"):
            t = json.loads(line)
            trows.append(dict(name=sp["name"], delay=sp["delay"], rep=sp["rep"], task_id=t["task_id"],
                              task_type=t["task_type"], status=t["status"], latency=t.get("latency_s")))
    return pd.DataFrame(rows), pd.DataFrame(trows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/p2-real")
    ap.add_argument("--sim", default="results/phase2")
    ap.add_argument("--loads", default="results/p2-real-loads")
    ap.add_argument("--mix", default="results/p2-real-mix")
    ap.add_argument("--logs", default="results")
    a = ap.parse_args()
    R, S, L, G, M = Path(a.root), Path(a.sim), Path(a.loads), Path(a.logs), Path(a.mix)

    # ---------------- 4.3 evaluation ----------------
    df, t = load_eval(R)
    check("eval: number of runs", len(df), 36, 0)
    check("eval: validation_failed total", df.vfail.sum(), 0, 0)
    check("eval: failed tasks total", df.failed.sum(), 4, 0)
    bad = df[df.failed > 0]
    check("eval: failures all from p1-fifo-never delay=10 rep=1 (1 run)", int(len(bad) == 1 and bad.iloc[0]["name"] == "p1-fifo-never"
                                                                           and bad.iloc[0]["delay"] == 10 and bad.iloc[0]["rep"] == 1), 1, 0)
    check("eval: evictions in always/MAS runs", df[df.name != "p1-fifo-never"].evictions.sum(), 0, 0)
    check("eval: mean policy overhead us/call", df.us.mean(), 13.7, 0.3)
    mean = t[t.status == "completed"].groupby(["name", "delay", "rep"]).latency.mean().rename("mean_lat").reset_index()
    d = df.merge(mean, on=["name", "delay", "rep"]).set_index(["name", "delay", "rep"])

    def ratio(a_, b_, m):
        A = d.xs(a_, level="name")[m]
        B = d.xs(b_, level="name")[m]
        return geo(A, B)

    for (a_, b_, m, exp, tol, label) in [
        ("p1-fifo-never", "fifo-always", "mean_lat", 2.59, .02, "never/always mean latency"),
        ("p1-fifo-never", "fifo-always", "p50", 2.39, .02, "never/always median latency"),
        ("p1-fifo-never", "fifo-always", "p95", 2.67, .02, "never/always max latency"),
        ("p1-fifo-never", "fifo-always", "drain", 1.46, .02, "never/always makespan"),
        ("mas-core", "fifo-always", "mean_lat", .92, .01, "mas-core/always mean latency"),
        ("mas-core", "fifo-always", "p50", 1.04, .01, "mas-core/always median latency"),
        ("mas-core", "fifo-always", "p95", .92, .01, "mas-core/always max latency"),
        ("mas-core", "fifo-always", "drain", .96, .01, "mas-core/always makespan"),
        ("mas-core", "fifo-always", "cont", .015, .002, "mas-core/always continuation wait P95"),
        ("mas-noprio", "fifo-always", "cont", .018, .003, "mas-noprio/always continuation wait P95"),
        ("mas-core", "mas-noprio", "p95", .96, .01, "mas-core/noprio max latency"),
        ("mas-core", "mas-noprio", "cont", .80, .02, "mas-core/noprio continuation wait P95"),
    ]:
        g, n, wins = ratio(a_, b_, m)
        check(f"4.3 {label}", g, exp, tol)
        check(f"4.3 {label}: pairs", n, 9, 0)
    check("4.3 never/always wins (never faster in 0/9 mean latency)", ratio("p1-fifo-never", "fifo-always", "mean_lat")[2], 0, 0)
    check("4.3 mas-core/always cont wait wins 9/9", ratio("mas-core", "fifo-always", "cont")[2], 9, 0)
    check("4.3 mas-core/always mean latency wins 4/9", ratio("mas-core", "fifo-always", "mean_lat")[2], 4, 0)
    pr = (d.xs("mas-core", level="name").p95 / d.xs("fifo-always", level="name").p95).unstack("rep")
    for delay, exp in ((0.1, [.59, .84, 1.06]), (2.0, [.86, .75, 1.04]), (10.0, [1.10, 1.03, 1.21])):
        for rep in range(3):
            check(f"4.3 max-latency ratio delay={delay} rep={rep}", float(pr.loc[delay, rep]), exp[rep], .01)
    nv = df[(df.name == "p1-fifo-never") & (df.delay == .1)].reprefill.mean()
    check("4.3 never re-prefill tokens at delay 0.1 (mean)", nv, 28832, 1)
    check("4.3 always re-prefill tokens (all runs)", df[df.name == "fifo-always"].reprefill.sum(), 0, 0)

    # ---------------- 4.4 fairness ----------------
    ok = t[t.status == "completed"].pivot_table(index=["delay", "rep", "task_id", "task_type"], columns="name", values="latency").dropna()
    ok["r"] = ok["mas-core"] / ok["fifo-always"]
    for tt, (n, gm, slower, worst) in {"short": (33, .57, .39, 2.82), "agent": (41, .92, .51, 2.19),
                                       "three_step": (24, .90, .50, 1.85), "long_ctx": (6, 1.00, .67, 1.93)}.items():
        g = ok[ok.index.get_level_values("task_type") == tt].r
        check(f"4.4 fairness {tt}: n", len(g), n, 0)
        check(f"4.4 fairness {tt}: geomean ratio", float(np.exp(np.log(g).mean())), gm, .01)
        check(f"4.4 fairness {tt}: share slower", float((g > 1).mean()), slower, .01)
        check(f"4.4 fairness {tt}: worst ratio", float(g.max()), worst, .01)
    check("4.4 fairness ALL: n", len(ok), 104, 0)
    check("4.4 fairness ALL: geomean", float(np.exp(np.log(ok.r).mean())), .79, .01)
    check("4.4 fairness ALL: share slower", float((ok.r > 1).mean()), .48, .01)
    sh = t[(t.status == "completed") & (t.task_type == "short")].groupby("name").latency.mean()
    check("4.4 short mean latency fifo-always", sh["fifo-always"], 34.2, .1)
    check("4.4 short mean latency mas-core", sh["mas-core"], 25.6, .1)
    check("4.4 short mean latency mas-noprio", sh["mas-noprio"], 36.9, .1)

    # ---------------- 4.4 memory ----------------
    p = pd.read_csv(R / "pressure.csv")
    rss = p.groupby("pool").peak_rss_bytes.mean() / 2**20
    for pool, exp in ((3072, 3414), (4096, 3452), (6144, 3525), (12288, 3710)):
        check(f"4.4 RSS MiB pool {pool}", float(rss[pool]), exp, 1)
    slope = (rss[12288] - rss[3072]) / (12288 - 3072) * 1024
    check("4.4 KV KiB/token measured", float(slope), 32.9, .1)
    check("4.4 RSS increase 3072->12288 (MiB)", float(rss[12288] - rss[3072]), 296, 1)

    # ---------------- 4.1 capacity / pressure ----------------
    check("4.1 capacity tasks/s", json.load(open(R / "capacity.json"))["capacity_tasks_per_s"], .01372, .00001)
    comp = p.pivot(index="pool", columns="k", values="completed")
    expected = {3072: (8, 5, 3), 4096: (8, 6, 3), 6144: (12, 8, 5), 12288: (12, 12, 12)}
    for pool, vals in expected.items():
        for k, v in zip((2, 4, 8), vals):
            check(f"4.1 pressure completed pool={pool} K={k}", int(comp.loc[pool, k]), v, 0)

    # ---------------- 4.2 dev selection ----------------
    sel = json.load(open(R / "dev_select.json"))
    check("4.2 dev k_always", sel["k_always"], 2, 0)
    check("4.2 dev k_never", sel["k_never"], 4, 0)
    check("4.2 dev mas_kmax", sel["mas_kmax"], 6, 0)

    # ---------------- 4.5 pressure-mas ----------------
    pm = pd.read_csv(R / "pressure_mas.csv")
    pm["tps"] = pm.completed / pm.drain_s
    exp_c = {(4096, "fifo8"): (4, 4), (4096, "mas8-noadm"): (3, 4), (4096, "mas8"): (12, 12),
             (6144, "fifo8"): (5, 12), (6144, "mas8-noadm"): (4, 12), (6144, "mas8"): (12, 12)}
    for (pool, name), (c1, c2) in exp_c.items():
        g = pm[(pm.pool == pool) & (pm.name == name)].sort_values("seed")
        check(f"4.5 completed {pool} {name} seed1", int(g.iloc[0].completed), c1, 0)
        check(f"4.5 completed {pool} {name} seed2", int(g.iloc[1].completed), c2, 0)
    for (pool, name), (mk, tps) in {(4096, "fifo8"): (352, .0113), (4096, "mas8"): (1056, .0114), (4096, "mas8-noadm"): (392, .0089),
                                    (6144, "fifo8"): (516, .0165), (6144, "mas8"): (773, .0155), (6144, "mas8-noadm"): (507, .0158)}.items():
        g = pm[(pm.pool == pool) & (pm.name == name)]
        check(f"4.5 makespan mean {pool} {name}", float(g.drain_s.mean()), mk, 1)
        check(f"4.5 pooled tasks/s {pool} {name}", float(g.completed.sum() / g.drain_s.sum()), tps, .0002)
    for (pool, seed), exp in {(4096, 1): .80, (4096, 2): 1.45, (6144, 1): 1.28, (6144, 2): .85}.items():
        g = pm[(pm.pool == pool) & (pm.seed == seed)].set_index("name").tps
        check(f"4.5 per-seed throughput ratio mas8/fifo8 pool={pool} seed={seed}", float(g["mas8"] / g["fifo8"]), exp, .01)
    check("4.5 seed-2 pool 6144: all three policies 12/12", int((pm[(pm.pool == 6144) & (pm.seed == 2)].completed == 12).all()), 1, 0)

    # ---------------- 3. calibration ----------------
    fit = json.load(open(S / "hw_fit.json"))
    check("3 decode_r2", fit["decode_r2"], .750, .001)
    check("3 prefill_tps", fit["prefill_tps"], 19.55, .05)
    check("3 t0", fit["t0"], .302, .001)
    check("3 t1", fit["t1"], .177, .001)

    # ---------------- simulation headline claims ----------------
    ld = pd.read_csv(S / "eval_load.csv")
    ld = ld[ld.rho.notna()]
    for rho, lab, exp in ((1.1, "FIFO-K* never (Phase 1)", 1329), (1.1, "FIFO-K* always", 309), (1.1, "MAS core", 194),
                          (1.5, "FIFO-K* always", 876), (1.5, "MAS core", 307)):
        v = ld[(ld.mix == "agent") & (ld.rho == rho) & (ld.label == lab)].p95.mean()
        check(f"sim agent rho={rho} P95 {lab}", float(v), exp, 2)
    tot = pd.concat([pd.read_csv(S / f"eval_{n}.csv") for n in ("load", "delay", "pool", "ctx", "hw")])
    fails = tot.groupby("label").failed.sum()
    for lab, exp in (("MAS core", 0), ("FIFO-K* always", 259), ("FIFO-K* never (Phase 1)", 498), ("MAS -admission", 439)):
        check(f"sim total failed tasks: {lab}", int(fails[lab]), exp, 0)
    check("sim total tasks submitted per policy", int(tot[tot.label == "MAS core"].n.sum()), 50400, 0)


    # ---------------- 4.3 throughput / output-length table ----------------
    rowsq = []
    for dd in sorted(glob.glob(f"{R}/eval/*")):
        sp = json.load(open(f"{dd}/run_spec.json"))
        sm = json.load(open(f"{dd}/summary.json"))
        reqs = [json.loads(x) for x in open(f"{dd}/requests.jsonl")]
        toks = [q["usage"]["completion_tokens"] for q in reqs if q.get("status") == "ok"]
        rowsq.append(dict(name=sp["name"], completed=sm["completed"], failed=sm["failed"], drain=sm["drain_s"], nreq=len(reqs), toks=toks))
    tq = pd.DataFrame(rowsq)
    for nm, (cmp_, fl, dr, tps, nreq, tmean, tmin, tmax) in {
        "p1-fifo-never": (104, 4, 12483.2, .00833, 347, 12.93, 11, 16), "fifo-always": (108, 0, 8502.8, .01270, 351, 12.90, 11, 16),
        "mas-noprio": (108, 0, 8191.4, .01318, 351, 12.90, 11, 16), "mas-core": (108, 0, 8141.5, .01327, 351, 12.90, 11, 16)}.items():
        g = tq[tq.name == nm]
        allt = [x for t_ in g.toks for x in t_]
        check(f"4.3 table {nm}: completed", int(g.completed.sum()), cmp_, 0)
        check(f"4.3 table {nm}: failed", int(g.failed.sum()), fl, 0)
        check(f"4.3 table {nm}: total drain s", float(g.drain.sum()), dr, .1)
        check(f"4.3 table {nm}: completed tasks/s", float(g.completed.sum() / g.drain.sum()), tps, .00001)
        check(f"4.3 table {nm}: total requests", int(g.nreq.sum()), nreq, 0)
        check(f"4.3 table {nm}: mean completion tokens", float(np.mean(allt)), tmean, .01)
        check(f"4.3 table {nm}: min/max completion tokens", float(min(allt) * 100 + max(allt)), tmin * 100 + tmax, 0)

    # ---------------- 4.3.1 second load level ----------------
    lrows, ltasks = [], []
    for dd in sorted(glob.glob(f"{L}/eval/*")):
        sm = json.load(open(f"{dd}/summary.json"))
        sp = json.load(open(f"{dd}/run_spec.json"))
        lrows.append(dict(name=sp["name"], rho=sp["rho"], rep=sp["rep"], p50=sm["p50_s"], p95=sm["p95_s"], drain=sm["drain_s"],
                          cont=sm["cont_wait_p95_s"], failed=sm["failed"], vfail=sm["statuses"].get("validation_failed", 0),
                          completed=sm["completed"], evict=sm["evictions"], seed=sp["seed"],
                          wl=__import__("hashlib").md5(open(f"{dd}/workload.jsonl", "rb").read()).hexdigest()))
        for line in open(f"{dd}/tasks.jsonl"):
            t_ = json.loads(line)
            ltasks.append(dict(name=sp["name"], rho=sp["rho"], rep=sp["rep"], status=t_["status"], lat=t_.get("latency_s")))
    ld_, lt_ = pd.DataFrame(lrows), pd.DataFrame(ltasks)
    check("4.3.1 runs", len(ld_), 24, 0)
    check("4.3.1 failed tasks", int(ld_.failed.sum()), 0, 0)
    check("4.3.1 validation_failed", int(ld_.vfail.sum()), 0, 0)
    check("4.3.1 every run completed 12/12", int((ld_.completed == 12).all()), 1, 0)
    check("4.3.1 evictions in non-never runs", int(ld_[ld_.name != "p1-fifo-never"].evict.sum()), 0, 0)
    check("4.3.1 distinct workloads per (rho, rep) == 1", int(ld_.groupby(["rho", "rep"]).wl.nunique().max()), 1, 0)
    mainseed = {sp_["rep"]: sp_["seed"] for sp_ in (json.load(open(f"{dd}/run_spec.json")) for dd in glob.glob(f"{R}/eval/*"))}
    check("4.3.1 seeds per repeat identical to main eval", int(all(r.seed == mainseed[r.rep] for r in ld_.itertuples())), 1, 0)
    check("4.3.1 capacity.json identical to main", abs(json.load(open(L / "capacity.json"))["capacity_tasks_per_s"]
                                                     - json.load(open(R / "capacity.json"))["capacity_tasks_per_s"]), 0, 1e-12)
    check("4.3.1 dev_select identical to main (k_always,k_never,mas_kmax)",
          int(all(json.load(open(L / "dev_select.json"))[k] == json.load(open(R / "dev_select.json"))[k] for k in ("k_always", "k_never", "mas_kmax"))), 1, 0)
    lm = lt_[lt_.status == "completed"].groupby(["name", "rho", "rep"]).lat.mean().rename("mean").reset_index()
    ld_ = ld_.merge(lm, on=["name", "rho", "rep"])

    def lg(a_, b_, rho, m):
        A = ld_[(ld_.name == a_) & (ld_.rho == rho)].sort_values("rep")[m].to_numpy()
        B = ld_[(ld_.name == b_) & (ld_.rho == rho)].sort_values("rep")[m].to_numpy()
        r_ = A / B
        return float(np.exp(np.log(r_).mean())), int((r_ < 1).sum())
    for rho, rows_ in {0.6: [("p1-fifo-never", "fifo-always", "mean", 4.21, .01, 0), ("p1-fifo-never", "fifo-always", "p95", 4.32, .01, 0),
                             ("mas-core", "fifo-always", "mean", .99, .006, 1), ("mas-core", "fifo-always", "p50", 1.12, .006, 0),
                             ("mas-core", "fifo-always", "p95", .98, .006, 2), ("mas-core", "fifo-always", "cont", .037, .001, 3),
                             ("mas-noprio", "fifo-always", "cont", .032, .001, 3), ("mas-core", "mas-noprio", "p95", 1.02, .006, 1)],
                       1.6: [("p1-fifo-never", "fifo-always", "mean", 3.44, .01, 0), ("p1-fifo-never", "fifo-always", "p95", 3.58, .01, 0),
                             ("mas-core", "fifo-always", "mean", 1.00, .006, 1), ("mas-core", "fifo-always", "p50", 1.07, .006, 1),
                             ("mas-core", "fifo-always", "p95", 1.06, .006, 1), ("mas-core", "fifo-always", "cont", .015, .001, 3),
                             ("mas-noprio", "fifo-always", "cont", .055, .001, 3), ("mas-core", "mas-noprio", "p95", 1.03, .006, 1)]}.items():
        for a_, b_, m, exp, tol, wins in rows_:
            g_, w_ = lg(a_, b_, rho, m)
            check(f"4.3.1 rho={rho} {a_}/{b_} {m}", g_, exp, tol)
            check(f"4.3.1 rho={rho} {a_}/{b_} {m}: wins", w_, wins, 0)

    # ---------------- probe / calibration raw logs ----------------
    pl = [json.loads(x) for x in open(G / "p2-real-prefix-reuse-clean.txt", encoding="utf-8") if x.startswith('{"tag"')]
    pb = {x["tag"]: x for x in pl}
    check("2 probe: fresh slot prompt_ms", pb["step1 slot2 fresh"]["prompt_ms"], 8631.811, .01)
    check("2 probe: same-slot second step prompt_ms", pb["step2 slot2 same prefix"]["prompt_ms"], 306.933, .01)
    check("2 probe: same-slot cached_tokens", pb["step2 slot2 same prefix"]["cached_tokens"], 1106, 0)
    check("2 probe: same-slot prompt_tokens", pb["step2 slot2 same prefix"]["prompt_tokens"], 1113, 0)
    check("2 probe: control (new slot) cached_tokens", pb["control slot9 same text no prefix"]["cached_tokens"], 0, 0)
    check("2 probe: control prompt_ms", pb["control slot9 same text no prefix"]["prompt_ms"], 9622.24, .01)
    hwc = open(G / "p2-real-hw-check.txt", encoding="utf-8").read()
    for pat in ("-88.7%", "-85.7%", "-85.0%", "-11.3%", "+22.9%", "+31.7%"):
        check(f"3 hw-check log contains deviation {pat}", int(pat in hwc), 1, 0)
    # The unexplained discrepancy that the report discloses (limitation 13): idle probe vs workload prefill rate.
    idle = pb["step1 slot2 fresh"]["prompt_tokens"] / (pb["step1 slot2 fresh"]["prompt_ms"] / 1000)
    rq1 = [json.loads(x) for x in open(R / "hw-recal-20261130" / "k1" / "requests.jsonl")]
    work = [q["usage"]["prompt_tokens"] / q["ttft"] for q in rq1 if q.get("status") == "ok" and q.get("ttft") and q["usage"]["prompt_tokens"] >= 900]
    check("13 idle-probe prefill tok/s", idle, 128.8, .2)
    check("13 workload (hw-recal K=1) prefill tok/s median", float(np.median(work)), 19.5, .1)
    check("13 ratio idle/workload", idle / float(np.median(work)), 6.6, .1)
    # probe_prefill_conditions.py (真机复核): no request condition reproduces the 129 tok/s idle probe.
    pc_lines = [x for x in open(G / "p2-real-prefill-conditions.txt", encoding="utf-8") if x.strip().startswith("[")]
    pc = json.loads(pc_lines[-1])
    pcm = {r["condition"]: r["median_tok_per_s"] for r in pc}
    for cond, exp in {"plain": 26.7, "json_schema": 29.4, "thinking_kwargs": 27.7,
                      "workload_body": 27.0, "streaming": 28.9, "decode_running": 30.2}.items():
        check(f"13 prefill-conditions {cond} median tok/s", pcm[cond], exp, .15)
    check("13 all six conditions in 24-32 tok/s", int(all(24 <= v <= 32 for v in pcm.values())), 1, 0)
    check("13 plain < 35 (129 tok/s NOT reproduced)", int(pcm["plain"] < 35), 1, 0)

    # ---------------- 4.3.2 second workload mix (light) ----------------
    mrows = []
    for dd in sorted(glob.glob(f"{M}/eval/*")):
        sm = json.load(open(f"{dd}/summary.json"))
        sp = json.load(open(f"{dd}/run_spec.json"))
        mrows.append(dict(name=sp["name"], rep=sp["rep"], seed=sp["seed"], completed=sm["completed"], failed=sm["failed"],
                          vfail=sm["statuses"].get("validation_failed", 0), drain=sm["drain_s"], reprefill=sm["reprefill_tokens"],
                          evict=sm["evictions"], wl=__import__("hashlib").md5(open(f"{dd}/workload.jsonl", "rb").read()).hexdigest()))
    mdf = pd.DataFrame(mrows)
    check("4.3.2 light-mix runs", len(mdf), 12, 0)
    check("4.3.2 light-mix failed tasks", int(mdf.failed.sum()), 0, 0)
    check("4.3.2 light-mix validation_failed", int(mdf.vfail.sum()), 0, 0)
    check("4.3.2 light-mix every run 12/12", int((mdf.completed == 12).all()), 1, 0)
    check("4.3.2 light-mix distinct workloads per rep == 1", int(mdf.groupby("rep").wl.nunique().max()), 1, 0)
    check("4.3.2 light-mix seeds identical to main", int(all(r.seed == mainseed[r.rep] for r in mdf.itertuples())), 1, 0)
    check("4.3.2 light-mix capacity identical to main", abs(json.load(open(M / "capacity.json"))["capacity_tasks_per_s"]
                                                            - json.load(open(R / "capacity.json"))["capacity_tasks_per_s"]), 0, 1e-12)
    check("4.3.2 light-mix dev_select identical to main", int(all(json.load(open(M / "dev_select.json"))[k] == json.load(open(R / "dev_select.json"))[k]
                                                                 for k in ("k_always", "k_never", "mas_kmax"))), 1, 0)
    check("4.3.2 light-mix total drain s", float(mdf.drain.sum()), 8978.0, 1.0)
    check("4.3.2 light-mix pooled tasks/s", 144 / float(mdf.drain.sum()), 0.01604, .00001)
    check("4.3.2 light-mix never re-prefill tokens (small, 3 runs)", int(mdf[mdf.name == "p1-fifo-never"].reprefill.sum()), 1714, 1)
    check("4.3.2 light-mix evictions non-never", int(mdf[mdf.name != "p1-fifo-never"].evict.sum()), 0, 0)
    # key ratios from the analyzer's paired_stats.csv (n=3; range is min-max, not inferential CI)
    ps = pd.read_csv(M / "tables" / "paired_stats.csv")
    for a_, b_, m, exp in [("p1-fifo-never", "fifo-always", "mean_lat", 1.091), ("p1-fifo-never", "fifo-always", "p95_s", 0.930),
                           ("mas-core", "fifo-always", "mean_lat", 1.144), ("mas-core", "fifo-always", "p95_s", 1.003),
                           ("mas-core", "fifo-always", "cont_wait_p95_s", 0.789),
                           ("mas-noprio", "fifo-always", "mean_lat", 0.931), ("mas-noprio", "fifo-always", "p95_s", 0.894),
                           ("mas-noprio", "fifo-always", "cont_wait_p95_s", 1.046),
                           ("mas-core", "mas-noprio", "mean_lat", 1.229), ("mas-core", "mas-noprio", "p95_s", 1.122)]:
        v = float(ps[(ps.a == a_) & (ps.b == b_) & (ps.metric == m)].geomean_ratio.iloc[0])
        check(f"4.3.2 {a_}/{b_} {m} geomean", v, exp, .002)
    check("4.3.2 light-mix policy pairs == 3", int(ps[ps.a == "mas-core"].pairs.max()), 3, 0)
    # report table min-max ranges (recomputed from raw per-rep ratios, not bootstrap CI)
    lrows, ltasks = [], []
    for dd in sorted(glob.glob(f"{M}/eval/*")):
        sm = json.load(open(f"{dd}/summary.json"))
        sp = json.load(open(f"{dd}/run_spec.json"))
        lm = float(np.mean([json.loads(x)["latency_s"] for x in open(f"{dd}/tasks.jsonl")
                            if json.loads(x)["status"] == "completed"]))
        lrows.append(dict(name=sp["name"], rep=sp["rep"], mean=lm, p95=sm["p95_s"], cont=sm["cont_wait_p95_s"]))
    mdf2 = pd.DataFrame(lrows)
    for a_, b_, m, lo, hi in [("p1-fifo-never", "fifo-always", "mean", .87, 1.30),
                              ("p1-fifo-never", "fifo-always", "p95", .83, 1.14),
                              ("mas-core", "fifo-always", "mean", .99, 1.38),
                              ("mas-core", "fifo-always", "p95", .83, 1.19),
                              ("mas-core", "fifo-always", "cont", .57, .94),
                              ("mas-noprio", "fifo-always", "mean", .79, 1.15),
                              ("mas-noprio", "fifo-always", "cont", .61, 1.63),
                              ("mas-core", "mas-noprio", "mean", .95, 1.74)]:
        A = mdf2[mdf2.name == a_].sort_values("rep")[m].to_numpy()
        B = mdf2[mdf2.name == b_].sort_values("rep")[m].to_numpy()
        rr = A / B
        check(f"4.3.2 range {a_}/{b_} {m} min", float(rr.min()), lo, .006)
        check(f"4.3.2 range {a_}/{b_} {m} max", float(rr.max()), hi, .006)


    # ---------------- 4.3.2 / 13: findings added by the second strict audit ----------------
    sat = []
    for dd in sorted(glob.glob(f"{M}/eval/*")):
        sm = json.load(open(f"{dd}/summary.json"))
        sp = json.load(open(f"{dd}/run_spec.json"))
        last = max(json.loads(x)["arrival_offset_s"] for x in open(f"{dd}/workload.jsonl"))
        sat.append(dict(name=sp["name"], rep=sp["rep"], p50=sm["p50_s"], after_last=sm["drain_s"] - last))
    sat = pd.DataFrame(sat)
    check("4.3.2 light: drain - last arrival, min (s)", float(sat.after_last.min()), 1.8, .1)
    check("4.3.2 light: drain - last arrival, max (s)", float(sat.after_last.max()), 24.4, .1)
    check("4.3.2 light: drain - last arrival, mean (s)", float(sat.after_last.mean()), 7.9, .1)
    mainsat = []
    for dd in sorted(glob.glob(f"{R}/eval/*d2__rho1.1*")):
        sp = json.load(open(f"{dd}/run_spec.json"))
        sm = json.load(open(f"{dd}/summary.json"))
        mainsat.append((sp["name"], sm["drain_s"] - max(json.loads(x)["arrival_offset_s"] for x in open(f"{dd}/workload.jsonl"))))
    ms_ = pd.DataFrame(mainsat, columns=["name", "after_last"]).groupby("name").after_last.mean()
    check("4.3.2 main agent: drain - last arrival, fifo-always mean (s)", float(ms_["fifo-always"]), 227, 1.0)
    check("4.3.2 main agent: drain - last arrival, mas-core mean (s)", float(ms_["mas-core"]), 150, 1.0)
    check("4.3.2 main agent: drain - last arrival, never mean (s)", float(ms_["p1-fifo-never"]), 642, 1.0)
    for a_, exp, lo, hi, wins in (("mas-core", 2.02, .96, 4.01, 1), ("mas-noprio", 1.63, 1.03, 2.44, 0), ("p1-fifo-never", 1.92, .74, 4.69, 1)):
        A = sat[sat.name == a_].sort_values("rep").p50.to_numpy()
        B = sat[sat.name == "fifo-always"].sort_values("rep").p50.to_numpy()
        r_ = A / B
        check(f"4.3.2 light median ratio {a_}/always geomean", float(np.exp(np.log(r_).mean())), exp, .01)
        check(f"4.3.2 light median ratio {a_}/always min", float(r_.min()), lo, .01)
        check(f"4.3.2 light median ratio {a_}/always max", float(r_.max()), hi, .01)
        check(f"4.3.2 light median ratio {a_}/always wins", int((r_ < 1).sum()), wins, 0)
    for nm, exp in (("fifo-always", 5.9), ("mas-noprio", 8.3), ("mas-core", 10.4), ("p1-fifo-never", 10.4)):
        check(f"4.3.2 light mean of per-run medians {nm}", float(sat[sat.name == nm].p50.mean()), exp, .05)
    obs = []
    for fn in ("p2-real-prefix-reuse-clean.txt", "p2-real-prefix-reuse.txt"):
        for line in open(G / fn, encoding="utf-8", errors="ignore"):
            if line.startswith('{"tag"'):
                d_ = json.loads(line)
                if d_.get("cached_tokens") == 0 and d_["prompt_tokens"] > 500:
                    obs.append(d_["prompt_tokens"] / (d_["prompt_ms"] / 1000))
    check("13 early cold-prefill observations (count)", len(obs), 3, 0)
    check("13 early cold-prefill observations: min tok/s", min(obs), 111.3, .2)
    check("13 early cold-prefill observations: max tok/s", max(obs), 128.8, .2)

    # ---------------- third strict audit additions ----------------
    # (a) summary.json p50_s is nearest-rank (6th smallest of 12), not the interpolated median.
    tm = (t[t.status == "completed"].groupby(["name", "delay", "rep"]).latency.median()
          .rename("tmed").reset_index().set_index(["name", "delay", "rep"]).tmed)
    gA, _, _ = geo(tm.xs("p1-fifo-never", level="name"), tm.xs("fifo-always", level="name"))
    gB, _, _ = geo(tm.xs("mas-core", level="name"), tm.xs("fifo-always", level="name"))
    check("audit3 interpolated-median never/always (report p50_s: 2.39)", gA, 2.43, .02)
    check("audit3 interpolated-median mas-core/always (report p50_s: 1.04)", gB, 1.00, .01)
    # (b) quality_pass in tasks.jsonl is just status == completed (not an independent quality check)
    mism = 0
    for fn in glob.glob(f"{R}/eval/*/tasks.jsonl"):
        for line in open(fn):
            x = json.loads(line)
            mism += int(x["quality_pass"] != (x["status"] == "completed"))
    check("audit3 quality_pass == (status == completed): mismatches", mism, 0, 0)
    # (c) realised task-type counts (nominal mixes are 50/20/20/10 and 0/70/20/10)
    def counts(pattern):
        c = {}
        for fn in glob.glob(pattern):
            for line in open(fn):
                k = json.loads(line)["task_type"]
                c[k] = c.get(k, 0) + 1
        return c
    cm = counts(f"{R}/eval/fifo-always__*/tasks.jsonl")
    for k, v in (("agent", 45), ("short", 33), ("three_step", 24), ("long_ctx", 6)):
        check(f"audit3 realised main mix count {k} (of 108)", cm.get(k, 0), v, 0)
    cl = counts(f"{M}/eval/fifo-always__*/tasks.jsonl")
    for k, v in (("short", 22), ("three_step", 5), ("long_ctx", 9), ("agent", 0)):
        check(f"audit3 realised light mix count {k} (of 36)", cl.get(k, 0), v, 0)
    # (d) drain - last arrival averaged over ALL tool delays (limit 5 quotes the delay=2.0 values separately)
    allsat = []
    for dd in sorted(glob.glob(f"{R}/eval/*")):
        sp = json.load(open(f"{dd}/run_spec.json"))
        sm = json.load(open(f"{dd}/summary.json"))
        allsat.append((sp["name"], sm["drain_s"] - max(json.loads(x)["arrival_offset_s"] for x in open(f"{dd}/workload.jsonl"))))
    asat = pd.DataFrame(allsat, columns=["name", "v"]).groupby("name").v.mean()
    for nm, exp in (("fifo-always", 205), ("mas-core", 164), ("mas-noprio", 170), ("p1-fifo-never", 647)):
        check(f"audit3 main agent: drain - last arrival, all delays mean {nm} (s)", float(asat[nm]), exp, 1.0)
    # (e) pressure-mas never ran the dev-selected fixed K=2; only fifo8 / mas8 / mas8-noadm exist
    pmn = set(pd.read_csv(R / "pressure_mas.csv").name)
    check("audit3 pressure-mas policies are exactly fifo8/mas8/mas8-noadm", int(pmn == {"fifo8", "mas8", "mas8-noadm"}), 1, 0)
    pk = pd.read_csv(R / "pressure.csv")
    check("audit3 pressure.csv K=2 pool 4096 completed (seed 1 only)", int(pk[(pk.pool == 4096) & (pk.k == 2)].completed.iloc[0]), 8, 0)
    check("audit3 pressure.csv K=2 pool 6144 completed (seed 1 only)", int(pk[(pk.pool == 6144) & (pk.k == 2)].completed.iloc[0]), 12, 0)

    # ---------------- report ----------------
    width = max(len(r[1]) for r in RESULTS)
    nfail = 0
    for ok_, name, got, exp, tol in RESULTS:
        nfail += not ok_
        print(f"{'PASS' if ok_ else 'FAIL'}  {name:<{width}}  got {got:>10.4f}  expected {exp:>10.4f}  (tol {tol})")
    print(f"\n{len(RESULTS) - nfail}/{len(RESULTS)} claims reproduced")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
