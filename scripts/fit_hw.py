"""Fit simulator constants (t0, t1, prefill_tps) from real llama-server request logs.

Input: one or more run directories containing ``requests.jsonl`` from runs at different concurrency
(Phase 1's ``k1/k2/k4/k8`` directories, or any ``results/p2-real/*/*`` run). Model:

    per-token decode time of a request = t0 + t1 * b       (b = mean number of requests decoding with it)
    prefill_tps = prompt_tokens / ttft                    (requests whose prefill ran alone)

Writes ``results/phase2/hw_fit.json``. Use it with ``P2_HW_JSON=results/phase2/hw_fit.json P2_OUT=results/phase2-fit
bash scripts/reproduce_phase2.sh`` to redo the simulation with real constants. Check the printed R^2 and
sample counts: a poor fit means the linear batch model does not describe your server.
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    rows = [json.loads(l) for l in (Path(d) / "requests.jsonl").read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        u = r.get("usage") or {}
        if r.get("status") == "ok" and r.get("ttft") is not None and u.get("completion_tokens"):
            out.append(dict(ds=r["dispatch"], first=r["dispatch"] + r["ttft"], end=r["end"],
                            prompt=u.get("prompt_tokens", 0), gen=u["completion_tokens"]))
    return out


def fit(dirs):
    xs, ys, tps = [], [], []
    for d in dirs:
        rq = load(d)
        for i, r in enumerate(rq):
            # decode: window after the first token
            n, span = r["gen"] - 1, r["end"] - r["first"]
            if n >= 20 and span > 0:
                b = 1.0
                for j, o in enumerate(rq):
                    if j != i:
                        b += max(0.0, min(r["end"], o["end"]) - max(r["first"], o["first"])) / span
                xs.append(b)
                ys.append(span / n)
            # prefill alone: nobody else overlaps [dispatch, first]
            if r["prompt"] >= 300 and r["first"] > r["ds"]:
                busy = any(o is not r and o["ds"] < r["first"] and o["end"] > r["ds"] for o in rq)
                if not busy:
                    tps.append(r["prompt"] / (r["first"] - r["ds"]))
    out = {}
    if len(xs) >= 10 and len(set(np.round(xs, 1))) > 1:
        slope, icpt = np.polyfit(xs, ys, 1)
        pred = icpt + slope * np.array(xs)
        r2 = 1 - np.sum((np.array(ys) - pred) ** 2) / max(1e-12, np.sum((np.array(ys) - np.mean(ys)) ** 2))
        out.update(t0=float(icpt), t1=float(slope), decode_r2=float(r2), decode_samples=len(xs))
    if tps:
        out.update(prefill_tps=float(np.median(tps)), prefill_samples=len(tps))
    return out


if __name__ == "__main__":
    res = fit(sys.argv[1:])
    Path("results/phase2").mkdir(parents=True, exist_ok=True)
    Path("results/phase2/hw_fit.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("(simulator defaults: t0=0.045 t1=0.018 prefill_tps=170)")
