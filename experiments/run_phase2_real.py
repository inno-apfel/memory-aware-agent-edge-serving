"""Run one scheduling policy against a REAL llama.cpp server (Phase 2).

    python -m experiments.run_phase2_real --policy mas:core@kmax=5@continuation_bonus_s=200 \
        --workload workloads/memory-budget-cpu-v1.jsonl --output results/p2-real/mas --config phase2-cpu.yml

Policy names are the same strings the simulator uses (see src/policies.make_policy),
so a simulated cell and a real run are directly comparable. Use ``--tool-delay`` and
``--arrival-rate`` to vary the two factors the simulation sweeps.
Everything here needs a llama-server binary and model; it is NOT exercised by the unit
tests (those use a mock sender).
"""
import argparse
import json
import random
import threading
from pathlib import Path

import requests

from experiments.run_experiment import SERVER_START_TIMEOUT_S, wait_for_server
from src.monitor import monitor_process
from src.policies import make_policy
from src.runner_p2 import http_slot_eraser, http_tokenizer, run_tasks_policy
from src.server import LlamaServer, load_launch_config
from src.utils import percentile, write_json


def load_tasks(path, tool_delay=None, arrival_rate=None, seed=0):
    tasks = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    if tool_delay is not None:
        for t in tasks:
            for s in t["steps"][:-1]:
                s["tool_delay_s"] = tool_delay
    if arrival_rate:
        rng, now = random.Random(seed), 0.0
        for t in tasks:
            now += rng.expovariate(arrival_rate)
            t["arrival_offset_s"] = now
    return tasks


def summarize_run(out, rows, wall, samples, policy):
    """Write summary.json from the run's own logs (tasks, requests, decisions)."""
    ok = [r for r in rows if r["status"] == "completed"]
    lat = [r["latency_s"] for r in ok]
    reqs = [json.loads(l) for l in (out / "requests.jsonl").read_text().splitlines() if l.strip()]
    cont = [q["queue_s"] for q in reqs if q["step_id"] > 0]
    dec = [json.loads(l) for l in (out / "decisions.jsonl").read_text().splitlines() if l.strip()]
    misses = [d for d in dec if d["kind"] == "admit" and d["step"] > 0 and not d["hit"]]
    overhead = json.loads((out / "policy_overhead.json").read_text())
    statuses = {}
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    rss = [s["rss"] for s in samples if isinstance(s.get("rss"), int)]
    summary = dict(
        policy=policy, tasks=len(rows), completed=len(ok), failed=len(rows) - len(ok), statuses=statuses,
        drain_s=wall, goodput=len(ok) / wall, p50_s=percentile(lat, .5) if lat else None,
        p95_s=percentile(lat, .95) if lat else None, p99_s=percentile(lat, .99) if lat else None,
        queue_mean_s=sum(r["queue_s"] for r in ok) / len(ok) if ok else None,
        cont_wait_p95_s=percentile(cont, .95) if cont else 0.0,
        resumes=sum(1 for d in dec if d["kind"] == "admit" and d["step"] > 0),
        resume_misses=len(misses), reprefill_tokens=sum(d["reserve"] for d in misses),
        evictions=sum(1 for d in dec if d["kind"] == "evict"),
        policy_us_per_call=overhead["us_per_call"], policy_calls=overhead["calls"],
        peak_rss_bytes=max(rss, default=None), memory_samples=len(rss))
    write_json(out / "summary.json", summary)
    return summary


def run_one(policy, tasks, out, config_path, binary=None, library_path=None, timeout=120):
    """Start a fresh server, run ``tasks`` under ``policy``, stop the server, return the summary dict."""
    config = load_launch_config(config_path, binary, library_path)
    srv = config["server"]
    base = f"http://{srv['host']}:{srv['port']}"
    out = Path(out)
    server = LlamaServer(srv)
    proc = server.start()
    samples, stop = [], threading.Event()
    try:
        wait_for_server(proc, srv)
        requests.post(base + "/v1/chat/completions", timeout=120, json=dict(
            messages=[dict(role="user", content="Say OK.")], max_tokens=4, cache_prompt=False))  # touch weights
        requests.post(f"{base}/slots/0?action=erase", timeout=300)

        def collect():
            for s in monitor_process(pid=proc.pid, interval=0.1):
                samples.append(s)
                if stop.is_set():
                    break
        th = threading.Thread(target=collect, daemon=True)
        th.start()
        rows, wall = run_tasks_policy(
            tasks, make_policy(policy), out, base + "/v1/chat/completions",
            pool_tokens=srv["context_size"], n_slots=srv["parallel_slots"], timeout=timeout,
            counter=http_tokenizer(base), eraser=http_slot_eraser(base))
        stop.set()
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()
    return summarize_run(out, rows, wall, samples, policy)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--workload", default="workloads/memory-budget-cpu-v1.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--config", type=Path, default=Path("phase2-cpu.yml"))
    ap.add_argument("--binary")
    ap.add_argument("--library-path")
    ap.add_argument("--tool-delay", type=float)
    ap.add_argument("--arrival-rate", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args(argv)
    tasks = load_tasks(a.workload, a.tool_delay, a.arrival_rate, a.seed)
    print(json.dumps(run_one(a.policy, tasks, a.output, a.config, a.binary, a.library_path, a.timeout), indent=2))


if __name__ == "__main__":
    main()
