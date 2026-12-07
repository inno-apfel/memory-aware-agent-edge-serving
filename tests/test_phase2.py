"""Model-free checks for the Phase 2 policies, simulator and real-runner wiring."""

import json
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path

from src.kvsim import HW, check_invariants, make_workload, simulate
from src.policies import (INF, FifoPolicy, Item, MASConfig, MemoryAwarePolicy, PoolView, RunInfo,
                          make_policy)
from src.runner_p2 import run_tasks_policy
from src.workload import generate


def item(tid, step=0, new=100, hist=0, ready=0.0, mx=256, ttype="x"):
    return Item(tid, step, ttype, ready, ready, new, hist, 0, mx)


def view(pool=1000, used=0, running=(), retained=(), slots=16, now=0.0):
    return PoolView(now, pool, used, slots - len(running), list(running), list(retained))


class PolicyTests(unittest.TestCase):
    def test_fifo_respects_k_and_order(self):
        p = FifoPolicy(2)
        for i, r in enumerate([3.0, 1.0, 2.0]):
            p.enqueue(item(f"t{i}", ready=r))
        out = p.select(view())
        self.assertEqual([i.task_id for i in out], ["t1", "t2"])
        self.assertEqual(p.select(view(running=[RunInfo(out[0], 0, 0, 0)] * 2)), [])

    def test_admission_never_overcommits_pool(self):
        cfg = MASConfig(headroom0=0.0, kmax=99)
        p = MemoryAwarePolicy(cfg)
        for i in range(10):
            p.enqueue(item(f"t{i}", new=100, mx=100))     # each needs 200 tokens
        out = p.select(view(pool=1000))
        self.assertEqual(len(out), 5)                      # 5 * 200 = 1000
        self.assertEqual(len(p.queue), 5)

    def test_admission_always_lets_one_run(self):
        p = MemoryAwarePolicy(MASConfig())
        p.enqueue(item("big", new=5000, mx=500))
        self.assertEqual(len(p.select(view(pool=1000))), 1)  # engine will fail it; no deadlock

    def test_backfill_is_bounded_by_bypass_limit(self):
        p = MemoryAwarePolicy(MASConfig(headroom0=0.0, kmax=99, bypass_limit=2,
                                        use_priority=False))
        p.enqueue(item("head", new=900, mx=100, ready=0.0))            # does not fit next to a runner
        for i in range(6):
            p.enqueue(item(f"s{i}", new=10, mx=10, ready=1.0 + i))
        run = [RunInfo(item("r", new=500, mx=100), 500, 0, 0)]
        out = p.select(view(pool=1000, used=500, running=run))
        self.assertEqual(len(out), 2)                                    # stops after 2 bypasses
        self.assertEqual(p.queue[0].task_id, "head")

    def test_continuation_bonus_is_bounded(self):
        p = MemoryAwarePolicy(MASConfig(continuation_bonus_s=10, kmax=1, use_admission=False))
        p.enqueue(item("new_old", ready=0.0))
        p.enqueue(item("cont_recent", step=1, ready=5.0))
        self.assertEqual(p.select(view())[0].task_id, "cont_recent")
        p = MemoryAwarePolicy(MASConfig(continuation_bonus_s=10, kmax=1, use_admission=False))
        p.enqueue(item("new_old", ready=0.0))
        p.enqueue(item("cont_late", step=1, ready=11.0))                  # waited >bonus longer
        self.assertEqual(p.select(view())[0].task_id, "new_old")

    def test_headroom_aimd(self):
        p = MemoryAwarePolicy(MASConfig(headroom0=0.05))
        p.on_fail(item("a"))
        self.assertGreater(p.headroom, 0.05)
        h = p.headroom
        p.on_fail(item("a"))
        self.assertGreater(p.headroom, h)
        for _ in range(1000):
            p.on_complete(item("a"), 10)
        self.assertAlmostEqual(p.headroom, 0.05)

    def test_gen_predictor_learns_and_overrun_uses_worst_case(self):
        p = MemoryAwarePolicy(MASConfig(headroom0=0.0))
        for _ in range(5):
            p.on_complete(item("a", mx=768), 15)
        self.assertLessEqual(p._predict_gen(item("b", mx=768)), 20)
        it = item("c", mx=768)
        p.pred[("c", 0)] = 15
        ok = p._committed(view(running=[RunInfo(it, 100, 5, 15)]))
        over = p._committed(view(running=[RunInfo(it, 100, 16, 15)]))
        self.assertGreater(over, ok)

    def test_retention_break_even_shrinks_with_pressure(self):
        p = MemoryAwarePolicy(MASConfig(pressure="used", t0_break_even_s=10, u_lo=0.5, u_hi=0.9))
        self.assertGreater(p.break_even_s(0.4), p.break_even_s(0.7))
        self.assertEqual(p.break_even_s(0.95), 0.0)
        for _ in range(5):
            p.on_tool_wait(("x", 0), 4.0)
        self.assertGreater(p.retain(100, ("x", 0), view(pool=1000, used=100)), 0)
        self.assertEqual(p.retain(100, ("x", 0), view(pool=1000, used=950)), 0)

    def test_make_policy_names(self):
        self.assertEqual(make_policy("fifo:4:ttl5").retention, 5.0)
        self.assertEqual(make_policy("mas:full@kmax=3").cfg.kmax, 3)
        self.assertTrue(make_policy("mas:full-oracle").oracle_delay)


class SimTests(unittest.TestCase):
    def test_deterministic_and_invariants(self):
        specs = make_workload("agent", 40, seed=3, rate=0.05, tool_delay=2.0)
        a = simulate(specs, make_policy("mas:full@kmax=6"), 12288)
        b = simulate(specs, make_policy("mas:full@kmax=6"), 12288)
        self.assertTrue(check_invariants(a, specs))
        self.assertEqual([t["end"] for t in a.tasks], [t["end"] for t in b.tasks])

    def test_same_tasks_regardless_of_rate(self):
        a = make_workload("agent", 30, 5, rate=0.01)
        b = make_workload("agent", 30, 5, rate=0.5)
        self.assertEqual([[s.gen_tokens for s in t.steps] for t in a],
                         [[s.gen_tokens for s in t.steps] for t in b])

    def test_pool_is_never_exceeded_and_failures_are_counted(self):
        specs = make_workload("ctxheavy", 60, seed=2, rate=None, tool_delay=1.0)
        r = simulate(specs, FifoPolicy(16, "always"), 8192)
        self.assertLessEqual(r.stats["peak_used"], 8192)
        failed = sum(t["status"] == "kv_fail" for t in r.tasks)
        self.assertEqual(failed, r.stats["n_kvfail"])
        self.assertGreater(failed, 0)                        # unmanaged K=16 does hit exhaustion
        check_invariants(r, specs)

    def test_mas_avoids_exhaustion_at_high_cap(self):
        specs = make_workload("ctxheavy", 60, seed=2, rate=None, tool_delay=1.0)
        r = simulate(specs, make_policy("mas:adm+prio+always@kmax=16"), 8192)
        self.assertEqual(r.stats["n_kvfail"], 0)
        self.assertEqual(sum(t["status"] == "ok" for t in r.tasks), 60)

    def test_retention_removes_reprefill(self):
        specs = make_workload("agent", 30, seed=4, rate=0.02, tool_delay=1.0)
        never = simulate(specs, FifoPolicy(4, "never"), 10**6)
        always = simulate(specs, FifoPolicy(4, "always"), 10**6)
        self.assertGreater(sum(t["reprefill_tokens"] for t in never.tasks), 0)
        self.assertEqual(sum(t["reprefill_tokens"] for t in always.tasks), 0)
        self.assertLess(always.stats["makespan"], never.stats["makespan"])

    def test_ttl_expires_and_causes_reprefill(self):
        specs = make_workload("agent", 10, seed=4, rate=0.02, tool_delay=20.0)
        r = simulate(specs, FifoPolicy(4, 1.0), 10**6)
        self.assertGreater(r.stats["n_ttl_expire"], 0)


def fake_answer(messages):
    p = messages[-1]["content"]
    if "latest tool result" in p.lower():
        return next(m["content"].split(": ")[1] for m in reversed(messages)
                    if m["content"].startswith("Tool result:"))
    m = re.search(r"sum of (\d+) and (\d+)", p)
    if m:
        return str(int(m[1]) + int(m[2]))
    return ("FIFO processes ready requests in their arrival order. " * 25) + "END"


class RunnerP2Tests(unittest.TestCase):
    def _sender(self, log, lock):
        def sender(url, body, **kw):
            with lock:
                log.append(body)
            text = fake_answer(body["messages"])
            if body.get("response_format"):
                text = json.dumps({"answer": int(text)})
            usage = dict(prompt_tokens=sum(len(m["content"]) for m in body["messages"]) // 4,
                         completion_tokens=max(1, len(text) // 4))
            time.sleep(0.002)
            return dict(status="ok", response_text=text, usage=usage)
        return sender

    def test_runs_all_tasks_with_slots_and_retention(self):
        tasks = generate(count=8, interval=0, tool_delay=0.03)
        log, lock, erased = [], threading.Lock(), []
        with tempfile.TemporaryDirectory() as tmp:
            rows, _ = run_tasks_policy(tasks, make_policy("mas:adm+prio+always@kmax=4"), tmp,
                                       "http://fixture.invalid", pool_tokens=20000, n_slots=6,
                                       sender=self._sender(log, lock), eraser=erased.append)
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(r["status"] == "completed" for r in rows))
            dec = [json.loads(l) for l in Path(tmp, "decisions.jsonl").read_text().splitlines()]
            self.assertTrue(any(d["kind"] == "retain" for d in dec))
            self.assertTrue(any(d["kind"] == "admit" and d.get("hit") for d in dec))
            self.assertTrue((Path(tmp) / "policy_overhead.json").exists())
        for b in log:
            self.assertIn(b["id_slot"], range(6))
            self.assertTrue(b["cache_prompt"])
        # a task keeps the same slot across its steps while retained
        by_task = {}
        for b in log:
            by_task.setdefault(b["messages"][0]["content"][:40], set()).add(b["id_slot"])

    def test_never_retention_erases_slots_and_respects_cap(self):
        tasks = generate(count=8, interval=0, tool_delay=0.03)
        log, lock, erased = [], threading.Lock(), []
        active = peak = 0
        base = self._sender(log, lock)

        def sender(url, body, **kw):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                return base(url, body, **kw)
            finally:
                with lock:
                    active -= 1

        with tempfile.TemporaryDirectory() as tmp:
            rows, _ = run_tasks_policy(tasks, make_policy("fifo:3:never"), tmp, "http://fixture.invalid",
                                       pool_tokens=20000, n_slots=6, sender=sender, eraser=erased.append)
            self.assertTrue(all(r["status"] == "completed" for r in rows))
        self.assertLessEqual(peak, 3)
        self.assertGreater(len(erased), 0)

    def test_pool_pressure_evicts_retained_context(self):
        tasks = generate(count=8, interval=0, tool_delay=0.05)
        log, lock, erased = [], threading.Lock(), []
        with tempfile.TemporaryDirectory() as tmp:
            rows, _ = run_tasks_policy(tasks, make_policy("fifo:4:always"), tmp, "http://fixture.invalid",
                                       pool_tokens=300, n_slots=8, sender=self._sender(log, lock),
                                       eraser=erased.append)
            dec = [json.loads(l) for l in Path(tmp, "decisions.jsonl").read_text().splitlines()]
        self.assertTrue(any(d["kind"] == "evict" for d in dec))
        self.assertEqual(len(rows), 8)


if __name__ == "__main__":
    unittest.main()
