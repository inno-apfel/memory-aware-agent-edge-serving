"""Tests for the real-server tooling that does not need a server: generator, matrix planning, hw fit."""
import json
import random
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from experiments import run_phase2_matrix as mx
from src.policies import make_policy
from src.runner_p2 import run_tasks_policy
from workloads.agent_chain import generate


def perfect_sender(url, body, **kw):
    p = body["messages"][-1]["content"]
    m = re.search(r"sum of (\d+) and (\d+)", p)
    if m:
        v = int(m[1]) + int(m[2])
    elif "What is the value in Record" in p:
        k = int(re.search(r"Record (\d+)\?", p)[1])
        v = int(re.search(rf"Record {k}: value (\d+)", p)[1])
    else:
        v = int(re.search(r"external tool: (\d+)\.", p)[1])
    return dict(status="ok", response_text=json.dumps({"answer": v}), usage=dict(prompt_tokens=50, completion_tokens=5))


class GeneratorTests(unittest.TestCase):
    def test_deterministic_and_rate_independent_content(self):
        a, b = generate(12, 3, "agent", 2.0, 0.05), generate(12, 3, "agent", 2.0, 0.5)
        self.assertEqual([t["steps"] for t in a], [t["steps"] for t in b])
        self.assertNotEqual([t["arrival_offset_s"] for t in a], [t["arrival_offset_s"] for t in b])
        self.assertEqual(generate(12, 3), generate(12, 3))

    def test_agent_context_grows_and_tool_delay_applied(self):
        agents = [t for t in generate(40, 1, "agent", 3.0) if t["task_type"] == "agent"]
        self.assertTrue(agents)
        for t in agents:
            self.assertGreaterEqual(len(t["steps"]), 4)
            self.assertTrue(all(s["tool_delay_s"] > 0 for s in t["steps"][:-1]))
            self.assertNotIn("tool_delay_s", t["steps"][-1])
            lens = [len(s["prompt"]) for s in t["steps"][1:]]
            self.assertTrue(all(n > 300 for n in lens))

    def test_perfect_model_passes_every_validator(self):
        tasks = generate(20, 5, "base", 0.01)
        with tempfile.TemporaryDirectory() as d:
            rows, _ = run_tasks_policy(tasks, make_policy("fifo:4:always"), d, "http://x", pool_tokens=10**6,
                                       n_slots=8, sender=perfect_sender)
        self.assertEqual({r["status"] for r in rows}, {"completed"})


class MatrixTests(unittest.TestCase):
    def _fake(self, root, stage, label, completed, failed, p95):
        d = root / stage / label
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(dict(
            policy="x", completed=completed, failed=failed, p95_s=p95, drain_s=100.0, peak_rss_bytes=1)))

    def test_eval_plan_counts_rotation_and_rates(self):
        root = Path(tempfile.mkdtemp())
        (root / "capacity.json").write_text(json.dumps(dict(capacity_tasks_per_s=0.2)))
        a = NS(stage="eval", repeats=3, delays=[0.1, 2.0, 10.0], loads=[1.1], pool=4096, count=32)
        runs = mx.plan(a, root)
        self.assertEqual(len(runs), 4 * 3 * 1 * 3)
        self.assertAlmostEqual(runs[0]["rate"], 0.22)
        orders = [[r["label"].split("__rep")[0] for r in runs if r["rep"] == k] for k in range(3)]
        self.assertNotEqual(orders[0], orders[1])                     # rotated order across repeats
        by = {(r["delay"], r["rho"], r["rep"]): r["seed"] for r in runs}
        self.assertEqual(len({r["seed"] for r in runs if r["rep"] == 0}), 1)  # paired workloads per repeat

    def test_dev_selection_and_failure_penalty(self):
        root = Path(tempfile.mkdtemp())
        for lab, c, f, p in [("always-k2-s1", 32, 0, 300), ("always-k4-s1", 32, 0, 200), ("always-k8-s1", 28, 4, 100),
                             ("never-k2-s1", 32, 0, 600), ("never-k4-s1", 32, 0, 500),
                             ("mas-kmax4-s1", 32, 0, 180), ("mas-kmax6-s1", 32, 0, 190)]:
            self._fake(root, "dev", lab, c, f, p)
        mx.finish(NS(stage="dev"), root)
        sel = json.loads((root / "dev_select.json").read_text())
        self.assertEqual((sel["k_always"], sel["k_never"], sel["mas_kmax"]), (4, 4, 4))  # k8 is faster but fails tasks

    def test_eval_policies_use_dev_choice(self):
        pols = mx.eval_policies(dict(k_never=2, k_always=6, mas_kmax=7))
        self.assertEqual(pols["fifo-always"], "fifo:6:always")
        self.assertEqual(make_policy(pols["mas-core"]).cfg.kmax, 7)
        self.assertFalse(make_policy(pols["mas-noprio"]).cfg.use_priority)


class PressureMasPlanTests(unittest.TestCase):
    def test_plan_isolates_admission_and_scheduler(self):
        a = NS(stage="pressure-mas", pools=[4096, 6144], seeds=[1, 2], capacity_delay=2.0, count=12)
        runs = mx.plan(a, Path(tempfile.mkdtemp()))
        self.assertEqual(len(runs), 2 * 2 * 3)
        by = {r["name"]: r["policy"] for r in runs}
        self.assertEqual(by["fifo8"], "fifo:8:always")
        mas, noadm = make_policy(by["mas8"]).cfg, make_policy(by["mas8-noadm"]).cfg
        self.assertTrue(mas.use_admission)
        self.assertFalse(noadm.use_admission)
        self.assertEqual((mas.kmax, noadm.kmax), (8, 8))
        self.assertTrue(all(r["rho"] is None for r in runs))      # burst, like the pressure stage


class MixAndDiagnosticTests(unittest.TestCase):
    def test_light_mix_is_short_dominated_and_valid(self):
        tasks = generate(60, 7, "light", 0.01)
        share = sum(t["task_type"] == "short" for t in tasks) / len(tasks)
        self.assertGreater(share, 0.55)
        self.assertNotIn("agent", {t["task_type"] for t in tasks})
        with tempfile.TemporaryDirectory() as d:
            rows, _ = run_tasks_policy(tasks[:16], make_policy("fifo:4:always"), d, "http://x", pool_tokens=10**6,
                                       n_slots=8, sender=perfect_sender)
        self.assertEqual({r["status"] for r in rows}, {"completed"})

    def test_prefill_diagnostic_isolates_the_slow_condition(self):
        from scripts.probe_prefill_conditions import run

        def post(base, body):
            return dict(status=200, prompt_tokens=1112, prompt_ms=8600 * (6.5 if "reasoning_budget_tokens" in body else 1), cache_n=0)

        rows = {r["condition"]: r["median_tok_per_s"] for r in run(
            "http://x", repeats=2, post=post, stream=lambda b, body: dict(status=200, ttft_s=8.7),
            erase_fn=lambda b, s: None, bg_start=lambda: None)}
        self.assertGreater(rows["plain"], 100)
        self.assertGreater(rows["json_schema"], 100)
        self.assertLess(rows["thinking_kwargs"], 25)       # the injected cause is found
        self.assertLess(rows["workload_body"], 25)


class FitHwTests(unittest.TestCase):
    def test_recovers_constants(self):
        from scripts.fit_hw import fit
        rng, rows, t = random.Random(1), [], 0.0
        t0, t1, tps = 0.05, 0.02, 150.0
        for _ in range(30):
            p, g = rng.choice([60, 1200]), rng.randint(40, 120)
            ttft = p / tps + t0 + t1
            rows.append(dict(status="ok", ttft=ttft, dispatch=t, end=t + ttft + (g - 1) * (t0 + t1),
                             usage=dict(prompt_tokens=p, completion_tokens=g)))
            t = rows[-1]["end"] + 0.1
        for _ in range(30):
            g = rng.randint(60, 120)
            for _ in range(2):
                rows.append(dict(status="ok", ttft=0.5, dispatch=t, end=t + 0.5 + (g - 1) * (t0 + 2 * t1),
                                 usage=dict(prompt_tokens=60, completion_tokens=g)))
            t = rows[-1]["end"] + 0.1
        d = Path(tempfile.mkdtemp())
        (d / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        r = fit([d])
        self.assertAlmostEqual(r["t0"], t0, places=3)
        self.assertAlmostEqual(r["t1"], t1, places=3)
        self.assertLess(abs(r["prefill_tps"] - tps) / tps, 0.1)


if __name__ == "__main__":
    unittest.main()
