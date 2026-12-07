"""Real-server workload for Phase 2: multi-step agent tasks whose context grows.

Same JSONL schema and programmatic validators as Phase 1 (``expected`` + ``json_integer``,
``tool_add`` / ``{tool_result}`` substitution), so ``src.runner.validate`` grades every step and
quality cannot be traded for speed.

Task types (mix names match the simulator):
  agent      4-7 steps. System prompt (~250 tok) + each later step appends a block of distractor
             "records" (observation) and asks the model to copy the tool's number. History therefore
             grows to 1-3k tokens, and each step is followed by a (configurable) tool delay.
  short      one step, Phase 1 arithmetic.
  three_step Phase 1 three-step chain.
  long_ctx   one step, ~100-130 records, look up one record.

Known difference from the simulator: real steps are copy/lookup tasks, so generated tokens per step are
small (~12), whereas the simulator's agent steps generate 40-220 tokens. The real workload stresses
context growth and tool waits; it does not stress long outputs (use ``long_output`` tasks from the
Phase 1 profile for that).

    python -m workloads.agent_chain --count 32 --seed 1 --mix agent --tool-delay 2 --output workloads/p2/a.jsonl
"""
import argparse
import json
import random
from pathlib import Path

MIXES = {
    "agent": dict(agent=.5, short=.2, three_step=.2, long_ctx=.1),
    "base": dict(short=.25, long_ctx=.25, three_step=.25, agent=.25),
    # mostly single-step tasks: the real-server counterpart of the simulator's "light" mix, where a memory-aware
    # policy is expected to give little or no benefit
    "light": dict(short=.70, three_step=.20, long_ctx=.10),
}
SCHEMA = {"type": "json_schema", "json_schema": {"name": "calculation", "schema": {
    "type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"],
    "additionalProperties": False}}}
GEN_FIRST = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget_tokens": 512, "response_format": SCHEMA}
GEN_COPY = {"chat_template_kwargs": {"enable_thinking": False}, "response_format": SCHEMA}
SYSTEM = ("You are a tool-using assistant. After each step an external tool returns a number together with a log of "
          "unrelated records. The records are noise: never use them. Always answer with a JSON object whose "
          "answer field is the single integer requested. ") * 4
COPY = ("Read the number returned by the external tool: {tool_result}. Copy this NEW value, replacing your previous "
        "answer. Return a JSON object with the result in the answer field.")


def _records(rng, n, start=0):
    return "".join(f"Record {start + i}: value {rng.randint(100, 999)}.\n" for i in range(n))


def _first(rng):
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    return a + b, dict(prompt=f"Calculate the sum of {a} and {b}. Return a JSON object with the result in the answer field.",
                       max_tokens=768, expected=str(a + b), answer_format="json_integer", generation=GEN_FIRST)


def _chain(rng, n_steps, tool_delay, records, jitter=0.5):
    exp, step0 = _first(rng)
    steps = [step0]
    for k in range(n_steps - 1):
        add = rng.randint(1, 9)
        steps[-1].update(tool_add=add, tool_delay_s=round(tool_delay * rng.lognormvariate(-0.125, jitter), 4)
                         if jitter else tool_delay)
        exp += add
        lo, hi = records
        prompt = ("Tool output:\n" + _records(rng, rng.randint(lo, hi), 100 * (k + 1)) + "\n" + COPY)
        steps.append(dict(prompt=prompt, max_tokens=128, expected=str(exp), answer_format="json_integer",
                          generation=GEN_COPY))
    return steps


def make_task(kind, rng, tool_delay):
    if kind == "short":
        return [_first(rng)[1]], []
    if kind == "three_step":
        return _chain(rng, 3, tool_delay, (0, 0), jitter=0), []
    if kind == "agent":
        return _chain(rng, rng.randint(4, 7), tool_delay, (10, 40)), [dict(role="system", content=SYSTEM)]
    if kind == "long_ctx":
        n = rng.randint(100, 130)
        vals = [rng.randint(100, 999) for _ in range(n)]
        k = rng.randrange(n)
        body = "".join(f"Record {i}: value {v}.\n" for i, v in enumerate(vals))
        return [dict(prompt=body + f"What is the value in Record {k}? Return a JSON object with the result in the answer field.",
                     max_tokens=768, expected=str(vals[k]), answer_format="json_integer", generation=GEN_FIRST)], []
    raise ValueError(kind)


def generate(count=32, seed=0, mix="agent", tool_delay=2.0, arrival_rate=None, burst_spacing=0.02):
    """Seeded tasks; content and arrival use independent RNG streams (same seed => same tasks at any rate)."""
    rc, ra = random.Random(f"agent-content-{seed}-{mix}"), random.Random(f"agent-arrival-{seed}")
    kinds, probs = zip(*MIXES[mix].items())
    out, t = [], 0.0
    for i in range(count):
        kind = rc.choices(kinds, probs)[0]
        steps, init = make_task(kind, rc, tool_delay)
        if arrival_rate:
            t += ra.expovariate(arrival_rate)
        else:
            t = i * burst_spacing
        out.append(dict(task_id=f"task-{i:04d}", task_type=kind, arrival_offset_s=round(t, 4), steps=steps,
                        initial_messages=init, workload_profile="p2-agent-chain-v1", workload_seed=seed,
                        tool_delay_s=tool_delay))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mix", choices=list(MIXES), default="agent")
    ap.add_argument("--tool-delay", type=float, default=2.0)
    ap.add_argument("--arrival-rate", type=float)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    tasks = generate(a.count, a.seed, a.mix, a.tool_delay, a.arrival_rate)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(f"{len(tasks)} tasks -> {a.output}")


if __name__ == "__main__":
    main()
