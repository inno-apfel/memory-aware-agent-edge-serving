"""Policy-driven agent runner for a real llama.cpp server (Phase 2).

Same artifacts as :mod:`src.runner` (timeline/events/requests/tasks JSONL) plus
``decisions.jsonl`` and policy-overhead accounting, but the scheduling decision
is delegated to a :class:`src.policies.Policy`.

Runtime controls used (all exposed by llama-server; verify against the pinned
build with ``scripts/probe_kv_exhaustion.py`` before trusting results):

* ``id_slot`` in the request body pins a task to one server slot.
* ``cache_prompt: true`` lets the next step of that task reuse the slot's KV
  (common-prefix match) instead of re-prefilling the whole history. This is the
  only way to *retain* a context across a tool wait; ``false`` reproduces the
  Phase 1 behaviour.
* ``POST /slots/<id>?action=erase`` drops a slot's KV (our eviction primitive).
* The pool is the unified KV cache: start the server with ``--kv-unified``,
  ``-np`` >= max in-flight + retained contexts and ``-c`` = pool tokens
  (see ``phase2-cpu.yml``).

Accounting is client-side (admitted reservations + retained contexts) because
no runtime counter is assumed; if ``/metrics`` exposes KV usage it can be
compared against ``decisions.jsonl`` offline.

Known limitation: the streaming client reports no mid-request progress, so
``gen_done`` is 0 for running requests and overrun detection happens only at
completion. The AIMD headroom absorbs mis-prediction.
"""

from __future__ import annotations

import heapq
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from src.client import send_request
from src.policies import INF, Item, Policy, PoolView, RetInfo, RunInfo
from src.runner import (GENERATION_FIELDS, _arrive, _build_request_body, _emit_event, _finish_task,
                        _invoke, _write_request, _write_timeline, integer_answer, validate)

TEMPLATE_OVERHEAD_TOKENS = 12


def estimate_tokens(text: str) -> int:
    """Cheap fallback token counter (~3.6 characters per token)."""
    return int(len(text) / 3.6) + 1


def http_tokenizer(base_url: str):
    """Exact token counter through llama-server's ``/tokenize``."""
    def count(text):
        r = requests.post(base_url + "/tokenize", json={"content": text}, timeout=60)
        r.raise_for_status()
        return len(r.json()["tokens"])
    return count


def http_slot_eraser(base_url: str):
    def erase(slot):
        # On a busy CPU server the control endpoint is served only between
        # generations; 10 s was too short here and aborted a whole run.
        requests.post(f"{base_url}/slots/{slot}?action=erase", timeout=300).raise_for_status()
    return erase


class _Slots:
    def __init__(self, n):
        self.free = list(range(n))

    def take(self):
        return self.free.pop(0) if self.free else None

    def give(self, s):
        self.free.insert(0, s)


def run_tasks_policy(tasks, policy: Policy, output, url, pool_tokens, n_slots=16, timeout=120,
                     sender=send_request, counter=estimate_tokens, eraser=None, poll_s=0.001):
    """Run ``tasks`` under ``policy`` and return ``(task_rows, elapsed_s)``.

    Args:
        tasks: Phase 1 workload tasks (``steps`` with ``prompt``, ``max_tokens``...).
        policy: any :class:`Policy`; one instance per run.
        pool_tokens: size of the unified KV pool in tokens (the ``-c`` value).
        n_slots: server ``-np``; also the maximum of running + retained contexts.
        counter: ``text -> token count``. Use :func:`http_tokenizer` on a real server.
        eraser: ``slot -> None`` that erases a slot's KV (``None`` = no-op, for tests).
    """
    if not tasks or pool_tokens < 1 or n_slots < 1 or timeout <= 0:
        raise ValueError("Invalid run parameters")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate IDs")
    for t in tasks:
        if t["arrival_offset_s"] < 0 or not t["steps"]:
            raise ValueError("Invalid task")
        for s in t["steps"]:
            if set(s.get("generation", {})) - GENERATION_FIELDS:
                raise ValueError("Unsupported generation parameters")
    eraser = eraser or (lambda slot: None)

    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    origin = time.perf_counter()
    _write_timeline(out, origin)
    events = (out / "events.jsonl").open("w", encoding="utf-8")
    reqs = (out / "requests.jsonl").open("w", encoding="utf-8")
    taskfile = (out / "tasks.jsonl").open("w", encoding="utf-8")
    decfile = (out / "decisions.jsonl").open("w", encoding="utf-8")
    run_id = out.name
    seq = itertools.count()
    slots = _Slots(n_slots)
    wake = []                     # (time, seq, state): arrival or tool return
    states, rows = [], []
    inflight = {}                 # future -> (state, item, body, running_info)
    running = {}                  # task_id -> RunInfo
    retained = {}                 # task_id -> dict(slot, ctx, last_used, expect_return, expire)
    pol_time = [0.0, 0]

    def now():
        return time.perf_counter() - origin

    def pcall(fn, *a):
        t = time.perf_counter()
        r = fn(*a)
        pol_time[0] += time.perf_counter() - t
        pol_time[1] += 1
        return r

    def view():
        used = sum(r.item.prompt_total for r in running.values()) + sum(v["ctx"] for v in retained.values())
        ret = [RetInfo(tid, v["key"], v["ctx"], v["last_used"], v["expect_return"]) for tid, v in retained.items()]
        return PoolView(now(), pool_tokens, used, n_slots - len(running), list(running.values()), ret)

    def log_decision(kind, **kw):
        decfile.write(json.dumps(dict(t=now(), kind=kind, **kw)) + "\n")

    def evict(tid, reason):
        v = retained.pop(tid)
        eraser(v["slot"])
        slots.give(v["slot"])
        states_by_id[tid]["slot"] = None
        log_decision("evict", task=tid, ctx=v["ctx"], reason=reason)

    def evict_one(exclude=None):
        cands = [RetInfo(tid, v["key"], v["ctx"], v["last_used"], v["expect_return"])
                 for tid, v in retained.items() if tid != exclude]
        if not cands:
            return False
        evict(pcall(policy.evict_order, cands, view())[0].task_id, "pressure")
        return True

    states_by_id = {}
    for task in tasks:
        st = dict(task=task, step=0, history=list(task.get("initial_messages", [])), queue_s=0.0,
                  tool_wait_s=0.0, arrived=False, steps_completed=0, slot=None, hist_tokens=0,
                  tool_result=None)
        states.append(st)
        states_by_id[task["task_id"]] = st
        heapq.heappush(wake, (task["arrival_offset_s"], next(seq), st))
    for st in states:
        init = " ".join(m["content"] for m in st["history"])
        st["hist_tokens"] = counter(init) + TEMPLATE_OVERHEAD_TOKENS * len(st["history"]) if init else 0

    def make_item(st, ready_at):
        step = st["task"]["steps"][st["step"]]
        prompt = step["prompt"].replace("{tool_result}", str(st["tool_result"]))
        tid = st["task"]["task_id"]
        return Item(tid, st["step"], st["task"]["task_type"], ready_at, st["task"]["arrival_offset_s"],
                    counter(prompt) + TEMPLATE_OVERHEAD_TOKENS, st["hist_tokens"],
                    retained[tid]["ctx"] if tid in retained else 0, step["max_tokens"])

    dirty = True
    try:
        with ThreadPoolExecutor(max_workers=n_slots) as pool:
            while wake or inflight or policy.queue:
                t_now = now()
                # tool returns / arrivals -> policy queue
                while wake and wake[0][0] <= t_now:
                    ready_at, _, st = heapq.heappop(wake)
                    if not st["arrived"]:
                        _arrive(st, t_now, events, run_id, origin)
                    pcall(policy.enqueue, make_item(st, ready_at))
                    dirty = True
                # TTL expiry of retained contexts
                for tid in [k for k, v in retained.items() if v["expire"] <= t_now]:
                    evict(tid, "ttl")
                # completions
                for fut in list(inflight):
                    if not fut.done():
                        continue
                    st, item, body, ready_at = inflight.pop(fut)
                    dispatch, end, result = fut.result()
                    tid = item.task_id
                    running.pop(tid, None)
                    dirty = True
                    st["queue_s"] += dispatch - ready_at
                    _write_request(reqs, events, run_id, origin, st, ready_at, dispatch, end, body, result)
                    step = st["task"]["steps"][st["step"]]
                    failed = result["status"] != "ok"
                    status = result["status"] if failed else None
                    if not failed and not validate(step, result["response_text"]):
                        failed, status = True, "validation_failed"
                    usage = result.get("usage") or {}
                    gen = usage.get("completion_tokens") or counter(result.get("response_text", ""))
                    if failed:
                        if not str(status).startswith("validation"):
                            pcall(policy.on_fail, item)
                        _finish_task(st, status, rows, taskfile, events, run_id, origin)
                        if st["slot"] is not None:
                            eraser(st["slot"])
                            slots.give(st["slot"])
                            st["slot"] = None
                        continue
                    pcall(policy.on_complete, item, gen)
                    st["steps_completed"] += 1
                    st["history"] = body["messages"] + [dict(role="assistant", content=result["response_text"])]
                    st["hist_tokens"] = (usage.get("prompt_tokens") or item.prompt_total) + gen
                    st["step"] += 1
                    if st["step"] == len(st["task"]["steps"]):
                        _finish_task(st, "completed", rows, taskfile, events, run_id, origin)
                        if st["slot"] is not None:
                            slots.give(st["slot"])
                            st["slot"] = None
                        continue
                    delay = step.get("tool_delay_s", 0)
                    tool_start = now()
                    st["tool_wait_s"] += delay
                    if "tool_add" in step:
                        value = int(integer_answer(step, result["response_text"])) + step["tool_add"]
                        st["tool_result"] = value
                        st["history"].append(dict(role="user", content=f"Tool result: {value}"))
                        st["hist_tokens"] += counter(f"Tool result: {value}") + TEMPLATE_OVERHEAD_TOKENS
                    key = (item.task_type, item.step)
                    pcall(policy.on_tool_wait, key, delay)
                    ttl = pcall(policy.retain, st["hist_tokens"], key, view(), delay if policy.oracle_delay else None)
                    if ttl > 0 and st["slot"] is not None:
                        exp = pcall(policy.expect_delay, key, delay if policy.oracle_delay else None)
                        retained[tid] = dict(slot=st["slot"], ctx=st["hist_tokens"], last_used=tool_start, key=key,
                                             expect_return=tool_start + exp,
                                             expire=INF if ttl == INF else tool_start + ttl)
                        log_decision("retain", task=tid, ctx=st["hist_tokens"], ttl=None if ttl == INF else ttl)
                    else:
                        if st["slot"] is not None:
                            eraser(st["slot"])
                            slots.give(st["slot"])
                            st["slot"] = None
                        log_decision("drop", task=tid, ctx=st["hist_tokens"])
                    _emit_event(events, run_id, origin, "tool_wait", st, tool_start=tool_start,
                                tool_end=tool_start + delay)
                    heapq.heappush(wake, (tool_start + delay, next(seq), st))
                # admission
                if dirty and policy.queue:
                    dirty = False
                    started = pcall(policy.select, view())
                    for item in started:
                        st = states_by_id[item.task_id]
                        tid = item.task_id
                        hit = tid in retained
                        if hit:
                            v = retained.pop(tid)       # keep slot and KV
                            st["slot"] = v["slot"]
                        # make room in the pool for what this request adds
                        add = item.new_tokens if hit else item.prompt_total
                        while view().used + add > pool_tokens and evict_one(exclude=tid):
                            pass
                        if st["slot"] is None:
                            while slots.free == [] and evict_one():
                                pass
                            st["slot"] = slots.take()
                        if st["slot"] is None:      # no slot at all: requeue
                            pcall(policy.enqueue, item)
                            continue
                        step = st["task"]["steps"][st["step"]]
                        body = _build_request_body(st, step)
                        body["id_slot"] = st["slot"]
                        body["cache_prompt"] = True    # reuse only if the slot still holds the prefix
                        _emit_event(events, run_id, origin, "admit", st, ready=item.ready, resident=item.resident)
                        log_decision("admit", task=tid, step=item.step, reserve=item.prompt_total, hit=hit,
                                     queue=len(policy.queue))
                        running[tid] = RunInfo(item, item.prompt_total, 0, 0)
                        fut = pool.submit(_invoke, sender, url, body, timeout, origin)
                        inflight[fut] = (st, item, body, item.ready)
                if not inflight and not wake and policy.queue and not running:
                    dirty = True            # nothing in flight: force another selection pass
                time.sleep(poll_s)
    finally:
        events.close()
        reqs.close()
        taskfile.close()
        decfile.close()
        (out / "policy_overhead.json").write_text(json.dumps(dict(
            policy=policy.name, calls=pol_time[1], total_s=pol_time[0],
            us_per_call=1e6 * pol_time[0] / max(1, pol_time[1]))))
    return rows, time.perf_counter() - origin
