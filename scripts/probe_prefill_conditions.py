"""Diagnose why prefill is ~129 tok/s in the idle probe but ~19-26 tok/s inside the workload runs.

Same machine, same model, same ~1100-token prompt, but different *request conditions*. This script sends the
identical prompt on a fresh (erased) slot while switching on, one at a time, what the workload runner adds:

  plain            nothing extra (what probe_prefix_reuse.py did)
  json_schema      response_format = json_schema (workload: every step)
  thinking_kwargs  chat_template_kwargs.enable_thinking + reasoning_budget_tokens=512 (workload: first steps)
  workload_body    json_schema + thinking kwargs (the full workload request body, non-streaming)
  streaming        stream=true, TTFT = time to first SSE chunk (what the runner measures as ``ttft``)
  decode_running   plain request while another slot is generating (a K>=2 runner always has this)

Prints one row per condition: median prompt processing speed (tok/s) from the server's own ``timings``
(or TTFT-based for ``streaming``). The condition whose row drops to ~20 tok/s is the cause. Takes ~5-10 minutes.

    python scripts/probe_prefill_conditions.py --url http://127.0.0.1:9931 --repeats 2
"""
import argparse
import json
import statistics
import threading
import time

import requests

SCHEMA = {"type": "json_schema", "json_schema": {"name": "calculation", "schema": {
    "type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"], "additionalProperties": False}}}
THINK = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget_tokens": 512}


def prompt_text(n_records, salt):
    return "".join(f"Record {i}: value {(i * 37 + salt) % 900 + 100}.\n" for i in range(n_records)) + \
        "What is the value in Record 3? Return a JSON object with the result in the answer field."


def post_json(base, body, timeout=900):
    r = requests.post(base + "/v1/chat/completions", json=body, timeout=timeout)
    d = r.json()
    t = d.get("timings") or {}
    u = d.get("usage") or {}
    return dict(status=r.status_code, prompt_tokens=u.get("prompt_tokens"), prompt_ms=t.get("prompt_ms"),
                cache_n=t.get("cache_n"))


def stream_ttft(base, body, timeout=900):
    t0 = time.time()
    with requests.post(base + "/v1/chat/completions", json=dict(body, stream=True), stream=True, timeout=timeout) as r:
        for line in r.iter_lines():
            if line.startswith(b"data:") and b"[DONE]" not in line:
                return dict(status=r.status_code, ttft_s=time.time() - t0)
    return dict(status=0, ttft_s=None)


def erase(base, slot):
    requests.post(f"{base}/slots/{slot}?action=erase", timeout=300)


CONDITIONS = {
    "plain": {},
    "json_schema": dict(response_format=SCHEMA),
    "thinking_kwargs": dict(THINK),
    "workload_body": dict(response_format=SCHEMA, **THINK),
}


def run(base, n_records=130, repeats=2, slot=2, bg_slot=9, post=post_json, stream=stream_ttft, erase_fn=erase,
        bg_start=None):
    rows = []
    salt = 0

    def body(extra, max_tokens=8):
        nonlocal salt
        salt += 1                                     # unique prefix every time: no accidental cache hit
        return dict(messages=[dict(role="user", content=prompt_text(n_records, salt))], max_tokens=max_tokens,
                    id_slot=slot, cache_prompt=True, temperature=0, **extra)

    def record(name, kind, vals, tokens):
        v = [x for x in vals if x]
        rows.append(dict(condition=name, kind=kind, n=len(v), prompt_tokens=tokens,
                         median_tok_per_s=statistics.median(v) if v else None,
                         min_tok_per_s=min(v) if v else None, max_tok_per_s=max(v) if v else None))

    for name, extra in CONDITIONS.items():
        vals, tok = [], None
        for _ in range(repeats):
            erase_fn(base, slot)
            r = post(base, body(extra))
            tok = r["prompt_tokens"]
            vals.append(tok / (r["prompt_ms"] / 1000) if r.get("prompt_ms") else None)
        record(name, "server timings", vals, tok)
    vals, tok = [], None
    for _ in range(repeats):
        erase_fn(base, slot)
        b = body({})
        r = stream(base, b)
        if tok is None:
            tok = post(base, dict(b, max_tokens=1))["prompt_tokens"]    # token count of the same prompt (cache hit is fine)
        vals.append(tok / r["ttft_s"] if r.get("ttft_s") else None)
    record("streaming", "TTFT-based", vals, tok)
    vals, tok = [], None
    for _ in range(repeats):
        erase_fn(base, slot)
        stop = threading.Event()
        starter = bg_start or (lambda: post(base, dict(messages=[dict(role="user", content="Count from 1 to 200.")],
                                                      max_tokens=200, id_slot=bg_slot, temperature=0)))
        th = threading.Thread(target=starter, daemon=True)
        th.start()
        time.sleep(1.5)                               # let the background request reach decoding
        r = post(base, body({}))
        tok = r["prompt_tokens"]
        vals.append(tok / (r["prompt_ms"] / 1000) if r.get("prompt_ms") else None)
        th.join(timeout=600)
    record("decode_running", "server timings", vals, tok)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9931")
    ap.add_argument("--records", type=int, default=130, help="130 records ~ 1100 tokens")
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    rows = run(a.url, a.records, a.repeats)
    base = next(r["median_tok_per_s"] for r in rows if r["condition"] == "plain")
    print(f"{'condition':18s} {'basis':15s} {'tokens':>6s} {'median tok/s':>13s} {'vs plain':>9s}")
    for r in rows:
        m = r["median_tok_per_s"]
        print(f"{r['condition']:18s} {r['kind']:15s} {r['prompt_tokens']!s:>6s} {m if m is None else round(m, 1)!s:>13s} "
              f"{'' if m is None or not base else f'{m / base:.2f}x':>9s}")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
