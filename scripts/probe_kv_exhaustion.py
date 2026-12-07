"""Phase 2 step 0: what does THIS llama-server build do when the shared KV pool is exhausted?

The simulator assumes: an allocation that does not fit makes that request fail (no
preemption, no automatic eviction of idle slots). Verify before trusting any result:

    1. start the server with phase2-cpu.yml but a deliberately tiny -c (e.g. 2048)
    2. python scripts/probe_kv_exhaustion.py --url http://127.0.0.1:9931 --n 6 --prompt-tokens 600

Reports HTTP status / error text per request, whether idle slots that hold KV (after a
cache_prompt request) are reclaimed automatically, and whether POST /slots/<id>?action=erase works.
"""
import argparse
import concurrent.futures as cf
import json

import requests


def one(base, i, n_tok, max_tokens, slot):
    text = " ".join(f"w{j}" for j in range(n_tok))
    body = dict(messages=[dict(role="user", content=text + " Say OK.")], max_tokens=max_tokens, id_slot=slot,
                cache_prompt=True, temperature=0)
    try:
        r = requests.post(base + "/v1/chat/completions", json=body, timeout=600)
        return dict(i=i, status=r.status_code, body=r.text[:200])
    except Exception as e:
        return dict(i=i, status="exception", body=repr(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9931")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--prompt-tokens", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    print("== concurrent requests that together exceed the pool")
    with cf.ThreadPoolExecutor(a.n) as ex:
        for r in ex.map(lambda i: one(a.url, i, a.prompt_tokens, a.max_tokens, i), range(a.n)):
            print(json.dumps(r))
    print("== idle slots still hold KV? (sequential, distinct slots, then one more large request)")
    for i in range(a.n):
        print(json.dumps(one(a.url, 100 + i, a.prompt_tokens, 8, i)))
    print(json.dumps(one(a.url, 200, a.prompt_tokens, 8, a.n)))
    print("== erase primitive")
    r = requests.post(f"{a.url}/slots/0?action=erase", timeout=10)
    print(r.status_code, r.text[:200])
    try:
        print(requests.get(a.url + "/slots", timeout=10).text[:400])
    except Exception as e:
        print("GET /slots unavailable:", e)


if __name__ == "__main__":
    main()
