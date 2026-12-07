"""Supplement to probe_kv_exhaustion.py: verify id_slot + cache_prompt prefix reuse.

The stock probe checks exhaustion, idle-slot state and erase, but does not send a
second request on the same slot. This script does, and reports:

  * cached_tokens / timings.cache_n on the second request (direct evidence of reuse)
  * slot KV state (n_prompt_tokens_cache) right after a request and after erase
  * a control request with the same text on a fresh slot (no prefix to reuse)

Usage: python scripts/probe_prefix_reuse.py --url http://127.0.0.1:9931
"""
import argparse
import json
import time

import requests


def chat(base, slot, content, max_tokens=8):
    body = dict(messages=[dict(role="user", content=content)],
                max_tokens=max_tokens, id_slot=slot, cache_prompt=True, temperature=0)
    t0 = time.time()
    r = requests.post(base + "/v1/chat/completions", json=body, timeout=600)
    wall = time.time() - t0
    d = r.json()
    return dict(status=r.status_code, wall_s=round(wall, 2),
                usage=d.get("usage"), timings=d.get("timings"),
                content=(d.get("choices") or [{}])[0].get("message", {}).get("content"))


def slots(base):
    r = requests.get(base + "/slots", timeout=10)
    if r.status_code != 200:
        return dict(status=r.status_code, text=r.text[:200])
    return [dict(id=s.get("id"),
                 n_prompt_tokens=s.get("n_prompt_tokens"),
                 n_prompt_tokens_processed=s.get("n_prompt_tokens_processed"),
                 n_prompt_tokens_cache=s.get("n_prompt_tokens_cache"),
                 is_processing=s.get("is_processing"))
            for s in r.json()]


def brief(out, tag):
    u = out.get("usage") or {}
    t = out.get("timings") or {}
    det = u.get("prompt_tokens_details") or {}
    print(json.dumps(dict(tag=tag, status=out.get("status"), wall_s=out.get("wall_s"),
                          prompt_tokens=u.get("prompt_tokens"), cached_tokens=det.get("cached_tokens"),
                          cache_n=t.get("cache_n"), prompt_ms=t.get("prompt_ms"),
                          prompt_tps=t.get("prompt_per_second"), content=out.get("content"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:9931")
    ap.add_argument("--words", type=int, default=180, help="words in step-1 prompt (~600 tokens)")
    ap.add_argument("--offset", type=int, default=0, help="word index offset, for a unique prefix per run")
    ap.add_argument("--slot", type=int, default=0, help="slot used for the two-step sequence")
    ap.add_argument("--control-slot", type=int, default=7, help="fresh slot for the control request")
    a = ap.parse_args()
    base = a.url
    prefix = " ".join(f"w{j + a.offset}" for j in range(a.words))
    step1 = prefix + " Say OK."
    step2 = prefix + " Say OK again."

    print("== GET /slots at start")
    print(json.dumps(slots(base)))

    s1 = chat(base, a.slot, step1)
    brief(s1, f"step1 slot{a.slot} fresh")
    st1 = slots(base)
    print("== slot state right after step1")
    print(json.dumps([s for s in st1 if s["id"] in (a.slot, a.control_slot)] if isinstance(st1, list) else st1))

    s2 = chat(base, a.slot, step2)
    brief(s2, f"step2 slot{a.slot} same prefix")
    st2 = slots(base)
    print("== slot state right after step2")
    print(json.dumps([s for s in st2 if s["id"] in (a.slot, a.control_slot)] if isinstance(st2, list) else st2))

    s3 = chat(base, a.control_slot, step2)
    brief(s3, f"control slot{a.control_slot} same text no prefix")

    r = requests.post(base + f"/slots/{a.slot}?action=erase", timeout=10)
    print(f"== erase slot{a.slot}", r.status_code, r.text[:200])
    ste = slots(base)
    print("== slot state after erase")
    print(json.dumps([s for s in ste if s["id"] in (a.slot, a.control_slot)] if isinstance(ste, list) else ste))


if __name__ == "__main__":
    main()
