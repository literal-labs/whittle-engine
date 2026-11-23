#!/usr/bin/env python3
"""Prompt lookup (--lookup) is exact: tg_server's greedy replies are byte-identical with and without it.

Starts tg_server twice on the same model, without and with `--lookup 8`, at each MTP setting in
MTP_SETTINGS, sends the same greedy chat requests to both, and checks that:
  1. every reply's text is identical with and without lookup;
  2. lookup fired on the copy prompt (timings.draft_n_lookup > 0) and its counts add up: lookup's
     drafts are part of draft_n, its accepted drafts part of draft_n_accepted;
  3. without --lookup the lookup counts are all zero;
  4. a sampled request with lookup on completes with a non-empty reply;
  5. with thinking on (a thinking call, then the answer's call), the answer can draft from the
     thinking: lookup fires in the answer, and the reply is still identical without --lookup.

Usage: tg_lookup_test.py <tg_server> <model.whittlebin> [port]   (default port 8127)
Stdlib only. Exits non-zero on the first failure.
"""

import json
import subprocess
import sys
import time
import urllib.request

SERVER, MODEL = sys.argv[1], sys.argv[2]
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 8127
URL = f"http://127.0.0.1:{PORT}"
MTP_SETTINGS = (0, 2)

CODE = '''def summarise(rows):
    """Count the rows by kind and sum their sizes."""
    total = 0
    kinds = {}
    for row in rows:
        kind = row.get("kind", "unknown")
        kinds[kind] = kinds.get(kind, 0) + 1
        total += row.get("size", 0)
    return {"total": total, "kinds": kinds, "n": len(rows)}
'''
PROMPTS = {
    # Lookup's case: the answer copies most of the prompt, so 8-token matches abound.
    "copy": f"Rename the variable `total` to `size_sum` in this function. Reply with the whole function in a "
            f"Python code block and nothing else.\n\n```python\n{CODE}```",
    # Ordinary chat: few long matches, so MTP drafts most steps.
    "everyday": "Explain in four sentences why the sky is blue.",
}
# Thinking on: the answer repeats what the thinking wrote, which only the second call's context holds.
THINK = (f"In your thinking, write out this whole function with `total` renamed to `size_sum`. Then answer "
         f"with exactly that function in a Python code block and nothing else.\n\n```python\n{CODE}```")


def post(body):
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def ask(prompt, temperature=0.0, thinking=False):
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}], "max_tokens": 700 if thinking else 160,
            "temperature": temperature, "stream": False, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if thinking:
        body["thinking_budget"] = 400
    if temperature > 0:
        body.update({"top_p": 0.95, "top_k": 20, "seed": 7})
    r = post(body)
    msg = r["choices"][0]["message"]
    return (msg.get("reasoning_content") or "") + "\n---\n" + (msg["content"] or ""), r["timings"]


def serve(mtp, lookup):
    cmd = [SERVER, MODEL, "--port", str(PORT), "--ctx", "4096", "--mtp-greedy", str(mtp), "--mtp-sampled", str(mtp)]
    if lookup:
        cmd += ["--lookup", "8"]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            return p
        except OSError:
            if p.poll() is not None:
                sys.exit(f"FAIL: {' '.join(cmd)} exited with {p.returncode}")
            time.sleep(1)
    p.kill()
    sys.exit(f"FAIL: {' '.join(cmd)} did not come up")


def run(mtp, lookup):
    p = serve(mtp, lookup)
    try:
        out = {name: ask(text) for name, text in PROMPTS.items()}
        out["think"] = ask(THINK, thinking=True)
        sampled = ask(PROMPTS["copy"], temperature=1.0) if lookup else None
    finally:
        p.terminate()
        p.wait()
    return out, sampled


def main():
    for mtp in MTP_SETTINGS:
        base, _ = run(mtp, lookup=False)
        look, sampled = run(mtp, lookup=True)
        for name in [*PROMPTS, "think"]:
            (a, ta), (b, tb) = base[name], look[name]
            if a != b:
                sys.exit(f"FAIL mtp {mtp} {name}: replies differ with --lookup 8\n--- without\n{a}\n--- with\n{b}")
            if ta.get("draft_n_lookup", 0) or ta.get("draft_n_lookup_accepted", 0) or ta.get("lookup_steps", 0):
                sys.exit(f"FAIL mtp {mtp} {name}: lookup counts without --lookup: {ta}")
            if not (0 <= tb["draft_n_lookup_accepted"] <= tb["draft_n_lookup"] <= tb["draft_n"]
                    and tb["draft_n_lookup_accepted"] <= tb["draft_n_accepted"]):
                sys.exit(f"FAIL mtp {mtp} {name}: lookup counts don't add up: {tb}")
            if mtp == 0 and tb["draft_n"] != tb["draft_n_lookup"]:
                sys.exit(f"FAIL mtp 0 {name}: drafts other than lookup's at MTP 0: {tb}")
            print(f"ok   mtp {mtp} {name}: identical ({len(a)} chars); drafts {tb['draft_n_accepted']}/{tb['draft_n']}, "
                  f"lookup {tb['draft_n_lookup_accepted']}/{tb['draft_n_lookup']} in {tb['lookup_steps']} steps")
        if look["think"][1]["draft_n_lookup"] == 0:
            sys.exit(f"FAIL mtp {mtp}: lookup never fired with thinking on: {look['think'][1]}")
        if look["copy"][1]["draft_n_lookup"] == 0:
            sys.exit(f"FAIL mtp {mtp}: lookup never fired on the copy prompt: {look['copy'][1]}")
        if not sampled[0].strip():
            sys.exit(f"FAIL mtp {mtp}: empty sampled reply with --lookup 8")
        print(f"ok   mtp {mtp} sampled with lookup: {len(sampled[0])} chars, "
              f"lookup {sampled[1]['draft_n_lookup_accepted']}/{sampled[1]['draft_n_lookup']}")
    print("PASS")


if __name__ == "__main__":
    main()
