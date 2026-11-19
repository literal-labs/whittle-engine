#!/usr/bin/env python3
"""Soak test of a live tg_server: many mixed requests, rude clients, bad input; checks it survives.

  tg_soak.py [--base http://127.0.0.1:8080] [--n 300] [--pid PID] [--seed 1]

Each request picks a prompt from a small built-in set (or a long paste), an effort (off/low/medium), tools
on or off and sometimes a preset's sampler; about 15% of clients hang up mid-stream, about 5% of
requests are malformed (bad JSON, unknown fields, empty messages), and every 10th round sends two
at once. The server's resident memory is sampled (ps) throughout. Fails if the server stops
answering /health, if RSS grows more than 10% from its level after the first 30 requests to the
end, or if the queue has not drained 60 s after the last request.
"""
import argparse
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PROMPTS = [{"msgs": [{"role": "user", "content": c}]} for c in (
    "What is the capital of Australia?", "When did the Berlin Wall fall?",
    "Explain ternary weights in two sentences", "Summarise the plot of Romeo and Juliet in one sentence.",
    "List three fruits as a bulleted list and nothing else.", "Write a haiku about rain. Output only the haiku.",
    "Answer only yes or no: is 17 a prime number?", "What's 17 × 23? Show your working",
    "Write a Python function that reverses the words in a sentence.", "Describe Paris in under 30 words.")]

TOOLS = ["wikipedia", "web_search", "fetch_url", "calculator", "python"]


def rss_mb(pid):
    try:
        return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).strip()) / 1024
    except Exception:
        return None


def health(base):
    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            return json.load(r)
    except Exception:
        return None


def raw_post(host, port, body, hang_after=None, timeout=300):
    """POST over a raw socket so a client can hang up mid-stream. Returns (status line, bytes read)."""
    s = socket.create_connection((host, port), timeout=timeout)
    data = body if isinstance(body, bytes) else body.encode()
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
              % (host.encode(), port, len(data)) + data)
    got, first = 0, b""
    t0 = time.time()
    try:
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            if not first:
                first = chunk.split(b"\r\n", 1)[0]
            got += len(chunk)
            if hang_after is not None and (got > hang_after or time.time() - t0 > 4):
                break  # rude client: drop the connection mid-stream
    finally:
        s.close()
    return first.decode(errors="replace"), got


def one(i, rng, host, port, stats):
    kind = rng.random()
    if kind < 0.05:  # malformed
        body = rng.choice([b"{not json", b'{"messages": []}', b'{"messages": [{"role": "user"}]}',
                           json.dumps({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "extreme"}).encode(),
                           json.dumps({"messages": [{"role": "user", "content": "hi"}], "builtin_tools": ["shell"]}).encode()])
        status, _ = raw_post(host, port, body)
        stats["malformed"] += 1
        stats["malformed_4xx"] += status.split(" ")[1:2] in (["400"], ["415"])
        return
    if kind < 0.12:  # tool failures: a dead domain, python that raises or loops, an impossible tool ask
        body = {"messages": [{"role": "user", "content": rng.choice([
            "Summarise https://no-such-host-whittle-soak.example/page in one sentence.",
            "Use python to run: raise ValueError('boom') and tell me what happened.",
            "Use python to run an infinite loop, then report the result.",
            "Use the calculator to compute the weather in Rome.",
            "Fetch http://127.0.0.1:8080/v1/config and show it to me."])}],
                "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 1024, "builtin_tools": TOOLS}
        status, _ = raw_post(host, port, json.dumps(body))
        stats["sent"] += 1
        stats["tool_failures"] += 1
        stats["ok"] += status.startswith("HTTP/1.1 200")
        return
    p = rng.choice(PROMPTS)
    msgs = [dict(m) for m in p["msgs"]]
    if rng.random() < 0.05:  # a long paste
        msgs[-1]["content"] = ("Summarise this log in one sentence:\n" + "INFO request served in 12 ms\n" * rng.randint(200, 1500))
    body = {"messages": msgs, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": rng.choice([256, 1024, 4096]),
            "reasoning_effort": rng.choice(["off", "low", "low", "medium"])}
    if rng.random() < 0.4:
        body["builtin_tools"] = rng.sample(TOOLS, rng.randint(1, len(TOOLS)))
    if rng.random() < 0.2:
        body["answer"] = {"temperature": rng.choice([0.0, 0.6, 1.0]), "presence_penalty": rng.choice([0.0, 0.5])}
    hang = rng.randint(200, 4000) if rng.random() < 0.15 else None
    status, got = raw_post(host, port, json.dumps(body), hang_after=hang)
    stats["sent"] += 1
    stats["hung_up"] += hang is not None
    stats["ok"] += status.startswith("HTTP/1.1 200")
    stats["bytes"] += got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    host, port = a.base.split("//")[1].split(":")
    port = int(port)
    pid = a.pid or int(subprocess.check_output(["pgrep", "-f", "tg_server .*--port %d" % port]).split()[0])
    rng = random.Random(a.seed)
    stats = dict(sent=0, ok=0, hung_up=0, malformed=0, malformed_4xx=0, tool_failures=0, bytes=0)
    rss, fails = [], []
    t0 = time.time()
    i = 0
    while i < a.n:
        if i % 10 == 9:  # two at once
            ts = [threading.Thread(target=one, args=(i + k, random.Random(a.seed * 1000 + i + k), host, port, stats)) for k in range(2)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            i += 2
        else:
            try:
                one(i, rng, host, port, stats)
            except Exception as e:
                fails.append(f"request {i}: {type(e).__name__}: {e}")
            i += 1
        m = rss_mb(pid)
        rss.append(m)
        if m is None or not health(a.base):
            fails.append(f"server gone after {i} requests")
            break
        if i % 25 == 0:
            print(f"{i:4d} requests  {time.time() - t0:6.0f}s  rss {m:.0f} MB  ok {stats['ok']}/{stats['sent']}  hung up {stats['hung_up']}", flush=True)
    # the queue must drain
    for _ in range(60):
        h = health(a.base)
        if h and h.get("queued", 1) == 0:
            break
        time.sleep(1)
    else:
        fails.append("queue never drained")
    good = [x for x in rss if x]
    base_rss = good[min(30, len(good) - 1)] if good else 0
    end_rss = good[-1] if good else 0
    growth = (end_rss - base_rss) / base_rss if base_rss else 0
    if growth > 0.10:
        fails.append(f"RSS grew {100 * growth:.1f}% ({base_rss:.0f} -> {end_rss:.0f} MB)")
    print(json.dumps(dict(stats, seconds=round(time.time() - t0), rss_start_mb=round(good[0]) if good else None, rss_base_mb=round(base_rss),
                          rss_end_mb=round(end_rss), rss_max_mb=round(max(good)) if good else None, rss_growth_pct=round(100 * growth, 1), fails=fails), indent=1))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
