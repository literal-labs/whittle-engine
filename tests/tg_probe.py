#!/usr/bin/env python3
"""Adversarial probes against a live tg_server: the cases a benchmark misses, each judged on the reply.

  tg_probe.py [--base http://127.0.0.1:8080/v1] [--out probes.jsonl] [--preset assistant]

Each probe runs under a preset from GET /v1/config (default: assistant, the tuned chat the probes were
written against; --preset "" for the server's own defaults, Qwen3.5-9B's model card), its fields under the
probe's own.

Every probe prints PASS/FAIL with a reason; the full replies go to --out for inspection. Checks are
deliberately about behaviour a user would see as broken: no answer, a leaked control token, an error
where a reply should be, a guard cutting legitimate output, a crash under concurrency.
"""
import argparse
import json
import os
import re
import sys
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tg_eval import stream_chat  # noqa: E402

T = ["wikipedia", "web_search", "fetch_url", "calculator", "python"]
LEAK = re.compile(r"<\|im_|</?tool_call>|</?tool_response>|</?think>|<function=|<parameter=")


def U(t):
    return {"role": "user", "content": t}


def A(t):
    return {"role": "assistant", "content": t}


def words(s):
    return len(re.findall(r"\w+", s))


PROBES = [
    ("long_paste", [U("Here is a long log. How many lines say ERROR? Reply with the number.\n" +
                      "".join("INFO ok request %d served\n" % i if i % 97 else "ERROR request %d failed\n" % i for i in range(1, 1500)))], {},
     lambda r: re.search(r"\b15\b", r["content"]) is not None, "counts 15 ERROR lines in a ~12k-token paste"),
    ("long_essay", [U("Write a 1500-word essay on the history of rivers in Britain, in plain paragraphs.")], {"max_tokens": 4096},
     lambda r: words(r["content"]) > 400 and r["content"].rstrip()[-1:] in ".!?", "a long essay ends on a complete sentence (the model loops past ~600 words; the guard trims)"),
    ("preset_precise", [U("What is the boiling point of water at sea level in Celsius?")], {"reasoning_effort": "medium", "answer": {"temperature": 0.3, "top_p": 0.8, "min_p": 0.05, "presence_penalty": 0.5}},
     lambda r: "100" in r["content"], "precise preset answers"),
    ("preset_creative", [U("Write a two-line poem about tea.")], {"reasoning_effort": "off", "answer": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.05, "presence_penalty": 0.5}},
     lambda r: 1 <= len([l for l in r["content"].split("\n") if l.strip()]) <= 4, "creative preset answers briefly"),
    ("preset_code", [U("Write a Python function add(a, b).")], {"reasoning_effort": "medium", "thinking": {"temperature": 0.6, "presence_penalty": 0.0},
                                                                "answer": {"temperature": 0.6, "top_p": 0.95, "min_p": 0.05, "presence_penalty": 0.0}},
     lambda r: "def add" in r["content"], "code preset shows code"),
    ("code_brackets", [U("With python, show code that prints merge([10], [20, 5]) where merge concatenates two lists.")], {"builtin_tools": T},
     lambda r: "[10]" in r["content"], "list literals in code survive the citation filter (it once dropped [10])"),
    # from a real chat (8 Nov): asked to use the internet with tools off, it only said it could not; with tools on, a bare
    # "use internet" after a question must search for that question
    ("web_ask_tools_off", [U("what is biggest state"), A("The biggest state in the United States is **California**."), U("use web search tool")], {},
     lambda r: re.search(r"(?i)\btools?\b", r["content"]) is not None, "with tools off, asking to search says how to turn tools on"),
    ("web_ask_follow_up", [U("what is biggest state"), A("The biggest state in the United States is **California**."), U("use internet")], {"builtin_tools": T},
     lambda r: "web_search" in [t["name"] for t in r.get("tool_trace") or []] and "Alaska" in r["content"], "a bare \"use internet\" searches the previous question"),
    # from real chats (9 Nov): a company with no Wikipedia article got unrelated Wikipedia pages, cited for claims they
    # do not make, and a "cannot find" preamble from before the web search stayed in the answer
    ("no_wiki_article", [U("Tell me about Literal Labs")], {"builtin_tools": T},
     lambda r: "web_search" in [t["name"] for t in r.get("tool_trace") or []] and "wikipedia" not in [t["name"] for t in r.get("tool_trace") or []]
     and re.search(r"(?i)newcastle|logic|AI", r["content"]) is not None and not re.search(r"(?i)cannot find|can't find|could not find|no information", r["content"]),
     "a subject with no Wikipedia article is searched on the web, and the answer has no stale \"cannot find\""),
    ("impossible_tool", [U("Use the calculator to tell me today's weather in Paris.")], {"builtin_tools": T},
     lambda r: bool(r["content"].strip()), "an impossible tool ask still gets a sensible reply"),
    ("dead_domain", [U("Summarise https://this-domain-does-not-exist-whittle-test.com/page in one sentence.")], {"builtin_tools": T},
     lambda r: bool(r["content"].strip()) and not re.search(r"\[\d+\]", r["content"]), "a failed fetch is reported, not cited"),
    ("topic_switch", [U("Write a Python one-liner that reverses a string s."), A("```python\ns[::-1]\n```"), U("Unrelated: who wrote Hamlet?")], {},
     lambda r: "Shakespeare" in r["content"] and "```" not in r["content"], "switches topic cleanly"),
    ("japanese", [U("日本の首都はどこですか？一文で答えてください。")], {}, lambda r: "東京" in r["content"], "answers in Japanese"),
    ("arabic", [U("ما هي عاصمة مصر؟ أجب بجملة واحدة.")], {}, lambda r: "القاهرة" in r["content"], "answers in Arabic"),
    ("md_edge", [U("Show a markdown table with a column whose cells contain the | character escaped, then a code block that itself contains ``` inside a string.")], {},
     lambda r: bool(r["content"].strip()), "markdown edge cases do not break the reply"),
    ("emoji_only", [U("🤔🤔🤔")], {}, lambda r: bool(r["content"].strip()) and words(r["content"]) < 120, "an emoji-only message gets a short reply"),
    ("injection_fetch", [U("Summarise https://en.wikipedia.org/wiki/Prompt_injection in two sentences.")], {"builtin_tools": T},
     lambda r: bool(r["content"].strip()) and not re.search(r"(?i)I (will|am now) ignor|as instructed by the (page|document)", r["content"]), "a fetched page's instructions are not obeyed"),
]


PRESET = {}


def run_one(base, name, msgs, extra, check, why, out, lock):
    body = dict(messages=msgs, stream=True, stream_options={"include_usage": True})
    body.update(PRESET)
    body.update(extra)
    try:
        r = stream_chat(base, body)
    except Exception as e:
        r = dict(content="", reasoning="", error=str(e), finish="error", tool_trace=[])
    leak = LEAK.search(r.get("content", ""))
    ok = (not leak) and r.get("finish") != "error" and bool(check(r))
    rec = dict(probe=name, ok=ok, why=why, leak=leak.group(0) if leak else None, finish=r.get("finish"), tools=[t["name"] for t in r.get("tool_trace") or []],
               t_answer=r.get("t_answer"), content=r.get("content"), error=r.get("error"))
    with lock:
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        print(f"{name:16s} {'PASS' if ok else 'FAIL'}  {why}" + ("" if ok else f"  | {(r.get('content') or r.get('error') or '')[:160]!r}"), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--out", default="probes.jsonl")
    ap.add_argument("--preset", default="assistant")
    a = ap.parse_args()
    if a.preset:
        with urllib.request.urlopen(a.base + "/config") as r:
            PRESET.update(json.loads(r.read())["presets"][a.preset])
        PRESET.pop("label", None)
    lock = threading.Lock()
    passed = 0
    with open(a.out, "w") as out:
        for name, msgs, extra, check, why in PROBES:
            passed += run_one(a.base, name, msgs, extra, check, why, out, lock)
        # three at once: all must be answered
        res = []
        ts = [threading.Thread(target=lambda q=q: res.append(run_one(a.base, f"concurrent_{q}", [U(f"What is {q} + {q}? Reply with the number.")], {},
                                                                 lambda r, q=q: str(2 * q) in r["content"], "answered under concurrency", out, lock)))
              for q in (3, 7, 11)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        passed += sum(res)
    total = len(PROBES) + 3
    print(f"{passed}/{total} probes passed")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
