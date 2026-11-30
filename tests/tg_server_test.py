#!/usr/bin/env python3
"""End-to-end checks of tg_server against a running instance.

1. The native chat template equals HF's apply_chat_template on the model's own
   chat_template.jinja, text and token ids, over a spread of conversations.
2. The defaults are Qwen3.5-9B's model card's sampling at the medium effort: GET /v1/config says so, and a
   request with no sampler or thinking fields runs with thinking on at medium's budget, the card's thinking
   sampler for both phases and no system prompt; thinking off runs the card's non-thinking sampler;
   request fields override; "auto" is refused.
3. A stock OpenAI client (``openai`` with base_url) completes chat (streaming and not), plain
   completions (streaming and not), honours stop strings and max_tokens, and gets tool calls back.

Usage: tg_server_test.py <tokenizer dir> [base_url]   (default http://127.0.0.1:8080/v1)

The tokenizer dir is any folder with the model's tokenizer.json, tokenizer_config.json and
chat_template.jinja: the whittle-9b-mlx folder (see Model files in the README) has them. Needs
`pip install openai transformers jinja2` (transformers 5 no longer brings in jinja2).
"""

import json
import sys
import urllib.error
import urllib.request

from openai import OpenAI
from transformers import AutoTokenizer

TOKENIZER = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8080/v1"

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

CONVERSATIONS = [
    {"messages": [{"role": "user", "content": "Hello!"}]},
    {"messages": [{"role": "system", "content": "  You are terse.  "}, {"role": "user", "content": "Hi"}]},
    {"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False},
    {"messages": [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "<think>\nadd them\n</think>\n\n4"},
        {"role": "user", "content": "And 3+3?"},
    ]},
    {"messages": [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}}]},
        {"role": "tool", "content": "{\"temp\": 18}"},
        {"role": "tool", "content": "{\"sky\": \"clear\"}"},
    ], "tools": [WEATHER]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}]}]},
    {"messages": [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
    ], "add_generation_prompt": False},
    {"messages": [{"role": "user", "content": "Use a tool if useful: what's the weather in Oslo?"}], "tools": [WEATHER]},
]


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


CARD_THINK = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}
CARD_NO_THINK = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0}


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.loads(r.read())


def close(a, b):
    return a is not None and all(abs(a[k] - v) < 1e-6 for k, v in b.items())


EFFORTS = {"off": 0, "low": 8192, "medium": 47104, "high": 79872, "max": -1}


def check_defaults():
    """The model card's sampling and thinking at the medium effort by default (config and what a bare
    request ran with); fields override; "auto" is not an effort."""
    ok = {}
    c = get("/config")
    ok["config"] = (c.get("reasoning_effort") == "medium" and c.get("efforts") == EFFORTS and c.get("max_tokens") is None
                    and c.get("answer_reserve") == 2048 and c.get("system_prompt") == ""
                    and close(c.get("thinking"), CARD_THINK) and close(c.get("answer"), CARD_THINK)
                    and close(c.get("non_thinking"), CARD_NO_THINK) and list(c.get("presets", {}))[:1] == ["card"]
                    and c["presets"]["card"].get("reasoning_effort") == "medium"
                    and c["presets"]["assistant"].get("reasoning_effort") == "medium" and "auto_efforts" not in c
                    and "Whittle" in c["presets"]["assistant"].get("system_prompt", ""))
    print(f"  /v1/config: reasoning_effort={c.get('reasoning_effort')!r} efforts={c.get('efforts')} system_prompt={c.get('system_prompt')!r} "
          f"answer={c.get('answer')} non_thinking={c.get('non_thinking')} presets={list(c.get('presets', {}))}")
    hi = [{"role": "user", "content": "Say hi."}]
    bare = post("/chat/completions", {"messages": hi, "max_tokens": 48, "seed": 1})
    t = bare["timings"]
    print(f"  bare request: effort={t.get('effort')} budget={t.get('thinking_budget')} thinking={t.get('sampler_thinking')} "
          f"answer={t.get('sampler_answer')}")
    ok["bare"] = (t.get("effort") == "medium" and t.get("thinking_budget") == EFFORTS["medium"]
                  and close(t.get("sampler_thinking"), CARD_THINK) and close(t.get("sampler_answer"), CARD_THINK))
    # no max_tokens: the reply's cap is the effort's tier (budget + 2,048), cut only by the context
    t = post("/chat/completions", {"messages": hi, "seed": 1})["timings"]
    want = min(EFFORTS["medium"] + 2048, c["ctx"] - t.get("prompt_n", 0) - 8)
    print(f"  no max_tokens: cap {t.get('max_tokens')} (want {want})")
    ok["cap"] = t.get("max_tokens") == want
    try:
        post("/chat/completions", {"messages": hi, "max_tokens": 8, "reasoning_effort": "auto"})
        ok["no_auto"] = False
    except urllib.error.HTTPError as e:
        ok["no_auto"] = e.code == 400
    # no system prompt added: the bare request's prompt is exactly its own message, rendered with thinking on
    n_own = len(post("/render", {"messages": hi})["tokens"])
    ok["no_system"] = bare["usage"]["prompt_tokens"] == n_own
    print(f"  bare request prompt: {bare['usage']['prompt_tokens']} tokens, its message alone {n_own}")
    t = post("/chat/completions", {"messages": hi, "max_tokens": 16, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}})["timings"]
    print(f"  thinking off: effort={t.get('effort')} answer={t.get('sampler_answer')}")
    ok["no_think"] = "sampler_thinking" not in t and close(t.get("sampler_answer"), CARD_NO_THINK)
    t = post("/chat/completions", {"messages": hi, "max_tokens": 16, "seed": 1, "reasoning_effort": "off", "temperature": 0.2,
                                   "answer": {"min_p": 0.05}})["timings"]
    ok["override"] = t.get("effort") == "off" and close(t.get("sampler_answer"), dict(CARD_NO_THINK, temperature=0.2, min_p=0.05))
    t = post("/chat/completions", {"messages": hi, "max_tokens": 16, "seed": 1, "reasoning_effort": "low",
                                   "thinking": {"temperature": 0.6}})["timings"]
    ok["override_think"] = (t.get("effort") == "low" and t.get("thinking_budget") == EFFORTS["low"]
                            and close(t.get("sampler_thinking"), dict(CARD_THINK, temperature=0.6)) and close(t.get("sampler_answer"), CARD_THINK))
    for k, v in ok.items():
        print(f"  defaults {k}: {'ok' if v else 'FAIL'}")
    return all(ok.values())


def check_template(tok):
    ok = 0
    for i, conv in enumerate(CONVERSATIONS):
        msgs = conv["messages"]
        agp = conv.get("add_generation_prompt", True)
        think = conv.get("enable_thinking", True)
        hf = tok.apply_chat_template(msgs, tools=conv.get("tools"), tokenize=False, add_generation_prompt=agp,
                                     enable_thinking=think)
        body = {"messages": msgs, "add_generation_prompt": agp, "chat_template_kwargs": {"enable_thinking": think}}
        if conv.get("tools"):
            body["tools"] = conv["tools"]
        ours = post("/render", body)
        same_text = ours["prompt"] == hf
        same_ids = ours["tokens"] == tok(hf, add_special_tokens=False)["input_ids"]
        print(f"  template {i}: text {'==' if same_text else '!='} HF, tokens {'==' if same_ids else '!='} HF")
        if not same_text:
            import difflib
            for line in difflib.unified_diff(hf.splitlines(), ours["prompt"].splitlines(), "hf", "tg", lineterm=""):
                print("    " + line)
        ok += same_text and same_ids
    return ok == len(CONVERSATIONS)


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    results = {}
    print("chat template vs HF apply_chat_template:")
    results["template"] = check_template(tok)
    print("defaults (Qwen3.5-9B's model card):")
    results["defaults"] = check_defaults()

    client = OpenAI(base_url=BASE, api_key="none")
    model = client.models.list().data[0].id
    print(f"model: {model}")

    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is the capital of France? Answer in one word."}],
                                       max_tokens=400, temperature=0, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    print(f"chat (no stream, no thinking): {r.choices[0].message.content!r} finish={r.choices[0].finish_reason} usage={r.usage}")
    results["chat"] = "paris" in (r.choices[0].message.content or "").lower() and r.usage.completion_tokens > 0

    # thinking at a named effort
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is 17 * 3? Reply with the number only."}],
                                       max_tokens=3000, temperature=0, extra_body={"reasoning_effort": "low"})
    rc = getattr(r.choices[0].message, "reasoning_content", None) or (r.choices[0].message.model_extra or {}).get("reasoning_content")
    print(f"chat (thinking): content={r.choices[0].message.content!r} reasoning={(rc or '')[:80]!r}... finish={r.choices[0].finish_reason}")
    results["thinking"] = "51" in (r.choices[0].message.content or "") and bool(rc)

    # the default effort (medium): it thinks, and answers
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is 17 * 3? Reply with the number only."}],
                                       max_tokens=3000, temperature=0)
    rc = getattr(r.choices[0].message, "reasoning_content", None) or (r.choices[0].message.model_extra or {}).get("reasoning_content")
    print(f"chat (default effort): content={r.choices[0].message.content!r} finish={r.choices[0].finish_reason}")
    results["default_effort"] = "51" in (r.choices[0].message.content or "") and bool(rc)

    chunks, content, reasoning, usage = 0, "", "", None
    for ch in client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Count from 1 to 5, comma separated."}],
                                             max_tokens=300, temperature=0, stream=True, stream_options={"include_usage": True},
                                             extra_body={"chat_template_kwargs": {"enable_thinking": False}}):
        chunks += 1
        if ch.usage:
            usage = ch.usage
        if ch.choices:
            d = ch.choices[0].delta
            content += d.content or ""
            reasoning += (d.model_extra or {}).get("reasoning_content") or ""
    print(f"chat (stream): {chunks} chunks, content={content!r}, usage={usage}")
    results["chat_stream"] = "1, 2, 3, 4, 5" in content and usage is not None and chunks > 3

    r = client.completions.create(model=model, prompt="The capital of France is", max_tokens=8, temperature=0)
    print(f"completion: {r.choices[0].text!r} finish={r.choices[0].finish_reason} usage={r.usage}")
    results["completion"] = "Paris" in r.choices[0].text and r.choices[0].finish_reason == "length"

    text = ""
    for ch in client.completions.create(model=model, prompt="The capital of France is", max_tokens=8, temperature=0, stream=True):
        text += ch.choices[0].text if ch.choices else ""
    print(f"completion (stream): {text!r}")
    results["completion_stream"] = text == r.choices[0].text

    r = client.completions.create(model=model, prompt="Count: 1, 2, 3,", max_tokens=32, temperature=0, stop=[" 6"])
    print(f"stop string: {r.choices[0].text!r} finish={r.choices[0].finish_reason}")
    results["stop"] = r.choices[0].finish_reason == "stop" and " 6" not in r.choices[0].text and "5" in r.choices[0].text

    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "What's the weather like in Oslo right now?"}],
                                       tools=[WEATHER], max_tokens=3000, temperature=0)
    tc = r.choices[0].message.tool_calls
    print(f"tools: finish={r.choices[0].finish_reason} tool_calls={[(t.function.name, t.function.arguments) for t in tc or []]}")
    results["tools"] = bool(tc) and tc[0].function.name == "get_weather" and "Oslo" in tc[0].function.arguments

    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Write a haiku about the sea."}],
                                       max_tokens=200, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    print(f"sampled (the card's non-thinking sampler): {r.choices[0].message.content!r}")
    results["sampled"] = bool(r.choices[0].message.content)

    print("\nRESULTS: " + ", ".join(f"{k} {'ok' if v else 'FAIL'}" for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
