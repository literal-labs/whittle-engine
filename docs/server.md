# Server and chat UI

`tg_server` is an OpenAI-compatible server that also serves a chat UI. `make` builds it.

## Start it

The quickest way is `make demo`. It starts `tg_server` on
`~/models/whittle/whittle-9b-WTG2_0.whittlebin` unless a server is already running, then opens
http://127.0.0.1:8080 in your browser. `make demo MODEL=path/to/model.whittlebin` uses another file, and
`WHITTLE_PORT=8081 make demo` another port. If `whittle-9b-vision.whittlebin` sits beside the model, `make demo` turns images on (see
[Images](images.md)). `pkill -x tg_server` stops it.

`make demo` uses the server's default 96k context, which needs several GB of memory beyond the model file
(see [Context length](#context-length)). If memory is tight, start the server by hand with a shorter
`--ctx`.

To start it by hand:

```sh
./tg_server model.whittlebin --port 8080
open http://localhost:8080
```

The server listens only on your Mac (127.0.0.1). To open it to the network, pass `--host`, which also
requires `--api-key`. Other devices then need an API client that sends the key.

## The chat UI

The chat UI works on the Mac that runs the server. A server opened with `--host` asks for the key on
every request, including the one for the page itself, and a browser cannot send it, so the page does
not load from another device. The iPhone app has no chat screen (see [iPhone](iphone.md)).

The page has:

- Thinking effort: Off, Low, Medium (the default), High or Max, which thinks with no budget.
- Presets that set the effort together with the sampler: Model card (the default), Assistant (a tuned
  chat with a cooler answer and the Whittle system prompt), Balanced, Precise, Creative and Code. See
  [Sampling](sampling.md#how-tg_server-samples).
- Tools that the model calls when it decides to: Wikipedia, web search, reading a page's text, a
  calculator, and Python. Python is off by default; when on, it runs in a macOS sandbox with no network,
  no access to files outside a scratch folder, and 10 seconds of CPU. Answers that used a lookup cite
  their sources as numbered links.
- Settings for the system prompt and every sampling and tool option, plus the server's request and
  prefix-cache statistics, and export or import of your settings.
- A speed readout on each reply. Its Debug panel shows where the time went: prefill (and how much came
  from the prefix cache), thinking, each tool call, and how many MTP drafts were accepted.

### Tools and privacy

The tools are on by default, and their lookups leave your Mac. With them on, the model can send what
you ask to Wikipedia, to the search provider and to any page it reads. The model itself always runs
locally. The tools button by the message box turns them all off, and Settings turns each one off.

Web search uses Tavily's keyless, rate-limited mode unless you set a key. To use another provider, set
one of `TAVILY_API_KEY`, `BRAVE_API_KEY`, `EXA_API_KEY` or `SEARXNG_URL` (a SearXNG instance) in
`~/.config/whittle/keys.env` or in the environment, then choose the provider in Settings. Keys stay on
the server and never reach the page or a log.

## The API

Any OpenAI client works with `base_url="http://localhost:8080/v1"`. The server supports chat completions
(streamed or not), completions and tool calls, and `GET /v1/config` lists every default.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")
reply = client.chat.completions.create(
    model="whittle-9b",
    messages=[{"role": "user", "content": "Say hello in five words."}],
    reasoning_effort="off",
)
print(f"{reply.choices[0].message.content}")
```

The chat UI's built-in tools are for the page. An API request uses them only if it asks for them with
`builtin_tools`.

MTP is on by default, with a draft count chosen for each GPU family. `--mtp-greedy` and `--mtp-sampled`
change it for greedy and sampled requests.

### Defaults

An API request gets Qwen3.5-9B's model-card behaviour for anything it does not set: thinking on at the
`medium` effort, the card's sampling (see [Sampling](sampling.md)) and no system prompt.

Every field of `GET /v1/config` is a default that a request can override. To change a default for the
whole server, pass `--config file.json`, or `--default-thinking off` to turn thinking off unless a
request asks for it. The `presets` in the config are the chat UI's optional bundles of these fields. The
page applies them, not the server, so an API client that wants the Assistant preset, say, sends its
`answer` sampler and `system_prompt` itself.

### Thinking

A request sets thinking in one of three ways:

- `reasoning_effort`: `off`, `low`, `medium`, `high` or `max`. `none` and `minimal` also turn it off,
  and `xhigh` means `max`, which has no limit.
- `"chat_template_kwargs": {"enable_thinking": false}` turns it off.
- A budget in tokens, as `thinking_budget` or `thinking_budget_tokens` (the name other runtimes use).
  `0` turns thinking off.

A budget wins over an effort. The server refuses a request that gives the two budget fields different
values.

Each effort is a thinking budget, and sets the reply's length cap when the request does not set
`max_tokens`:

| Effort | Thinking budget (tokens) | Reply cap without `max_tokens` |
|---|---|---|
| `off` | none | 4,096 |
| `low` | 8,192 | 10,240 |
| `medium` (the default) | 47,104 | 49,152 |
| `high` | 79,872 | 81,920 |
| `max` | no limit | the context |

Medium and high are 48k- and 80k-token replies less a 2,048-token reserve for the answer. Low is a quick think of 8,192 tokens, which is more
than most chat turns' whole reply: 90% of them are under 5,860 tokens.

The server closes the thinking 2,048 tokens before the cap (`answer_reserve`, at most a quarter of the
cap), so a reply never ends mid-thought. Most replies finish thinking long before that.

### Context length

The server's context is 96k tokens by default (`--ctx 98304`). That holds the high effort's reply beside
a 16k prompt, with an 8-bit KV cache of 1.8 GiB. On an 8 GB Mac, start it with `--ctx 65536`, which holds
the medium effort. On a 16 GB Mac the 96k default left only about 15% of memory free, so if other apps
need the memory, `--ctx 16384` is a lighter choice for chat. If a reply's cap does not fit beside its
prompt, the server shortens the cap and says so in its log.

### System messages

The server joins several system messages at the start of a conversation into one, in order, separated by
a blank line. (Hugging Face's Qwen template refuses them.) It still refuses a system message anywhere
else in the conversation.

### Images

With the vision tower loaded, requests can include images as OpenAI image parts. See [Images](images.md).

## Sampling

`tg_server` samples a reply's thinking and its answer with different settings, and guards both against
loops: a restarted think, or a line or passage repeated. [Sampling](sampling.md) has the values.

## Server options

| Option | What it does |
|---|---|
| `--port N` | The port (default 8080) |
| `--host ADDR`, `--api-key KEY` | Listen beyond 127.0.0.1; the key is then required |
| `--ctx N` | Context length (default 98304; see [Context length](#context-length)) |
| `--default-thinking off` | Turn thinking off unless a request asks for it |
| `--config FILE` | Request defaults for the whole server, as JSON (see `GET /v1/config`) |
| `--mtp-greedy K`, `--mtp-sampled K` | MTP draft counts for greedy and sampled requests |
| `--lookup M`, `--lookup-draft K` | Prompt lookup drafting |
| `--vision FILE`, `--vision-precision f32` | Images (see [Images](images.md)) |

## Testing the server and the UI

Two scripts check a running `tg_server`. The first needs `pip install openai transformers jinja2`
(transformers 5 does not install jinja2, which its chat template needs). The second needs Node 22 or
newer (`brew install node`) and Google Chrome or Chromium. It uses `--chrome PATH` if you give it, then
`CHROME_BIN`, then the macOS app, then `google-chrome` or `chromium` on your PATH.

```sh
python3 tests/tg_server_test.py ~/models/whittle/whittle-9b-mlx
node tests/tg_ui_e2e.mjs
```

`tg_server_test.py` checks the chat template against Hugging Face's, using the tokenizer and template
files from the MLX folder. It also checks the model-card defaults (`GET /v1/config`, and what a request
with no settings runs with) and calls every endpoint through the `openai` client.

`tg_ui_e2e.mjs` sends prompts through the page in headless Chrome, as a user would, and checks what it
shows: no leaked markup, tool calls and citations linked to their sources, maths, code, tables and lists
rendered, and no horizontal scroll at phone width. It saves screenshots of each reply to `tests/ui_runs/`.
