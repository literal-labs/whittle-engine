# Sampling

By default every Whittle runtime does what Qwen3.5-9B's model card recommends. It thinks before it
answers, samples the whole reply (thinking and answer) with the card's thinking-mode settings, and adds
no system prompt. When you turn thinking off, the runtime switches to the card's non-thinking settings.
The evaluations we report sample with the thinking-mode settings.

| Mode | temperature | top_p | top_k | min_p | presence penalty | repetition penalty |
|---|---|---|---|---|---|---|
| Thinking (the default) | 1.0 | 0.95 | 20 | 0 | 1.5 | 1.0 |
| Thinking off | 0.7 | 0.8 | 20 | 0 | 1.5 | 1.0 |

## In each runtime

| Runtime | Default | Thinking off |
|---|---|---|
| `tg_server` (API and chat UI) | Thinking at the medium effort; `thinking` and `answer` both use the card's thinking settings | `"reasoning_effort": "off"` or `"chat_template_kwargs": {"enable_thinking": false}`, which use `non_thinking` |
| `tg_cli` | Thinking, with the card's thinking settings | `--no-think`, with the card's non-thinking settings |
| GGUF (llama.cpp) | Its metadata: temperature, top-p and top-k | `--chat-template-kwargs '{"enable_thinking":false}'` and the non-thinking row above |
| MLX folder | `generation_config.json`: temperature, top-p and top-k. mlx-lm still samples greedily unless you pass them | `enable_thinking=False` in the chat template |
| MLX Swift | `WhittleMLX.cardParameters()` | `cardParameters(thinking: false)` |

Neither a GGUF file nor a `generation_config.json` can store a presence penalty, so with llama.cpp,
mlx-lm or mlx-swift-lm, pass it yourself (`--presence-penalty 1.5` in llama.cpp).
`WhittleMLX.cardParameters` already includes it.

Greedy decoding loops in thinking mode. The benchmarks set their own sampler and thinking mode (most run
with thinking off and greedy decoding) and do not follow these defaults.

## How tg_server samples

`tg_server` samples a reply's thinking and its answer separately. A request can give each its own
settings as `thinking` and `answer`; the top-level fields set both. It also guards both parts against
loops, such as a restarted think or a repeated line or passage. `GET /v1/config` lists every default.

The chat UI's presets are optional bundles of settings on top of the model card:

| Preset | Thinking effort | Sampling |
|---|---|---|
| Model card (the default) | medium | the card's |
| Assistant | medium | the answer at temperature 0.3, top_p 0.8, top_k 20, min_p 0.05, presence penalty 0.5, plus the Whittle system prompt |
| Balanced | medium | the card's |
| Precise | high | the answer at temperature 0.3, top_p 0.8, min_p 0.05, presence penalty 0.5 |
| Creative | off | the answer at temperature 1.0, top_p 0.95, min_p 0.05, presence penalty 0.5 |
| Code | medium | thinking at temperature 0.6 with no presence penalty; the answer at temperature 0.6, top_p 0.95, min_p 0.05, no presence penalty |

The page applies a preset, not the server. An API client that wants one sends the preset's fields
itself; `GET /v1/config` lists them under `presets`.
