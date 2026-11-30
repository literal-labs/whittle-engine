# Command line

`tg_cli` runs the model from the terminal. `make` builds it, and running `./tg_cli` with no arguments
prints its usage. The table below explains each option.

```sh
./tg_cli model.whittlebin --metal --chat --no-think -p "Explain why the sky is blue." -n 256
./tg_cli model.whittlebin --metal --chat -p "Write a haiku about rivers." -n 2048
./tg_cli model.whittlebin --metal --chat --no-think --mtp 2 -p "Write a haiku about rivers."
WHITTLE_KV=f16 ./tg_cli model.whittlebin --metal --chat --no-think -p "..."
```

Replace `model.whittlebin` with the path to your model, for example
`~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin` (see [Model files](model-files.md)).

By default `tg_cli` thinks before it answers, as Qwen3.5-9B's model card recommends, and the thinking
counts towards `-n`. With a small `-n` you may see only the start of the thinking and no answer. Use
`--no-think` for a direct answer, or give thinking room with a larger `-n`.

## Options

| Option | What it does |
|---|---|
| `-p PROMPT` | The prompt. `--ids a,b,c` gives token IDs instead |
| `-n N` | How many tokens to generate, thinking included (default 32) |
| `--metal` | Run on the GPU. Without it, the engine runs on the CPU |
| `--chat` | Wrap the prompt in the model's chat template |
| `--no-think` | Turn thinking off, so the model answers straight away, with the card's non-thinking sampler |
| `--mtp K` | Draft K tokens at a time with the MTP head (speculative decoding) |
| `--temp`, `--top-p`, `--top-k` | Set the sampler. These start from greedy decoding, as the benchmarks use them |
| `--card` | Start `--temp`, `--top-p` and `--top-k` from the model card's thinking settings instead of greedy |
| `--greedy` | Decode greedily |
| `--seed S` | The sampling seed |
| `--ctx N` | Context length (default 8192) |
| `--lookup M`, `--lookup-draft K` | Prompt lookup: draft tokens by matching text already in the prompt |
| `--dump FILE` | Write every position's logits to a float32 file |
| `--greedy-ids` | Print the greedy token IDs, for comparing runs (this decodes greedily) |
| `--time SPEC` | The standard on-device timings, on random tokens: `prompt:P` for time to first token on a P-token prompt, `decode:D:N` for N decode steps after a D-token context, `prefill:D:P` for a P-token prefill after D tokens (llama-bench's pp at depth), and `bw:MB` for the GPU's read bandwidth. Each reports the fastest of `--reps` runs |

With no sampling flags, `tg_cli` samples with the model card's settings: the thinking-mode ones, or the
non-thinking ones with `--no-think`. [Sampling](sampling.md) has the values.

After each answer, `tg_cli` prints its speed: time to first token, prefill and decode in tokens a second.

## KV cache

The engine keeps its KV cache in 8 bits by default. `WHITTLE_KV=f16` switches to a 16-bit cache.
[Settings](settings.md) lists this and the other environment variables.
