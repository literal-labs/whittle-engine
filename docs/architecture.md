# Architecture

## The model

Whittle 9B is a vision-language model built from Qwen3.5-9B, with every linear layer's weights in {-1, 0, +1}. Each group of 128 inputs has a
level and each row has a scale. The model also has a multi-token-prediction (MTP) head. The whole language
model is one 2.5 GB `.whittlebin` file, and an optional second file holds the vision tower (see
[Images](images.md)).

## How the engine runs it

The engine's Metal kernels are written for ternary weights. It rotates the activations and codes them as
8-bit integers, so each weight product is an exact integer sum read from bit-planes. On Apple10 GPUs (M5
and A19 Pro), prefill runs on the GPU's matrix units. On M1 to M4, prefill uses a bit-plane GEMM instead.

The GPU reads the memory-mapped model file directly, so the weights take no allocated memory beyond the
file's own pages. On an iPhone, this means the model file does not count toward the app's memory limit.

The MTP head drafts tokens, and one verify pass checks them all. This is lossless: greedy output is the
same token for token with MTP on or off. The server can also draft from the prompt itself (prompt lookup),
which pays off when a reply copies text from the prompt.

## Reproducible across devices

A Mac and an iPhone with the same GPU family give bit-identical logits and tokens.
`tools/device_bench/refs/` holds the reference that the benchmarks' parity checks compare against.

Different ways of computing the same thing add their terms in different orders, so they differ by
rounding. This applies to prefill against decode, to the M5's prefill against the M1 to M4's, and to the
CPU against the GPU. Prefill against decode, for example, differs by a KL of about 1e-3 over a
3,000-token prompt.

The engine rounds every output to bf16, as in the trained model. Two tokens can then tie exactly, and a
long greedy generation can take the other one at a tie.

## Source layout

| Path | What it holds |
|---|---|
| `whittle_engine.{c,h}` | The loader, the CPU path, and the session API (KV cache, DeltaNet state, rollback ring, MTP) |
| `whittle_engine_metal.{m,h}` | The Metal backend and its kernels |
| `whittle_tg_fa.metal` | Prefill flash attention (adapted from llama.cpp, MIT) |
| `whittle_gen.{c,h}` | The sampler and MTP speculative decoding |
| `whittle_bpe.c`, `whittle_unicode.h` | The byte-level BPE tokeniser |
| `whittle_vision.{m,h}`, `whittle_image.{m,h}` | The vision tower and image decoding |
| `tg_cli.c` | The command-line tool |
| `tg_server.c`, `tg_tools.c`, `tg_ui.html` | The server, its built-in tools, and the chat UI |
| `ios/` | The WhittleBench iPhone app and the scripts that drive it |
| `tests/` | Server checks through the OpenAI client (`tg_server_test.py`), the chat UI in a browser (`tg_ui_e2e.mjs`), soak and adversarial probes (`tg_soak.py`, `tg_probe.py`), sampled-MTP exactness (`tg_mtp_dist.py`) and prompt lookup (`tg_lookup_test.py`) |
| `tools/` | `make demo`'s script, the Mac bench (`device_bench/`), the MLX bench (`mlx_bench/`), the image bench, the CSV writer (`bench_csv.py`) and build helpers |
| `mlx_swift/` | The MLX folder's model for MLX Swift (`WhittleQwen35.swift`) and the bench's Swift binary |

## Use the engine in your own app

`make mac` builds `build/mac/libwhittle_engine.a` for a Mac app, and `make ios` builds
`build/ios/libwhittle_engine.a` for an iOS app (this needs the full Xcode app). Link either one with the
frameworks the Makefile lists (Metal, Foundation and CoreGraphics) and include `whittle_engine.h`. `whittle_gen.h` adds the sampler and MTP
decoding on top, and the WhittleBench app in `ios/` shows a complete integration.
