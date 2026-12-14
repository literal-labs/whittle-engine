<p align="center">
  <img src="docs/assets/whittle-mark.png" width="96" alt="Whittle logo">
</p>

# Whittle engine

Whittle engine runs [Whittle 9B](https://huggingface.co/literal-labs/whittle-9b) on Apple silicon: Macs
from M1 to M5, and iPhones. Whittle 9B is a ternary vision-language model built from Qwen3.5-9B. Every
weight in its linear layers is -1, 0 or +1, so the whole model fits in one 2.5 GB file, and the engine's
Metal kernels read that file in place. You get a command-line tool, an OpenAI-compatible server with a
chat UI, image input, and benchmarks for speed, memory and energy. The model runs on your own device.

[Model on Hugging Face](https://huggingface.co/literal-labs/whittle-9b) ·
[Docs](https://www.literal-labs.ai/docs/whittle/) ·
[Launch post](https://www.literal-labs.ai/benchmarks/whittle-9b-ternary-llm.html) ·
[Whitepaper](https://www.literal-labs.ai/benchmarks/whittle-9b-whitepaper.html) ·
[whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp) ·
[whittle-web](https://github.com/literal-labs/whittle-web)

## What it does

- Metal kernels written for ternary weights. Activations are rotated and coded as 8-bit integers, so
  each weight product is an exact integer sum. On M5 and A19 Pro GPUs, prefill runs on the matrix units.
- Lossless speculative decoding. The model's multi-token-prediction (MTP) head drafts tokens and one
  pass checks them, and greedy output is identical with MTP on or off.
- The GPU reads the memory-mapped model file directly, so the weights take no memory beyond the file's
  own pages.
- `tg_cli` for the command line, and `tg_server`, an OpenAI-compatible server with a built-in chat UI.
- Images, through a second file that holds the model's vision tower.
- Benchmarks for Macs, iPhones and MLX, which record speed, memory and energy per token as CSV.

## Requirements

- An Apple-silicon Mac on macOS 15 or later.
- The Xcode command-line tools (`xcode-select --install`) and CMake (`brew install cmake`).
- For the iPhone app only: the full Xcode app from the App Store. See [docs/iphone.md](docs/iphone.md).

## Quick start

Build the command-line tool and the server. The first build also fetches and builds the image decoders
that `tg_server` links (libjpeg-turbo and libpng).

```sh
git clone https://github.com/literal-labs/whittle-engine.git
cd whittle-engine
make
```

Whittle 9B is gated: open its [Hugging Face page](https://huggingface.co/literal-labs/whittle-9b), accept
the licence, then log in once with `hf auth login`.

Download the model and its checksums into `~/models/whittle/`, where the tools look by default, and check
it. To keep models somewhere else, set `WHITTLE_MODELS` (see
[Where files go](docs/settings.md#where-files-go)).

```sh
hf download literal-labs/whittle-9b config.json whittle-9b-WTG2_0.whittlebin SHA256SUMS --local-dir ~/models/whittle
cd ~/models/whittle && shasum -a 256 -c --ignore-missing SHA256SUMS && cd -
```

`whittle-9b-WTG2_0.whittlebin` (2.47 GB) prefills faster and uses less energy on a Mac. On an iPhone, or
when memory is tight, `whittle-9b-WTG1_0.whittlebin` (2.08 GB) is smaller and decodes faster. See
[docs/model-files.md](docs/model-files.md) for every file.

Ask a question on the GPU (`--metal`) using the model's chat template (`--chat`). `--no-think` makes
the model answer straight away:

```sh
./tg_cli ~/models/whittle/whittle-9b-WTG2_0.whittlebin --metal --chat --no-think -p "Explain why the sky is blue." -n 256
```

Without `--no-think`, the model thinks first, and 256 tokens may show only its thinking. Give it a larger
`-n` to see the answer as well (see [docs/command-line.md](docs/command-line.md)).

Then start the server and open the chat UI in your browser:

```sh
make demo
```

`make demo` starts `tg_server` on port 8080 if it is not already running and opens
http://127.0.0.1:8080. `pkill -x tg_server` stops it.

The server's default context is 96k tokens, which needs several GB of memory beyond the model file: on a
16 GB Mac it left only about 15% of memory free. If memory is tight, start the server yourself with a
shorter context instead, then open http://127.0.0.1:8080. Long thinking replies are then cut to fit (see
[Context length](docs/server.md#context-length)).

```sh
./tg_server ~/models/whittle/whittle-9b-WTG2_0.whittlebin --ctx 16384
```

<p align="center"><img src="docs/assets/chat-ui.png" width="800" alt="The chat UI on a Mac: Whittle 9B answers why the sky is blue and sunsets are red, at 74 tokens a second with the first token in under a second, on-device"></p>

The chat UI's tools are on by default, and their lookups leave your Mac. The model can search the web,
read Wikipedia and web pages, and send what you ask to those sites. The model itself always runs locally.
The tools button by the message box turns them all off.

If `make` fails at the link step with `unknown architecture arm64e.x1`, see
[Troubleshooting the build](CONTRIBUTING.md#troubleshooting-the-build).

## Use it from your code

Any OpenAI client works with the base URL `http://localhost:8080/v1`. With the server running:

```sh
curl -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "whittle-9b", "messages": [{"role": "user", "content": "Say hello in five words."}], "reasoning_effort": "off"}'
```

The server supports chat completions (streamed or not), completions, tool calls and images.
[docs/server.md](docs/server.md) covers every request field and server option.

## Guides

| Guide | What it covers |
|---|---|
| [Model files](docs/model-files.md) | Every file, its size and checksum, and the two ternary formats |
| [Command line](docs/command-line.md) | `tg_cli` options: chat, thinking, MTP, sampling and timing |
| [Server and chat UI](docs/server.md) | `tg_server`, the OpenAI-compatible API, thinking effort, the chat UI and its tools |
| [Sampling](docs/sampling.md) | The recommended sampling settings and how `tg_server` applies them |
| [Images](docs/images.md) | The vision tower, image requests, encoder precision, speed and accuracy |
| [Benchmarks](docs/benchmarks.md) | Measure speed, memory and energy on your own Mac, and read the CSV results |
| [iPhone](docs/iphone.md) | Set up and run the WhittleBench app on an iPhone |
| [MLX](docs/mlx.md) | The same model on MLX, MLX Swift and mlx-vlm, and their benchmarks |
| [Settings](docs/settings.md) | The `WHITTLE_*` environment variables |
| [Architecture](docs/architecture.md) | How the engine works, why results match across devices, and the source layout |

## Other ways to run Whittle 9B

All three runtimes run the same weights. This engine is the reference implementation, and the others
are checked against it.

- [whittle-web](https://github.com/literal-labs/whittle-web) runs the model in a Chrome tab with WebGPU.
  There is nothing to install.
- [whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp) is a fork of llama.cpp that adds
  Whittle 9B's ternary weight type, for `llama-cli`, `llama-server` and `llama-bench` on CPU and Metal.
  Its GGUF is [literal-labs/whittle-9b-gguf](https://huggingface.co/literal-labs/whittle-9b-gguf).
- The model also runs on stock `mlx-lm` and MLX Swift from its MLX folder,
  [literal-labs/whittle-9b-mlx](https://huggingface.co/literal-labs/whittle-9b-mlx). See [docs/mlx.md](docs/mlx.md).

The [website docs](https://www.literal-labs.ai/docs/whittle/) compare the three and have a quick start for each.

## Performance

The [launch post](https://www.literal-labs.ai/benchmarks/whittle-9b-ternary-llm.html) has speed and
energy results across Macs and iPhones, and the
[whitepaper](https://www.literal-labs.ai/benchmarks/whittle-9b-whitepaper.html) covers the model
and its evaluation in detail. To measure your own device, see [docs/benchmarks.md](docs/benchmarks.md).

## Acknowledgements

Our friends at [Geometric.so](https://www.geometric.so/) did early kernel design work that helped lay
the groundwork for how fast Whittle 9B runs. The engine also builds on llama.cpp and MLX (see
[Licence](#licence)).

## Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to build,
run the tests and send a change.

## Work with us

We're hiring at every level: research scientists and research engineers; frontend, backend, full stack and embedded engineers; and DevOps and cloud infrastructure engineers. [See careers](https://www.literal-labs.ai/careers/?ref=github).

## Licence

The engine and the Whittle 9B model are licensed under the
[Literal Labs Non-Production Licence (version 1.0)](LICENSE.md): you may use them for research,
testing, non-commercial development and internal evaluation, but not in production or for commercial
gain. For any other use, contact [service@literal-labs.ai](mailto:service@literal-labs.ai).
The latest version of the licence is always at
[literal-labs.ai/about/non-production-licence.html](https://www.literal-labs.ai/about/non-production-licence.html).

Parts derived from llama.cpp, and the MLX Swift model adapted from mlx-swift-lm, remain under their MIT
licences; [NOTICE](NOTICE) lists them with the other third-party code.
