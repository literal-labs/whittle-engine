# Whittle engine

The engine that runs Whittle's ternary language models on Apple silicon: Macs (M1 to M5) and
iPhones. Whittle 9B is Qwen3.5-9B with every linear layer's weights in {-1, 0, +1} (with a level per
group of 128 inputs and a scale per row) and a multi-token-prediction (MTP) head. The whole model is one 2.5 GB
`.whittlebin` file.

- **Metal kernels written for ternary weights.** Activations are rotated and coded as int8, so
  every weight product is an exact integer sum read from bit-planes. On Apple10 GPUs (M5, A19 Pro)
  the prefill runs on the matrix units.
- **Lossless speculative decoding.** The MTP head drafts tokens and one verify pass checks them;
  greedy output is the same token for token with MTP on or off.
- **Reproducible across devices.** A Mac and an iPhone of the same GPU family give bit-identical logits
  and tokens (`tools/device_bench/refs/` holds a reference). The ways of computing the same thing add in
  different orders and differ by rounding: prefill against decode, the M5's prefill against the
  M1–M4's, the CPU against the GPU (prefill against decode: a KL of about 1e-3 over a 3,000-token prompt). Every output is rounded
  to bf16, as in the trained model, so two tokens can tie, and a long greedy generation can then take the
  other one.
- **In-place weights.** The GPU reads the memory-mapped file directly, so the model's weights cost
  no allocated memory beyond the file's pages.
- **An OpenAI-compatible server with a bundled chat UI** (on the Mac), a command-line tool, an iOS app, and the
  benches to measure all of it.

## Build

Needs an Apple-silicon Mac with the Xcode command-line tools (`xcode-select --install`) and cmake
(`brew install cmake`): the first build fetches and builds the image decoders `tg_server` and the iOS app
link, libjpeg-turbo and libpng (`tools/build_image_libs.sh`, into `build/deps/`).

```sh
git clone https://github.com/literal-labs/whittle-engine.git && cd whittle-engine   # or: gh repo clone literal-labs/whittle-engine
make            # tg_cli and tg_server
make ios        # build/ios/libwhittle_engine.a, for the iOS app
```

Tested on macOS 15 and 26. macOS 13 does not build as is: the Metal source needs a newer compiler and SDK.
If `make` fails at the link step with `unknown architecture arm64e.x1`, the SDK is newer than the
command-line tools' linker (an Xcode 27 SDK beside Command Line Tools 26.6, say): update the command-line
tools, or build against their own SDK, e.g. `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk make`
(`ls /Library/Developer/CommandLineTools/SDKs` lists them).

## Model files

Whittle 9B (the v15841 release, 25 November), internal for now: the
[v15841 release folder](https://drive.google.com/drive/folders/17Owy1jgfvVtwyjFA9EaP9sbIVvAhDzlO)
on the Literal Labs Share drive (1. Engineering / Research / Whittle). Download into `~/whittle-bench/models/`,
then check them:

| File | Size | For | sha256 |
|---|---|---|---|
| `whittle-9b-WTG2_0.whittlebin` | 2.47 GB | this engine (Mac and iPhone): WTG2_0, 2-bit P/N masks | `e3bf5b44a31e83d4e51e7d5d8ba9ba1b0f0fb0be93b12f9921b90a371e7e8969` |
| `whittle-9b-WTG1_0.whittlebin` | 2.08 GB | the same weights as WTG1_0, dense trits (five a byte, about 1.6 bits a weight), for this engine (optional, experimental; below) | `3636a8dfe69df6a524eb8762d31a81b0817c63e3b189da159727959f6a1462f7` |
| `whittle-9b-vision.whittlebin` | 0.91 GB | images on this engine (optional, [Images](#images)): Qwen3.5-9B's vision tower, bf16 | `953270e0b35983e3b99d8e24e384659b93f2b6c3b2ef2035b07fae2850802fcd` |
| `whittle-9b-WTG2_0.gguf` | 2.53 GB | [whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp) (optional): its WTG2_0 type | `d3e817ae860c8cd877e34a308bb149be36cc2cca26a105c1e449a1aff32d4a77` |
| `whittle-9b-mlx/` (a folder) | 2.66 GB | MLX, through stock `mlx-lm` (optional, [MLX bench](#mlx-bench)) | `model.safetensors`: `a1e171e0d16573382d0197b6f44e2e090e292baa82131d36b657074171f7eecb` |

Whittle's ternary weights come in two formats: WTG2_0, each weight as a bit in a P and an N mask (2 bits a
weight), and WTG1_0, dense trits (five a byte, about 1.6 bits a weight). Copies downloaded before the formats were named
are the same files under the old names (`whittle-9b.whittlebin`, `whittle-9b-dense.whittlebin`,
`whittle-9b-WTG.gguf`; the checksums above are unchanged), and the scripts here find either name.

The folder also has the vision tower as `mmproj` GGUFs, for images on whittle-llama.cpp (`--mmproj`) and for
`tools/vision_bench.py`'s llama-server comparison; this engine doesn't use them. They are listed, with their
checksums, in [whittle-llama.cpp's README](https://github.com/literal-labs/whittle-llama.cpp#the-model).

```sh
cd ~/whittle-bench/models && shasum -a 256 -c --ignore-missing SHA256SUMS    # SHA256SUMS is in the same folder; skips the optional files you left out
cd ~/whittle-bench/models/whittle-9b-mlx && shasum -a 256 -c SHA256SUMS      # the MLX folder has its own
```

A WTG1_0 file (dense trits; experimental, whittlebin version 2), in the release folder as `whittle-9b-WTG1_0.whittlebin` or made with
`python tools/whittlebin_dense.py whittle-9b-WTG2_0.whittlebin whittle-9b-WTG1_0.whittlebin`, which repacks every ternary linear losslessly to dense trits, 5 a byte (2.08 GB for the 9B).
The engine reads it in place, mapped like any other file, and gives the same tokens bit for bit as the WTG2_0 file.
Every pass reads 18% fewer weight bytes: the decode and verify GEMVs and the matrix-unit prefill GEMM decode the
trits in place (the other prefill GEMMs first unpack a linear to bit masks in a 13 MB scratch). On an M5: plain
decode about 14% faster, MTP 1 about 13% faster, MTP 2 level, and a 512-token prefill about 8% slower (a prefill
is bound by arithmetic, not bytes, so decoding the trits costs more there than it saves).
On an iPhone 17 Pro: plain decode about 13% faster (also at a 4k context), MTP 1 about 10% faster, MTP 2 about 4%
slower and a 512-token prefill about 12% slower.

The benches' parity references are for exactly these files (and the first release's): another file reports "no reference".
The GGUF and the MLX folder carry the model's sampling defaults (temperature 1.0, top-p 0.95, top-k 20); `mlx-lm`
still samples greedily unless given them, as the folder's README shows.

## Run

You need a Whittle model file (`.whittlebin`; see [Model files](#model-files)).

```sh
./tg_cli model.whittlebin --metal --chat -p "Explain why the sky is blue." -n 256
./tg_cli model.whittlebin --metal --chat --mtp 2 -p "Write a haiku about rivers."
WHITTLE_KV=f16 ./tg_cli model.whittlebin --metal --chat -p "..."   # 16-bit KV cache (8-bit is the default)
```

`tg_cli` thinks and samples with Qwen3.5-9B's model-card settings unless told otherwise (see
[Sampling](#sampling)). With no arguments it lists its options: `--no-think`, sampling (`--temp`, `--top-p`,
`--top-k`, which start from greedy, as the benches use them; `--card` to start from the card instead;
`--greedy`; `--seed`), `--dump` (every position's logits), `--greedy-ids` and `--time` (the standard
on-device measures: `prompt:P` for time to first token, `decode:D:N` for decode after a D-token
context).

### Server and chat UI

```sh
make demo                                   # starts tg_server and opens the chat UI in the browser
```

`make demo` runs `tg_server` on `~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin` (`WHITTLE_MODEL` for
another file, `WHITTLE_PORT` for another port than 8080) unless one is already running, then opens
http://127.0.0.1:8080. `pkill -x tg_server` stops it. By hand:

```sh
./tg_server model.whittlebin --port 8080
open http://localhost:8080
```

With `whittle-9b-vision.whittlebin` beside the model, `make demo` starts the server with images on
(see [Images](#images)).

The chat UI runs on Apple-silicon Macs and works only on the Mac that runs the server: it is served
on 127.0.0.1, and a server opened to the network (`--host`, which requires `--api-key`) asks for the
key on every request, including the one for the page, and a browser opening the page cannot send it. The iPhone app has no chat
screen (see [iPhone](#iphone)). The page has:

- **Thinking effort** (Off, Low, Medium, High, Max; Medium is the default, and Max thinks with no budget)
  and **presets** that set it with the sampler: Model card (the default; see [Sampling](#sampling)),
  Assistant (a tuned chat: a cooler answer and the Whittle system prompt), Balanced, Precise, Creative
  and Code.
- **Tools**, which the model calls on its own: Wikipedia, web search, read a page (a URL's text),
  calculator, and Python (off by default; it runs in a macOS sandbox with no network, no files outside a
  scratch folder and 10 s of CPU). Answers that used a lookup cite their sources as numbered links.
- **Settings**: the system prompt, every sampling and tool setting, the server's request and
  prefix-cache statistics, and export or import of the settings. Each reply shows its speed, and its
  Debug panel where the time went: prefill (and how much came from the prefix cache), thinking, each
  tool call, MTP drafts accepted.

**Tools are on by default, and lookups leave the Mac.** With them on, the model can send what you
ask to Wikipedia, to the search provider and to any page it reads; the model itself always runs
locally. The tools button by the message box turns them all off, and Settings turns off each one.
Web search uses Tavily's keyless, rate-limited mode unless a key is set: put `TAVILY_API_KEY=...`, or
`BRAVE_API_KEY`, `EXA_API_KEY` or `SEARXNG_URL` (a SearXNG instance) to choose that provider in
Settings, in `~/.config/whittle/keys.env` or the environment. Keys stay on the server and never
reach the page or a log.

Any OpenAI client works with `base_url="http://localhost:8080/v1"`: chat completions (streaming
or not), completions, tool calls; the built-in tools are for the page, and an API request uses them
only if it asks for them (`builtin_tools`). MTP is on by default, at a draft count set per GPU family
(`--mtp-greedy`, `--mtp-sampled` to change it). A non-loopback `--host` requires
`--api-key`; from another device, use an API client with the key.

An API request gets Qwen3.5-9B's model-card behaviour wherever it doesn't set its own: thinking on, at
the `medium` effort, the card's sampling (see [Sampling](#sampling)) and no system prompt. Every field of
`GET /v1/config` is a default a request can override, or the whole server can (`--config file.json`, or
`--default-thinking off`). Its `presets` are the page's opt-in bundles of those fields, applied by the
page, not the server; an API client sends a preset's fields itself, e.g. Assistant's: its `answer`
sampler and its `system_prompt`.

A request sets thinking with `reasoning_effort` (`off`, `low`, `medium`, `high`, `max`;
`none` and `minimal` turn it off, and `xhigh` is `max`, no limit), with
`"chat_template_kwargs": {"enable_thinking": false}` (off), or with a budget in tokens,
`thinking_budget` or `thinking_budget_tokens` (the same field under the name other runtimes use; `0`
turns thinking off). The budget wins over the effort, and a request giving the two budget fields
different values is refused. Several system messages at the start of a conversation are joined into
one, in order, separated by a blank line (Hugging Face's Qwen template refuses them). A system message
anywhere else is still refused.

Medium and high are the thinking budgets of two of the training evals' output tiers (long and
extended), each less a 2,048-token answer reserve; low is a quick think of 8,192 tokens, above most
chat turns' whole reply (90% of them are under 5,860 tokens):

| Effort | Thinking budget | Reply cap when `max_tokens` is not set |
|---|---|---|
| `off` | none | 4,096 |
| `low` | 8,192 | 10,240 |
| `medium` (the default) | 47,104 | 49,152 |
| `high` | 79,872 | 81,920 |
| `max` | no limit | the context |

Thinking closes 2,048 tokens before the cap (`answer_reserve`, a quarter of the cap at most), so a reply
never ends mid-thought; most close on their own long before. The server's context is 96k by default
(`--ctx 98304`): the high effort's reply beside a 16k prompt, with an 8-bit KV cache of 1.8 GiB. On an
8 GB Mac start it with `--ctx 65536`, which holds medium. A reply whose cap does not fit beside its
prompt is cut to fit, and the server's log says so.

### Sampling

By default every Whittle runtime does what Qwen3.5-9B's model card recommends: it thinks, samples the
whole reply (thinking and answer) with the card's thinking-mode settings, and adds no system prompt.
Turned off per request, thinking gives way to the card's non-thinking settings. The evals we report
sample with the thinking-mode settings.

| Mode | temperature | top_p | top_k | min_p | presence penalty | repetition penalty |
|---|---|---|---|---|---|---|
| Thinking (the default) | 1.0 | 0.95 | 20 | 0 | 1.5 | 1.0 |
| Thinking off | 0.7 | 0.8 | 20 | 0 | 1.5 | 1.0 |

| Runtime | Default | Thinking off |
|---|---|---|
| `tg_server` (API and page) | thinking at the medium effort; `thinking`, `answer` = the card's thinking settings | `"reasoning_effort": "off"` or `"chat_template_kwargs": {"enable_thinking": false}`: `non_thinking` |
| `tg_cli` | thinking, the card's thinking settings | `--no-think`: the card's non-thinking settings |
| GGUF (llama.cpp) | its metadata: temperature, top-p, top-k | `--chat-template-kwargs '{"enable_thinking":false}'` and the row above |
| MLX folder | `generation_config.json`: temperature, top-p, top-k; mlx-lm still samples greedily unless given them | `enable_thinking=False` in the chat template |
| MLX Swift | `WhittleMLX.cardParameters()` | `cardParameters(thinking: false)` |

A presence penalty cannot be stored in a GGUF or a `generation_config.json`, so llama.cpp, mlx-lm and
mlx-swift-lm users pass it themselves (`--presence-penalty 1.5`; `WhittleMLX.cardParameters` includes it).
Greedy decoding in thinking mode loops. Benchmarks set their own sampler and thinking mode (most run
thinking off and greedy) and do not follow these defaults.

`tg_server` samples a reply's thinking and its answer apart (a request may give each its own, as
`thinking` and `answer`; the top-level fields set both), and guards both against loops (a restarted
think, a line or a passage repeated). The page's presets are opt-in on top of the card: Assistant is a
tuned chat (medium effort; answer 0.3, 0.8, top-k 20, min-p 0.05, presence 0.5; the Whittle
system prompt), and Balanced (medium), Precise (high), Creative and Code set an effort and a sampler.

To check the server and the UI against a running `tg_server`. They need, beyond the build:
`pip install openai transformers jinja2` (transformers 5 no longer brings in jinja2, which its chat
template needs) for the first, and Node 22 or newer (`brew install node`) with Google Chrome for the
second.

```sh
python3 tests/tg_server_test.py ~/whittle-bench/models/whittle-9b-mlx   # OpenAI client and chat template
node tests/tg_ui_e2e.mjs                                               # the page in headless Chrome
```

The first checks the chat template against Hugging Face's (it needs only the tokenizer and template
files from the MLX folder), the model-card defaults (`GET /v1/config` and what a request without settings
runs with), and every endpoint through the `openai` client. The second sends prompts
through the page as a user would and checks what it shows: no leaked markup, tool calls and citations
linked to their sources, maths, code, tables and lists rendered, no horizontal scroll at phone width.
It saves screenshots of each reply to `tests/ui_runs/`.

## Images

Whittle 9B reads images through its vision tower, Qwen3.5-9B's own (frozen in training, so the same file
serves every Whittle 9B), in a second file: `whittle-9b-vision.whittlebin` (see [Model files](#model-files)).
A text-only deployment needs neither the file nor its memory.

```sh
./tg_server whittle-9b-WTG2_0.whittlebin --vision whittle-9b-vision.whittlebin --port 8080
./tg_server whittle-9b-WTG2_0.whittlebin --vision whittle-9b-vision.whittlebin --vision-precision f32   # the float32 encoder
```

- **API.** OpenAI's image parts: `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`
  in a user message, up to 16 a request. Only `data:` URLs: the server does not fetch URLs.
  `/v1/models` and `/v1/config` say `"vision": true`. JPEG, PNG, HEIC and anything else ImageIO reads.
- **Chat UI.** The Image button, a paste or a drop on the message box attaches images. They are sent as
  their own bytes; the chat history keeps a thumbnail and the browser's IndexedDB the original, so a
  conversation reopened later still sends the full image.
- **The same input as the served model.** The image becomes the tower's patch rows exactly as the served
  model's processor makes them (Pillow 12.3.0, then transformers' Qwen2VLImageProcessor): a JPEG decoded
  by the libjpeg-turbo Pillow bundles, a PNG by libpng with Pillow's conversions, the resize as
  torchvision's antialiased bicubic on uint8, bit for bit on a Mac and an iPhone. iOS's own JPEG decoder
  differs from Pillow's, and from a Mac's.
- **The encoder** (`whittle_vision.h`) has two precisions:
  - **bf16** (the default on M5 and A19 GPUs): the linears and the attention on the GPU's matrix units, with
    bf16 activations and the residual stream in float32. Within 1-3% of transformers' encoder in float64,
    closer than the served model's own bf16 tower (4-14%).
  - **float32** (`--vision-precision f32`, or `WHITTLE_VISION_PRECISION=f32`; the only one on older GPUs):
    within 4e-5 of transformers in float64, closer than transformers' own float32. The CPU path (Accelerate)
    is the reference.

  An image's embeddings enter the language model as bf16, as the served model holds them, at Qwen3.5's
  multimodal (t, h, w) positions.
- **Speed**, seconds to encode, with MLX's float32 and bf16 runs of the same tower for comparison:

  | | 640 x 480 image (300 tokens), bf16 / float32 | the largest (0.8 MP, 3,136 patches), bf16 / float32 | MLX, bf16 / strict float32 |
  |---|---|---|---|
  | M5 MacBook Pro | 0.16 / 0.39 | 0.53 / 1.28 | 0.17 / 0.47 |
  | iPhone 17 Pro | 0.32 / 0.70 | 1.00 / 2.39 | 0.31 / 0.83 |

  From the request to the first token (the image's decoding, the encoder and the prompt's prefill, about 375
  tokens), on the M5 MacBook Pro: 0.71 s and 14 J an image with bf16, 0.93 s and 18 J with float32 (median
  of 40 A-OKVQA images, energy from macmon: CPU, GPU and Neural Engine, without DRAM).
- **Accuracy.** A-OKVQA, the served model's evaluation (300 items, its protocol) through `tg_server`: 87.7%
  with the bf16 encoder and 88.3% with float32, against 87.0% on the served path (vLLM); 300 items put about
  3.7 points either way on each, so all three agree.

`tools/vision_bench.py` times an image like for like across `tg_server`, llama-server with `--mmproj` and
mlx-vlm: time to first token for one image and a short question at 448, 672 and 896 px (196, 441 and 784 image
tokens; median of 5, a fresh image each), the image's cost over the same question without one, the tower's
encode time where the server logs it, energy per image request, decode after an image and peak memory
(numpy and Pillow; the docstring has the commands). For mlx-vlm it takes an MLX folder with the vision tower
([Images on MLX](#images-on-mlx)). Every runtime gets the same prompt: no system prompt, thinking off.

`tests/tg_ui_e2e.mjs` has two image cases: one attaches a picture the page draws, the other real files
(`--photos DIR` holding `big.jpg`, `photo.heic` and `alpha.png`). On an iPhone, WhittleBench's
`WHITTLE_PROTOCOL=vision` checks the encoder and the image decoding against references made on the Mac
(`ios/WhittleBench/WhittleVisionCheck.m`).

`ios/ios_bench.py --only memory --model whittle-9b-WTG2_0.whittlebin --vision whittle-9b-vision.whittlebin` measures
the app's memory against iOS's limit with the vision tower beside the language model, set up as `tg_server`
sets them up, through a turn on a 640×480 and a 1600×1220 image (`ios/WhittleBench/WhittleVisionMemory.m`).
The model files are mapped and do not count toward the limit; the context's cache and the encoder's buffers
do. On the iPhone 17 Pro the app may take 3.53 GB: with the bf16 tower it used at most 1.06 GB at an 8k
context and 1.97 GB at 32k, and the float32 tower 1.03 GB at 8k.

## Testing: what to run and send back

Every run checks the engine against the reference Mac first, then measures, and every measuring run
includes energy per token: on a Mac the chip's, from `macmon` (the benches stop without it; `setup.sh`
installs it), and on an iPhone the whole phone's, from Instruments with the phone unplugged. When a run
finishes, zip its results folder and send it to whoever asked you to test; its `summary.md` is the readable
part and `csv/` has every number.

**Before you start.** Update and rebuild, even if you have tested before: `git pull`, then
`tools/device_bench/setup.sh` on a Mac (it rebuilds `tg_cli` and `tg_server`); the iPhone bench rebuilds its
app on every run. Put the files from [Model files](#model-files) in `~/whittle-bench/models/` and check them:
`whittle-9b-WTG2_0.whittlebin` for everything, `whittle-9b-vision.whittlebin` for the iPhone's memory step, and
`whittle-9b-WTG2_0.gguf` for llama.cpp.

**On a Mac** (any Apple-silicon Mac; M1–M4 Macs take a different prefill path from the M5, so they are the
most useful). Plug in, close other apps and leave the Mac alone while it measures. Set the energy mode in
**System Settings > Battery > Energy Mode** (Power Adapter): run step 2 in **Automatic**, and, on a Mac that
also offers **High Power** (some Pro and Max Macs; `pmset -g` lists `powermode`), run it again in High Power. Never Low Power,
which caps the GPU's clock: the bench refuses it. The mode moves both speed and energy per token (a higher
GPU clock decodes faster at more joules a token), so it is recorded with each run (see [Energy mode](#energy-mode)).

| | Command | About |
|---|---|---|
| 1 | `python3 tools/device_bench/tg_device_bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin --only parity` | 2 min (battery is fine) |
| 2 | `python3 tools/device_bench/tg_device_bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin --lookup 8` | 40–55 min on an M5 with a fan (more with the WTG1_0 file beside the model); 1–1.5 h on an M1–M4 Pro or Max; 5–6 h on a MacBook Air, which waits to cool |
| 3 | with 16 GB of memory or more: step 2 again with `--full` | about twice step 2 |

Step 1 should say `parity: PASS`; if it says FAIL, send the folder anyway. Step 2 serves chat with MTP off, 1
and 2 drafts, each with and without prompt lookup; decodes the energy protocol's subset of the copy-heavy, everyday
and coding-agent prompt sets (4, 8 and 4 prompts) with plain decoding, MTP 1, and MTP 2 with prompt lookup 8
(`--full-sets` for every prompt, `--all-drafting` for every arm, `--arms` to choose); measures one request's energy (a 64-token prompt, 512 generated); runs the standard bench
with the 16-bit KV cache and decode at depth with the 8-bit one too, with the WTG1_0 file (dense) as one more arm when
it is beside the model; and measures energy per token over a 1,024-token decode and over each served reply. Each
energy mode gets its own result folder (`..._automatic`, `..._high-power`), so run step 2 once in each. Step 3 adds 64k of context, first token at 16k and 32k, and the whole bench with the 8-bit cache.
On the same Mac, the GGUF on llama.cpp is measured by
[whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp)'s `scripts/whittle-bench.py` (its README).

**Energy against the references, on a Mac.** `tools/mac_energy/setup.sh` fetches the reference models and
builds; `tools/mac_energy/run_suite.sh` then runs the energy protocol: (A) a 1,024-token decode from a new chat,
every engine and model back to back, 2 rounds in alternating order, on every energy basis (models too big for the
GPU's memory budget are skipped and named); (B) the prompt sets' subset (4 copy-heavy, 8 everyday, 4 coding-agent;
thinking off, greedy, 256 tokens, prompts included), each model on its fastest backend: Whittle WTG2_0 (plain, MTP
1, MTP 2 + lookup 8) and WTG1_0 (plain) on `tg_server`, Ternary Bonsai 2 PQ2_0-MTP on PrismML's llama-server
(plain, mtp3, mtp3 + lookup), Bonsai 2 MLX on MLX Swift, Qwen MLX 4-bit and bf16 on mlx-lm. About 45 minutes
after step A on a base M5. `--full-sets` and `--all-drafting` give the wider versions. The headline energy bases
are CPU + GPU and CPU + GPU + ANE + DRAM; the Mac's system power and the power supply's input are supporting
data, counted only with the battery not charging: connect the charger straight to the Mac, no USB-C hub or dock.
Every result folder gets `csv/` rows from `tools/bench_csv.py`.

**On an iPhone** (set up once as in [iPhone](#iphone): Xcode, an Apple ID, Developer Mode). Set
**Auto-Lock** to **Never**, and before the first run let the Mac reach the phone without the cable: with the
phone plugged in, open Xcode's **Window > Devices and Simulators**, select the phone and tick **Connect via
network**, with the Mac and the phone on the same Wi-Fi. The energy step needs it.

| | Command | About |
|---|---|---|
| 1 | `python3 ios/iphone_bench.py --smoke` | 5 min (10 more the first time: the app and the model are copied) |
| 2 | `python3 ios/iphone_bench.py` | 40–50 min; about an hour with llama.cpp set up |

Step 1 should say `parity: PASS`. Step 2 runs the bench (decode at 4k, 16k and 32k with both KV caches), chat
prompts with MTP 0, 1 and 2, the per-stage decode profile, and the app's memory with the vision tower
(`--quick` stops decode at 4k; `--no-vision` skips memory). Stay nearby: at the end it asks you to **unplug
the phone** and press Enter, because iOS reports no battery drain on a cable. Energy comes out as battery
percent per 1,000 tokens, and as joules per token when the battery's capacity is known (the iPhone 17 Pro's
is built in; for another phone pass `--battery-wh` if you know its capacity in Wh). Energy is part of the
results: if it was skipped (no one at the prompt, `--no-energy`, or the phone still on its charger), `summary.md`
says so, and `python3 ios/iphone_bench.py --energy-only --out <the run's folder>` measures it on its own later,
with the phone unplugged, into the same folder. With
`ios/iphone_setup.sh --with-llama-cpp` done and the GGUF in `~/whittle-bench/models/`, step 2 also measures
the same model on llama.cpp on the phone, energy included.

**The KV cache.** The engine's default is the 8-bit cache (`WHITTLE_KV=f16` keeps 16-bit; see
[Settings](#settings)). The benches set it themselves, so leave `WHITTLE_KV` unset:

- parity runs with each cache, against the reference's run with the same cache;
- tg128, pp512, time to first token and energy use the 16-bit cache, as llama.cpp and MLX keep theirs, so the
  numbers compare;
- decode at depth runs with each cache, since that is where they differ;
- chat prompts (served on the Mac, generated on the iPhone) and the iPhone's memory step use the 8-bit default.

Every result row names its cache.

## iPhone

`ios/` is WhittleBench, an app that runs the engine's benches on an iPhone plugged into the Mac, driven
from the Mac. It measures; it has no chat screen. It is tested on the iPhone 17 Pro (A19 Pro, which runs
the same Metal kernels as an M5); the build targets iOS 17 or later, and phones with less memory are
untested.

1. **Set up the Mac (once).**
   - Install Xcode, the full app from the App Store (the command-line tools alone are not enough), and
     open it once. When it asks which platforms to install, include iOS (later: **Xcode > Settings >
     Components**). Then `sudo xcode-select -s /Applications/Xcode.app`.
   - Sign in to Xcode with an Apple ID (**Xcode > Settings > Accounts**), select the team, and create a
     signing certificate (**Manage Certificates... > + > Apple Development**). A free Apple ID works;
     an app it signs stops opening after 7 days, and the bench reinstalls it.
   - Install [Homebrew](https://brew.sh), then run `ios/iphone_setup.sh` and put the model in
     `~/whittle-bench/models/` (see [Model files](#model-files)).
2. **Prepare the phone (once).** Plug it in by cable, unlock it, and tap **Trust**. Turn on
   **Settings > Privacy & Security > Developer Mode** (the phone restarts). Set **Settings >
   Display & Brightness > Auto-Lock** to **Never** while measuring. Keep it on the cable: the first
   run copies the 2.5 GB model to it.
3. **Check it works (about 5 minutes):** `python3 ios/iphone_bench.py --smoke`. The first time, iOS
   refuses to open the app until you trust it (**Settings > General > VPN & Device Management**, your
   Apple ID, **Trust**); then run it again. Look for `parity: PASS`.
4. **Measure (40–50 minutes, about an hour with llama.cpp):** `python3 ios/iphone_bench.py`. Leave the phone unlocked, still and
   cool, and be there at the end to unplug it for energy. Each timed job waits for iOS to report the thermal
   state as nominal. Decode at depth runs to 32k
   with both KV caches (`--quick`: 4k only), and with a vision model in `~/whittle-bench/models/` the app's
   memory is measured with the vision tower beside the model (`--no-vision` skips it). Last, it asks you
   to unplug the phone for energy per token (`--no-energy` skips it; `--battery-wh WH` gives the
   battery's capacity for joules: the iPhone 17 Pro's, 16.56 Wh in regulatory filings, is built in; other
   phones' capacities differ by region, so pass yours). A run that skipped energy says so in `summary.md`:
   measure it later with `python3 ios/iphone_bench.py --energy-only --out <the run's folder>`, unplugged.
   `--workloads` adds the Mac bench's copy-heavy and everyday prompt sets with MTP off, 1 and 2 drafts
   (about 45 minutes more). With the WTG1_0 file (`whittle-9b-WTG1_0.whittlebin`, dense) beside the model, the
   run also checks it decodes the model's tokens exactly and measures it the same way, energy included
   (about 30 minutes more; `--no-dense` skips it).

**The same model on llama.cpp, on the same phone (optional).** `ios/iphone_setup.sh --with-llama-cpp`
also builds [whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp)'s `llama-bench` for iOS
(it clones the fork into `~/whittle-bench`; `--with-llama-cpp=DIR` builds a checkout you have). With the
model as a GGUF in `~/whittle-bench/models/` too (`whittle-9b-WTG2_0.gguf`), `iphone_bench.py` links
`llama-bench` into the app and adds a step: tg128, pp512, time to first token, decode at 4k and peak
memory on llama.cpp, each from the nominal thermal state, beside the engine's in `summary.md`.
`--no-llama` skips it.

Results land in `iphone_bench_<phone>_<date>/`, with `summary.md` the readable part and `csv/` every
number as a row (see [Results as CSV](#results-as-csv)). `ios/ios_bench.py` has every option for
running the steps by hand. `--by "Your Name"` sets who ran it (default: `git config user.name`, else the
Mac account's full name).

## Mac bench

```sh
tools/device_bench/setup.sh                                                            # once: macmon, tg_cli, tg_server
python3 tools/device_bench/tg_device_bench.py --model model.whittlebin --only parity   # 1. check: two minutes, battery is fine
python3 tools/device_bench/tg_device_bench.py --model model.whittlebin                  # 2. measure: 40–55 min on an M5 with a fan, on mains
```

Step 1 only checks the engine against the reference Mac and gives no numbers. It runs with the 8-bit KV cache
(the default) and with the 16-bit one (`WHITTLE_KV=f16`), each against the reference's run with the same cache.
Step 2 gives the numbers and
refuses to start on battery or in Low Power Mode, which caps the GPU's clock (turn it off in **System
Settings > Battery**, or `sudo pmset -a lowpowermode 0`).

#### Energy mode

macOS has up to three energy modes on mains power, in **System Settings > Battery > Energy Mode**:

| Mode | `pmset -g` | Which Macs | For the bench |
|---|---|---|---|
| Automatic | `powermode 0`, or `lowpowermode 0` | every Mac | run step 2 in it |
| High Power | `powermode 2` | only Macs whose `pmset -g` lists `powermode`: some with a Pro or Max chip, such as the M5 Pro MacBook Pro (the base M5 MacBook Pro has none) | run step 2 again in it, where offered |
| Low Power | `powermode 1`, or `lowpowermode 1` | every MacBook | refused: it caps the GPU's clock |

The mode sets the GPU's clock, and the clock sets both speed and energy per token. On an M5 Pro MacBook Pro,
v14247 decoded 58 tokens a second at 982 MHz and 0.25 J a token (19 Nov, as under Low Power Mode, before the
bench refused it), and 89 at 1,596 MHz and 0.40 J in High Power Mode (25 Nov): power rises faster than the
clock. To reproduce a published figure, use the mode its run names. The bench records the mode with the power
source (`AC Power; 100%; charged; Automatic`) in `device_bench.json`, `summary.md` and every CSV row's source.
On the command line, `sudo pmset -a powermode 0` (or `2`) sets it on a Mac with the three-way setting.

It checks parity against the reference Mac, serves chat requests through `tg_server` with MTP off,
1 and 2 drafts, decodes three prompt sets (`tools/device_bench/workloads.json`; by default the energy protocol's
subset, 4 copy-heavy prompts, 8 everyday ones (one per category) and 4 coding-agent turns, `--full-sets` for all
12, 64 and 22; thinking off, greedy, 256 tokens each) with plain decoding, MTP 1, and MTP 2 with prompt lookup 8
(`--all-drafting`: MTP off, 1 and 2, each with lookup too), measures one request's energy the way other ternary-model reports do on a Mac (a 64-token prompt and
512 generated tokens, five times; CPU + GPU power, and with DRAM added), and runs the standard bench, with the
WTG1_0 file (dense, `whittle-9b-WTG1_0.whittlebin`, if it is beside the model, or `--dense`) as one more arm after a
check that its greedy output equals the model's token for token (`--no-dense` skips it) (`tools/tg_bench_std.py`: tg128, pp512, time to first
token from 128 to 4k tokens, decode at depth, energy per token from `macmon`, `brew install
macmon`). Plug in and leave the Mac alone while it runs. Results land in
`device_bench_<Mac>_<date>/`: `summary.md` to read, `csv/` for the numbers. The time depends on how long the
GPU takes to cool below 50 C before each measurement (about 40–55 minutes on an idle M5 MacBook Pro with `--lookup 8`, 4–5 hours on a MacBook Air, which
has no fan). The bench measures with the 16-bit KV cache, then decode at depth again
with the 8-bit one, the default; served chat uses the default. `--full` adds 64k of context, first token at
16k and 32k, the MLPerf pairs and the whole bench with the 8-bit cache. `--lookup 8` also serves each MTP setting with prompt lookup on
(`tg_server --lookup 8`, `--lookup-draft K` to change its draft length), beside the plain arms, with each
prompt's rate (lookup pays on the copy prompt) and lookup's own accepted drafts, and parity then checks that
MTP 2 with lookup keeps MTP off's tokens. `--smoke --allow-battery` runs every step briefly, to check the tool
itself rather than to measure. Running it again into the same folder (after plugging in, say) adds to it,
and the CSVs keep each measurement whose own run was on mains.

Before each set of measurements the bench checks that the Mac is idle (the chip under 2 W with nothing of
ours running). If it isn't, the numbers are still measured but flagged BUSY in `summary.md` and kept out of
the CSVs, and the log names the processes using the most CPU: close them and run again. A context too long
for the Mac's memory (32k on 8 GB) is reported as not measured, and the rest of the bench carries on.

## MLX bench

The same model as an MLX folder (`whittle-9b-mlx`, see [Model files](#model-files)) runs on stock
`mlx-lm` with `trust_remote_code`: its model code ships in the folder. The bench measures it twice,
with Whittle's MLX kernels (the default) and on stock MLX operations only (`WHITTLE_MLX_STOCK=1`), the
like-for-like comparison with other MLX packs. It needs Python 3.11 or newer (`setup.sh` finds one, or
says to `brew install python@3.12`).

```sh
tools/mlx_bench/setup.sh                                  # once: ~/whittle-bench/venv-mlx with mlx 0.32.4, mlx-lm 0.32.2; macmon
~/whittle-bench/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx --smoke   # minutes
~/whittle-bench/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx           # 5-10 min on an M5, on mains
```

It checks parity first (the argmax over the engine's fixed text and a greedy chat reply, against the
engine's reference for the same weights; MLX sums in its own order, so it passes within 2 positions
rather than bit for bit). Then, for each version, in a fresh process each: tg128, time to first token
from 128 to 4k tokens (pp512 from the 512-token prompt), decode at 4k (`--full`: 16k and 32k), peak
memory, and energy per token with `macmon`. Results land in `mlx_bench_<Mac>_<date>/`, with the
settings ending in `, MLX` and `, MLX stock`.

### MLX Swift

The folder also runs on MLX Swift (`mlx-swift-lm`, Apple's MLX for Swift apps on the Mac and iPhone): its
`WhittleQwen35.swift` is the same model, with the same Metal kernels. `mlx_swift/` builds it with a bench
binary, and `--runtime swift` runs the same parity check and the same measurements through it. It needs Xcode
(the App Store's) for the build:

```sh
tools/mlx_bench/setup.sh --swift                          # once: the venv as above, then builds mlx_swift/ (a few minutes)
~/whittle-bench/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx --runtime swift --smoke
~/whittle-bench/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx --runtime swift
```

Every measurement runs mlx-lm's `stream_generate` loop in Swift with the same prompts, except that the prompt
prefills in `mlx-swift-lm`'s 512-token steps, as a Swift app does (mlx-lm uses 2,048). Results land in
`mlx_bench_<Mac>_<date>_swift/`, with the settings ending in `, MLX Swift` and `, MLX Swift stock`.

To use the model in an app, add `mlx_swift/Sources/WhittleMLX/WhittleQwen35.swift` (or the folder's copy) to a
target that depends on `mlx-swift-lm`'s `MLXLLM`, call `await WhittleMLX.register()` once, and load the folder
with `LLMModelFactory.shared.loadContainer(from:using:)`; generate with `WhittleMLX.cardParameters()` (the model
card's sampling, presence penalty included). On the M5 and A19 Pro, mlx-swift 0.33.0 fails to build
one attention kernel at run time (fixed in MLX by ml-explore/mlx#4903): the Whittle model works around it, and
other Qwen3.5 models load fine but crash on a prefill step of 1,024 tokens or more, so keep
`mlx-swift-lm`'s default of 512 for them.

### Images on MLX

An MLX folder made with the vision tower carries it beside the text model: `vision.safetensors` (Qwen3.5-9B's
tower, bf16, the same tensors as `whittle-9b-vision.whittlebin`), `preprocessor_config.json`,
`video_preprocessor_config.json` and the tower's config in `config.json`. `mlx-vlm` (0.7.8) loads such a folder
for images and text: the folder's `whittle_qwen3_5.py` puts mlx-vlm's Qwen3.5 tower and image handling around the
same ternary language model and kernels, so its text tokens are mlx-lm's. `mlx-lm` and MLX Swift read only
`model.safetensors`: they never load the tower, and run as above with or without it.

```sh
tools/mlx_bench/setup.sh --vision                         # once: the venv as above, plus mlx-vlm 0.7.8
~/whittle-bench/venv-mlx/bin/python tools/vision_bench.py --name whittle_mlx mlx ~/whittle-bench/models/whittle-9b-mlx
```

`tools/vision_bench.py` (see [Images](#images)) then times an image on mlx-vlm as it does on `tg_server`, with the
same prompts.

## Results as CSV

All three benches (the Mac, the iPhone and MLX) end by writing `csv/` in their results folder
(`tools/bench_csv.py <folder>` redoes it for an older one):

| File | One row per | Value |
|---|---|---|
| `throughput.csv` | decode (tg128, at a depth, served or chat requests) and prefill (pp512) | tok/s |
| `ttft.csv` | prompt length | time to first token, ms |
| `energy.csv` | decode run | J per generated token |
| `memory.csv` | context | GB: the model file (mapped and read in place by the GPU, or for MLX loaded), and the process's peak memory footprint |
| `device.csv` | run | the device's spec: chip, CPU and GPU cores, RAM, GPU memory budget, OS, power state, the engine commit, the model file's sha256, the parity result |

Every row names the device, the setting, the engine and commit, where the number came from (`source`,
with the device's spec in words), the date (`at`) and who ran it (`by`), so rows from different people
and machines can be appended to one table. Smoke checks and runs on battery give no measurement rows.

## Settings

| Variable | Effect |
|---|---|
| `WHITTLE_KV=f16` | 16-bit KV cache. The default is 8-bit (llama.cpp's q8_0 layout): half the cache's memory, faster decode from 4k of context, next-token KL under 0.002 nats against 16-bit |
| `WHITTLE_TG_MM=0` | prefill on the bit-plane GEMM instead of the matrix units (the M1–M4 path) |
| `WHITTLE_FA_MM=0` | prefill attention on the simdgroup flash attention instead of the matrix units |
| `WHITTLE_TG_PROFILE=1` | GPU milliseconds per decode stage (`=2` also times the FFN's coders, the norm and SiLU·up, on their own) |
| `WHITTLE_TG_TIMING=1` | each decode step's wall time against the GPU's own time, and the host's time between steps, averaged every 64 steps |
| `WHITTLE_TG_GEMV=auto\|speed\|R1xCH1,RVxCHV` | the decode GEMV's shape. `auto` (the default) is `2x4,2x1` on the M5, `4x1,2x1` on the M5 Max and `1x4,2x1` elsewhere: on the M5 and M5 Max that decodes within about 1.5% of `1x4` for about 15% less CPU + GPU energy a token. `speed` is `1x4,2x1` everywhere. Any shape gives the same output; on an M5 Max `1x4,1x1` makes MTP 2 to 4% faster for 4 to 7% more energy a token |
| `WHITTLE_DENSE=1` | experimental: the one-row decode GEMVs read the weights as dense trits (5 a byte, 18% fewer bytes), repacked at load; the same output bit for bit, about 14% faster plain decode on an M5, but 1.7 GB more memory, since the prefill GEMMs and the multi-row verify still read the bit masks. `=2` uses dense trits for every GEMV pass (slower MTP). On iOS, where that memory counts against the app's limit, the repack runs only if 2 GB stays free beside it (`WHITTLE_DENSE_HEADROOM_GB` lowers this for a short-context benchmark). A WTG1_0 file ([Model files](#model-files)) needs no repack and ignores it |
| `WHITTLE_DELTANET_SNAP_CAP=N` | rollback depth of a session made with `whittle_session_new` (default 32) |

## Layout

| Path | What |
|---|---|
| `whittle_engine.{c,h}` | loader, CPU path, session API (KV cache, DeltaNet state, rollback ring, MTP) |
| `whittle_engine_metal.{m,h}` | the Metal backend and its kernels |
| `whittle_tg_fa.metal` | prefill flash attention (from llama.cpp, MIT) |
| `whittle_gen.{c,h}` | sampler and MTP speculative decoding |
| `whittle_bpe.c`, `whittle_unicode.h` | byte-level BPE tokeniser |
| `tg_cli.c`, `tg_server.c`, `tg_tools.c`, `tg_ui.html` | command-line tool, server, its built-in tools, chat UI |
| `ios/` | WhittleBench and its drivers |
| `tests/` | server checks through the OpenAI client (`tg_server_test.py`), the chat UI in a browser (`tg_ui_e2e.mjs`), soak and adversarial probes (`tg_soak.py`, `tg_probe.py`), sampled-MTP exactness (`tg_mtp_dist.py`) |
| `tools/` | `make demo`'s script, the Mac bench, the MLX bench (`mlx_bench/`), their setup, the CSV writer (`bench_csv.py`) and the build helpers |
| `mlx_swift/` | the MLX folder's model for MLX Swift (`WhittleQwen35.swift`) and the bench's Swift binary (`setup.sh --swift`) |

## Licence

Apache-2.0 (`LICENSE`). Parts derived from llama.cpp are under its MIT licence; see `NOTICE`.
