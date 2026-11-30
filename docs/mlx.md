# MLX

Whittle 9B also comes as an MLX folder, published as its own Hugging Face repository,
[literal-labs/whittle-9b-mlx](https://huggingface.co/literal-labs/whittle-9b-mlx) (2.64 GB, text only). It
runs on stock `mlx-lm` with `trust_remote_code`, because its model code ships inside the folder. It also
runs on MLX Swift and, in a folder that includes the vision tower, on `mlx-vlm`.

Whittle 9B is gated: open its Hugging Face page, accept the licence, then log in once with
`hf auth login`. Then download the folder:

```sh
hf download literal-labs/whittle-9b-mlx --local-dir ~/models/whittle/whittle-9b-mlx
```

The folder's `generation_config.json` holds the model card's temperature, top-p and top-k, but `mlx-lm`
still samples greedily unless you pass them, and greedy decoding loops in thinking mode. See
[Sampling](sampling.md).

## MLX bench

The bench measures the folder twice: with Whittle's MLX kernels (the default), and with stock MLX
operations only (`WHITTLE_MLX_STOCK=1`), which is the like-for-like comparison with other MLX models. It
needs Python 3.11 or newer; `setup.sh` finds one or tells you to `brew install python@3.12`.

```sh
# Once: creates ~/.whittle/venv-mlx with mlx 0.32.4 and mlx-lm 0.32.2, and installs macmon
tools/mlx_bench/setup.sh

# A quick check, in minutes
~/.whittle/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/models/whittle/whittle-9b-mlx --smoke

# The measurement: 5 to 10 minutes on an M5, on mains power
~/.whittle/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/models/whittle/whittle-9b-mlx
```

It checks parity first: the argmax over the engine's fixed text and a greedy chat reply, against the
engine's reference for the same weights. MLX adds in its own order, so it passes within 2 positions rather
than bit for bit.

Then, for each version and in a fresh process each time, it measures tg128, time to first token from 128
to 4k tokens (pp512 comes from the 512-token prompt), decode at 4k (`--full` adds 16k and 32k), peak memory,
and energy per token with `macmon`. Results land in `results/mlx_bench_<Mac>_<date>/`, with settings ending in
`, MLX` and `, MLX stock` (see [Results as CSV](benchmarks.md#results-as-csv)).

## MLX Swift

The folder also runs on MLX Swift (`mlx-swift-lm`, Apple's MLX for Swift apps on the Mac and iPhone).
`WhittleQwen35.swift` is the same model, with the same Metal kernels. `mlx_swift/` builds it with a bench
binary, and `--runtime swift` runs the same parity check and measurements through it. The build needs the
full Xcode app.

```sh
# Once: the venv as above, then builds mlx_swift/ (a few minutes)
tools/mlx_bench/setup.sh --swift

~/.whittle/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/models/whittle/whittle-9b-mlx --runtime swift --smoke
~/.whittle/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/models/whittle/whittle-9b-mlx --runtime swift
```

Every measurement runs mlx-lm's `stream_generate` loop in Swift with the same prompts. The one difference
is that the prompt prefills in `mlx-swift-lm`'s 512-token steps, as a Swift app does, where mlx-lm uses
2,048. Results land in `results/mlx_bench_<Mac>_<date>_swift/`, with settings ending in `, MLX Swift` and
`, MLX Swift stock`.

### Use the model in your app

1. Add `mlx_swift/Sources/WhittleMLX/WhittleQwen35.swift` (or the folder's copy) to a target that depends
   on `mlx-swift-lm`'s `MLXLLM`.
2. Call `await WhittleMLX.register()` once.
3. Load the folder with `LLMModelFactory.shared.loadContainer(from:using:)`.
4. Generate with `WhittleMLX.cardParameters()`, the model card's sampling with the presence penalty
   included (`cardParameters(thinking: false)` with thinking off).

On the M5 and A19 Pro, mlx-swift 0.33.0 fails to build one attention kernel at run time (fixed in MLX by
ml-explore/mlx#4903). The Whittle model works around it. Other Qwen3.5 models load but crash on a prefill
step of 1,024 tokens or more, so keep `mlx-swift-lm`'s default step of 512 for them.

## Images on MLX

The published MLX folder is text only. An MLX folder made with the vision tower carries it beside the
text model: `vision.safetensors`
(Qwen3.5-9B's tower in bf16, the same tensors as `whittle-9b-vision.whittlebin`),
`preprocessor_config.json`, `video_preprocessor_config.json`, and the tower's settings in `config.json`.

`mlx-vlm` 0.7.8 loads such a folder for images and text. The folder's `whittle_qwen3_5.py` wraps mlx-vlm's
Qwen3.5 tower and image handling around the same ternary language model and kernels, so its text tokens
match mlx-lm's. `mlx-lm` and MLX Swift read only `model.safetensors`, never load the tower, and work the
same with or without it.

```sh
# Once: the venv as above, plus mlx-vlm 0.7.8
tools/mlx_bench/setup.sh --vision

~/.whittle/venv-mlx/bin/python tools/vision_bench.py --name whittle_mlx mlx ~/models/whittle/whittle-9b-mlx
```

`tools/vision_bench.py` then times an image on mlx-vlm as it does on `tg_server`, with the same prompts
(see [Images](images.md#comparing-runtimes)).
