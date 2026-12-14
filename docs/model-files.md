# Model files

Whittle 9B is a ternary vision-language model. It is published on Hugging Face in three repositories:

| Repository | For | Files |
|---|---|---|
| [literal-labs/whittle-9b](https://huggingface.co/literal-labs/whittle-9b) | this engine and [whittle-web](https://github.com/literal-labs/whittle-web) | `.whittlebin` files and `SHA256SUMS` |
| [literal-labs/whittle-9b-gguf](https://huggingface.co/literal-labs/whittle-9b-gguf) | [whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp) | the GGUF, the vision tower as `mmproj` files, and `SHA256SUMS` |
| [literal-labs/whittle-9b-mlx](https://huggingface.co/literal-labs/whittle-9b-mlx) | MLX (see [MLX](mlx.md)) | the MLX folder, text only |

The tools look for models in `~/models/whittle/` by default, so the guides put them there. Set
`WHITTLE_MODELS` to use another folder (see [Where files go](settings.md#where-files-go)).

## Download

Whittle 9B is gated: open its [Hugging Face page](https://huggingface.co/literal-labs/whittle-9b), accept
the licence, then log in once with `hf auth login`.

Then download the files you want with the Hugging Face CLI. For example, the engine's model, the vision
tower and the checksums:

```sh
hf download literal-labs/whittle-9b config.json whittle-9b-WTG2_0.whittlebin whittle-9b-vision.whittlebin SHA256SUMS --local-dir ~/models/whittle
```

The engine needs one of the two model files. The rest are optional. `config.json` is a small file that lists the model files; fetching it is how Hugging Face counts a download.

| File | Size | For | sha256 |
|---|---|---|---|
| `whittle-9b-WTG2_0.whittlebin` | 2.47 GB | this engine; prefills faster and uses less energy on a Mac | `e3bf5b44a31e83d4e51e7d5d8ba9ba1b0f0fb0be93b12f9921b90a371e7e8969` |
| `whittle-9b-WTG1_0.whittlebin` | 2.08 GB | this engine; the smallest file, decodes faster, and the better choice on an iPhone or when memory is tight ([see below](#the-wtg1_0-file)) | `3636a8dfe69df6a524eb8762d31a81b0817c63e3b189da159727959f6a1462f7` |
| `whittle-9b-vision.whittlebin` | 0.91 GB | images on this engine (optional; see [Images](images.md)). Qwen3.5-9B's vision tower in bf16 | `953270e0b35983e3b99d8e24e384659b93f2b6c3b2ef2035b07fae2850802fcd` |

Check what you downloaded against `SHA256SUMS`. `--ignore-missing` skips the files you left out:

```sh
cd ~/models/whittle && shasum -a 256 -c --ignore-missing SHA256SUMS
```

## Files for other runtimes

These are optional, for comparing the engine with other runtimes.

| Repository | File | Size | For |
|---|---|---|---|
| literal-labs/whittle-9b-gguf | `whittle-9b-WTG2_0.gguf` | 2.53 GB | whittle-llama.cpp, and the llama.cpp step of the [iPhone bench](iphone.md) |
| literal-labs/whittle-9b-gguf | `mmproj-whittle-9b-bf16.gguf` | 0.92 GB | images on whittle-llama.cpp (`--mmproj`), and the llama-server comparison in `tools/vision_bench.py` |
| literal-labs/whittle-9b-gguf | `mmproj-whittle-9b-q8_0.gguf` | 0.62 GB | the same vision tower, 8-bit |
| literal-labs/whittle-9b-mlx | the MLX folder | 2.64 GB | stock `mlx-lm` and MLX Swift (see [MLX](mlx.md)) |

Download the GGUF beside the `.whittlebin` files, where the iPhone bench looks for it, and check it. The
GGUF repository has its own `SHA256SUMS`, so this checks the one file by its hash rather than download a
second `SHA256SUMS` over the first:

```sh
hf download literal-labs/whittle-9b-gguf whittle-9b-WTG2_0.gguf --local-dir ~/models/whittle
cd ~/models/whittle && echo "d3e817ae860c8cd877e34a308bb149be36cc2cca26a105c1e449a1aff32d4a77  whittle-9b-WTG2_0.gguf" | shasum -a 256 -c -
```

The MLX folder goes in its own folder:

```sh
hf download literal-labs/whittle-9b-mlx --local-dir ~/models/whittle/whittle-9b-mlx
```

The engine does not use the `mmproj` files.
[whittle-llama.cpp's README](https://github.com/literal-labs/whittle-llama.cpp#the-model) has more on them.

## The two ternary formats

Whittle 9B's ternary weights come in two formats:

- WTG2_0 stores each weight as one bit in a P mask and one bit in an N mask, so 2 bits a weight. This is
  the main format, and the one the GGUF uses.
- WTG1_0 stores dense trits, five to a byte, which is about 1.6 bits a weight.

Some older copies of these files have other names: `whittle-9b.whittlebin`, `whittle-9b-dense.whittlebin`
and `whittle-9b-WTG.gguf`. The contents and checksums are the same, and the scripts in this repository
accept either name.

## The WTG1_0 file

The WTG1_0 file is whittlebin version 2. You can download it, or make it from the WTG2_0
file. The script repacks every ternary linear layer to dense trits without losing anything:

```sh
python3 tools/whittlebin_dense.py whittle-9b-WTG2_0.whittlebin whittle-9b-WTG1_0.whittlebin
```

The engine reads it in place like any other file and produces the same tokens, bit for bit, as the WTG2_0
file. Each pass reads 18% fewer weight bytes. The decode and verify GEMVs and the matrix-unit prefill GEMM
decode the trits as they read them; the other prefill GEMMs first unpack a layer to bit masks in a 13 MB
scratch buffer.

Measured against the WTG2_0 file:

| | M5 Mac | iPhone 17 Pro |
|---|---|---|
| Plain decode | about 14% faster | about 13% faster (also at a 4k context) |
| MTP with 1 draft | about 13% faster | about 10% faster |
| MTP with 2 drafts | about the same | about 4% slower |
| 512-token prefill | about 8% slower | about 12% slower |

Prefill is limited by arithmetic rather than by memory reads, so unpacking the trits costs more there than
the smaller reads save.

## Notes

The benchmarks' parity references are for exactly these files. Any other file reports "no reference".

The GGUF and the MLX folder carry the model's sampling defaults (temperature 1.0, top-p 0.95, top-k 20).
`mlx-lm` still samples greedily unless you pass them, as the MLX folder's README shows. See
[Sampling](sampling.md).
