# Model files

Whittle 9B, a ternary vision-language model, and its extra files are on [Hugging Face](https://huggingface.co/literal-labs/whittle-9b). The
engine needs only the first file below. The rest are optional.

The tools look for models in `~/models/whittle/` by default, so the guides put them there. Set
`WHITTLE_MODELS` to use another folder (see [Where files go](settings.md#where-files-go)).

Download the files you want with the Hugging Face CLI, for example the engine's model, the vision tower
and the checksums:

```sh
hf download literal-labs/whittle-9b whittle-9b-WTG2_0.whittlebin whittle-9b-vision.whittlebin SHA256SUMS --local-dir ~/models/whittle
```

| File | Size | For | sha256 |
|---|---|---|---|
| `whittle-9b-WTG2_0.whittlebin` | 2.47 GB | this engine, on a Mac or an iPhone | `e3bf5b44a31e83d4e51e7d5d8ba9ba1b0f0fb0be93b12f9921b90a371e7e8969` |
| `whittle-9b-WTG1_0.whittlebin` | 2.08 GB | the same weights packed tighter, for this engine (optional and experimental; [see below](#the-wtg1_0-file)) | `3636a8dfe69df6a524eb8762d31a81b0817c63e3b189da159727959f6a1462f7` |
| `whittle-9b-vision.whittlebin` | 0.91 GB | images on this engine (optional; see [Images](images.md)). Qwen3.5-9B's vision tower in bf16 | `953270e0b35983e3b99d8e24e384659b93f2b6c3b2ef2035b07fae2850802fcd` |
| `whittle-9b-WTG2_0.gguf` | 2.53 GB | [whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp) (optional) | `d3e817ae860c8cd877e34a308bb149be36cc2cca26a105c1e449a1aff32d4a77` |
| `whittle-9b-mlx/` (a folder) | 2.66 GB | MLX through stock `mlx-lm` (optional; see [MLX](mlx.md)) | `model.safetensors`: `a1e171e0d16573382d0197b6f44e2e090e292baa82131d36b657074171f7eecb` |

Check what you downloaded against the `SHA256SUMS` files published beside them. `--ignore-missing`
skips the optional files you left out, and the MLX folder has its own list:

```sh
cd ~/models/whittle && shasum -a 256 -c --ignore-missing SHA256SUMS
cd ~/models/whittle/whittle-9b-mlx && shasum -a 256 -c SHA256SUMS
```

The model page also has the vision tower as `mmproj` GGUF files, for images on whittle-llama.cpp
(`--mmproj`) and for the llama-server comparison in `tools/vision_bench.py`. This engine does not use
them. [whittle-llama.cpp's README](https://github.com/literal-labs/whittle-llama.cpp#the-model) lists
them with their checksums.

## The two ternary formats

Whittle 9B's ternary weights come in two formats:

- WTG2_0 stores each weight as one bit in a P mask and one bit in an N mask, so 2 bits a weight. This is
  the main format, and the one the GGUF uses.
- WTG1_0 stores dense trits, five to a byte, which is about 1.6 bits a weight.

Some older copies of these files have other names: `whittle-9b.whittlebin`, `whittle-9b-dense.whittlebin`
and `whittle-9b-WTG.gguf`. The contents and checksums are the same, and the scripts in this repository
accept either name.

## The WTG1_0 file

The WTG1_0 file is experimental (whittlebin version 2). You can download it, or make it from the WTG2_0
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
