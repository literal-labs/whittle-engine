# Settings

The engine reads these environment variables when it loads a model.

| Variable | Effect |
|---|---|
| `WHITTLE_KV=f16` | Use a 16-bit KV cache. The default is 8-bit (llama.cpp's q8_0 layout), which halves the cache's memory and decodes faster from 4k of context, with a next-token KL under 0.002 nats against 16-bit |
| `WHITTLE_TG_MM=0` | Run prefill on the bit-plane GEMM instead of the matrix units (the M1 to M4 path) |
| `WHITTLE_FA_MM=0` | Run prefill attention on the simdgroup flash attention instead of the matrix units |
| `WHITTLE_TG_PROFILE=1` | Print GPU milliseconds per decode stage. `=2` also times the FFN's coders, the norm and SiLU·up on their own |
| `WHITTLE_TG_TIMING=1` | Print each decode step's wall time against the GPU's own time, and the host's time between steps, averaged every 64 steps |
| `WHITTLE_TG_GEMV=auto\|speed\|R1xCH1,RVxCHV` | Set the decode GEMV's shape. `auto` (the default) is `2x4,2x1` on the M5, `4x1,2x1` on the M5 Max and `1x4,2x1` elsewhere. On the M5 and M5 Max this decodes within about 1.5% of `1x4` for about 15% less CPU and GPU energy a token. `speed` is `1x4,2x1` everywhere. Every shape gives the same output. On an M5 Max, `1x4,1x1` makes MTP decoding 2 to 4% faster for 4 to 7% more energy a token |
| `WHITTLE_DENSE=1` | Experimental: the one-row decode GEMVs read the weights as dense trits (5 a byte, 18% fewer bytes), repacked at load. The output is the same bit for bit and plain decode is about 14% faster on an M5, but it takes 1.7 GB more memory, because the prefill GEMMs and the multi-row verify still read the bit masks. `=2` uses dense trits for every GEMV pass (slower MTP). On iOS, where that memory counts against the app's limit, the repack runs only if 2 GB stays free beside it (`WHITTLE_DENSE_HEADROOM_GB` lowers this for a short-context benchmark). A WTG1_0 file ([Model files](model-files.md#the-wtg1_0-file)) needs no repack and ignores this setting |
| `WHITTLE_DELTANET_SNAP_CAP=N` | The rollback depth of a session made with `whittle_session_new` (default 32) |
| `WHITTLE_VISION_PRECISION=f32` | Use the float32 image encoder (see [Images](images.md#encoder-precision)) |

`make demo` also reads `MODEL` (the model file) and `WHITTLE_PORT` (the server's port). The MLX bench
reads `WHITTLE_MLX_STOCK=1` (see [MLX](mlx.md)).

## Where files go

The tools keep files in two folders, and each has an environment variable to move it:

| Variable | Default | What goes there |
|---|---|---|
| `WHITTLE_MODELS` | `~/models/whittle` | Model files. The tools look here when you do not give a model path |
| `WHITTLE_HOME` | `~/.whittle` | Work files: the MLX Python environment (`venv-mlx/`), pinned tools such as `bin/macmon`, cloned sources (`src/`), and results of the Mac energy suite and the image bench (`results/`) |

The Mac, iPhone and MLX benches write their results to `results/` inside this repository, which git
ignores.
