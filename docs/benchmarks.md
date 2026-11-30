# Measure your own device

The benchmarks in this repository measure Whittle 9B's speed, memory and energy per token on your own Mac
or iPhone. Every run first checks that your device produces the same output as the reference Mac (the
parity check), then measures. Energy comes from `macmon` on a Mac (the chip's power) and from
Instruments on an iPhone (the whole phone's).

Each run writes a results folder under `results/` in this repository, for example
`results/device_bench_<Mac>_<date>/`; `--out` puts it elsewhere. `summary.md` in it is the readable report,
and `csv/` holds every number (see [Results as CSV](#results-as-csv)).

This page covers the Mac. For an iPhone, see [iPhone](iphone.md); for MLX, see [MLX](mlx.md).

## Before you start

1. Update and rebuild: `git pull`, then `tools/device_bench/setup.sh`. The script installs `macmon` and
   rebuilds `tg_cli` and `tg_server`.
2. Put `whittle-9b-WTG2_0.whittlebin` in `~/models/whittle/` and check it (see
   [Model files](model-files.md)).
3. Plug the Mac in, close other apps, and leave it alone while it measures.
4. Choose the energy mode (see [Energy mode](#energy-mode)). Run once in Automatic and, if your Mac
   offers it, once more in High Power. Never use Low Power, which the bench refuses.

M1 to M4 Macs take a different prefill path from the M5, so results from them are especially useful.

## Run it

| Step | Command | How long |
|---|---|---|
| 1. Check | `python3 tools/device_bench/tg_device_bench.py --model ~/models/whittle/whittle-9b-WTG2_0.whittlebin --only parity` | 2 minutes; battery is fine |
| 2. Measure | `python3 tools/device_bench/tg_device_bench.py --model ~/models/whittle/whittle-9b-WTG2_0.whittlebin --lookup 8` | 25 to 35 minutes on an M5 with a fan (longer with the WTG1_0 file beside the model); 1 to 1.5 hours on an M1 to M4 Pro or Max; 5 to 6 hours on a MacBook Air, which waits to cool |
| 3. More (16 GB of memory or more) | step 2 again with `--full` | about twice step 2 |

Step 1 should print `parity: PASS`. It only checks the engine and gives no numbers. It runs with the 8-bit
KV cache (the default) and with the 16-bit one, each against the reference's run with the same cache.

Step 2 gives the numbers. It refuses to start on battery or in Low Power Mode. Each energy mode gets its
own results folder (`..._automatic`, `..._high-power`).

## What step 2 measures

- Parity against the reference Mac.
- Chat requests served through `tg_server` with MTP off, 1 draft and 2 drafts.
- Three prompt sets from `tools/device_bench/workloads.json`: copy-heavy prompts, everyday prompts in 8
  categories, and coding-agent turns. By default the bench runs the energy protocol's subset of them (4
  copy-heavy, 8 everyday with one per category, and 4 coding-agent) with three drafting arms: plain
  decoding, MTP with 1 draft, and MTP with 2 drafts plus prompt lookup 8. Each prompt runs greedy, with
  thinking off, for 256 tokens.
- One request's energy, measured the way other ternary-model reports do on a Mac: a 64-token prompt and 512
  generated tokens, five times, as CPU and GPU power, and again with DRAM added.
- The standard bench (`tools/tg_bench_std.py`): tg128, pp512, time to first token from 128 to 4k tokens,
  decode at depth, and energy per token over a 1,024-token decode.
- The WTG1_0 file as one more arm, if it is beside the model (or with `--dense`), after checking that its
  greedy output matches the model's token for token. `--no-dense` skips it.

With `--lookup 8`, each MTP setting is also served with prompt lookup on (`tg_server --lookup 8`;
`--lookup-draft K` changes its draft length). The report shows each prompt's rate and how many lookup
drafts were accepted; lookup pays off most on the copy-heavy prompts. Parity then also checks that MTP 2
with lookup gives the same tokens as MTP off.

Options for the prompt sets:

| Option | What it does |
|---|---|
| `--full-sets` | Run every prompt: 12 copy-heavy, 64 everyday and 22 coding-agent |
| `--all-drafting` | Run every drafting arm: MTP off, 1 and 2, each with prompt lookup too |
| `--arms` | Choose the arms, as a comma list of `plain`, `mtpK`, `plain_lookupM` and `mtpK_lookupM` |
| `--no-drafting` | Run the plain arm only |
| `--backend` | Run the prompt sets on another runtime: `mlx-swift` or `mlx-lm` (an MLX folder as `--model`), or `llama-server` (a GGUF as `--model`, with `--server` for the binary) |

`--full` adds a 64k context, time to first token at 16k and 32k, the MLPerf pairs, and the whole bench
with the 8-bit cache.

`--smoke --allow-battery` runs every step briefly. Use it to check the tool works, not to measure.

## The KV cache in the benchmarks

The engine's default is the 8-bit KV cache. The benches choose the cache themselves, so leave
`WHITTLE_KV` unset:

- parity runs with each cache, against the reference's run with the same cache;
- tg128, pp512, time to first token and energy use the 16-bit cache, as llama.cpp and MLX do, so the
  numbers compare;
- decode at depth runs with each cache, since that is where they differ;
- chat prompts use the 8-bit default.

Every result row names its cache.

## Energy mode

macOS has up to three energy modes on mains power, under System Settings > Battery > Energy Mode:

| Mode | `pmset -g` shows | Which Macs | For the bench |
|---|---|---|---|
| Automatic | `powermode 0` or `lowpowermode 0` | every Mac | run step 2 in it |
| High Power | `powermode 2` | only Macs whose `pmset -g` lists `powermode`: some Pro and Max chips, such as the M5 Pro MacBook Pro (the base M5 MacBook Pro has none) | run step 2 again in it, where offered |
| Low Power | `powermode 1` or `lowpowermode 1` | every MacBook | refused, because it caps the GPU's clock |

The mode sets the GPU's clock, and the clock sets both speed and energy per token. On an M5 Pro MacBook
Pro, the engine decoded 58 tokens a second at 982 MHz and 0.25 J a token with the clock capped as in Low Power Mode, and 89
tokens a second at 1,596 MHz and 0.40 J a token in High Power: power rises faster than the clock. To
reproduce a published figure, use the mode its run names.

The bench records the mode with the power source (for example `AC Power; 100%; charged; Automatic`) in
`device_bench.json`, `summary.md` and every CSV row. On the command line, `sudo pmset -a powermode 0`
(or `2`) sets it on a Mac with the three-way setting, and `sudo pmset -a lowpowermode 0` turns Low Power
Mode off.

## While it runs

The time depends on how long the GPU takes to cool below 50 °C before each measurement. Before each set
of measurements, the bench checks that the Mac is idle (the chip under 2 W, with no bench process
running). If it is not, the numbers are still measured but flagged BUSY in `summary.md` and left out of
the CSVs, and the log names the processes using the most CPU. Close them and run again.

A context too long for the Mac's memory (32k on an 8 GB Mac) is reported as not measured, and the rest of
the bench carries on.

Running the bench again into the same folder (after plugging in, say) adds to it. The CSVs keep each
measurement whose run was on mains.

## Energy against other models

`tools/mac_energy/` measures Whittle's energy beside other open models of the same size on your Mac:
Ternary Bonsai 2 (GGUF on PrismML's llama.cpp, and MLX), and Qwen3.5-9B as 4-bit and bf16 MLX and as GGUF.
`setup.sh` installs nothing system-wide. It puts its tools, Python environment and sources under
`~/.whittle`, and fetches the reference models from Hugging Face at pinned revisions into
`~/models/whittle/` (about 85 GB; `--no-models` skips them). It checks every file against
`tools/mac_energy/models.sha256`, including the Whittle files you put there. The suite writes its results
to `~/.whittle/results/`. [Where files go](settings.md#where-files-go) explains how to change these
folders.

```sh
tools/mac_energy/setup.sh
tools/mac_energy/run_suite.sh
```

The suite has two steps:

- Step A decodes 1,024 tokens from a new chat with every engine and model back to back, in 2 rounds in
  alternating order. A model too big for the GPU's memory budget is skipped and named in the summary.
- Step B runs the prompt sets' subset (4 copy-heavy, 8 everyday and 4 coding-agent prompts; thinking off,
  greedy, 256 tokens, prompts included) with each model on its fastest runtime. Whittle WTG2_0 runs on
  `tg_server` plain, with MTP 1, and with MTP 2 plus lookup 8; WTG1_0 runs plain. Ternary Bonsai 2 runs on
  PrismML's llama-server (plain, with MTP 3, and with MTP 3 plus lookup) and on MLX Swift. The Qwen MLX
  models run on mlx-lm.

Step B takes about 45 minutes on a base M5 after step A. `--full-sets` and `--all-drafting` run the wider
versions, `--only` picks steps, and `--smoke` runs every step briefly to check the setup. Every results
folder gets `csv/` rows from `tools/bench_csv.py`.

The suite refuses to start, and stops between steps, on battery or in Low Power Mode. It records energy on
several bases. The headline bases are CPU + GPU, and CPU + GPU + ANE + DRAM. The Mac's system power and
the power supply's input are supporting data, counted only while the battery is not charging. For them,
connect the charger straight to the Mac, with no USB-C hub or dock in between.

## Compare with llama.cpp

On the same Mac, [whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp)'s
`scripts/whittle-bench.py` measures the GGUF file. Its README has the commands.

## Results as CSV

The Mac, iPhone and MLX benches all finish by writing `csv/` in their results folder.
`tools/bench_csv.py <folder>` rebuilds it for an older folder.

| File | One row per | Value |
|---|---|---|
| `throughput.csv` | decode (tg128, at a depth, served or chat requests) and prefill (pp512) | tokens a second |
| `ttft.csv` | prompt length | time to first token, ms |
| `energy.csv` | decode run | joules per generated token |
| `memory.csv` | context | GB: the model file (memory-mapped and read in place by the GPU, or loaded, for MLX) and the process's peak memory footprint |
| `device.csv` | run | the device: chip, CPU and GPU cores, RAM, GPU memory budget, OS, power state, the engine commit, the model file's sha256 and the parity result |

Every row names the device, the setting, the engine and its commit, where the number came from (`source`,
with the device described in words), the date (`at`) and who ran it (`by`). Rows from different people
and machines can be appended into one table. Smoke checks and runs on battery give no measurement rows.
