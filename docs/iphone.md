# iPhone

`ios/` holds WhittleBench, an app that runs the engine's benchmarks on an iPhone plugged into your Mac.
You drive it from the Mac. It measures speed, memory and energy and has no chat screen.

It is tested on the iPhone 17 Pro, whose A19 Pro GPU runs the same Metal kernels as an M5. The build
targets iOS 17 or later. Phones with less memory are untested.

## 1. Set up the Mac (once)

- Install Xcode, the full app from the App Store (the command-line tools alone are not enough), and open
  it once. When it asks which platforms to install, include iOS (or add it later under Xcode > Settings >
  Components). Then run `sudo xcode-select -s /Applications/Xcode.app`.
- Sign in to Xcode with an Apple ID (Xcode > Settings > Accounts), select the team, and create a signing
  certificate (Manage Certificates... > + > Apple Development). A free Apple ID works. Apps it signs stop
  opening after 7 days, and the bench reinstalls the app when that happens.
- Install [Homebrew](https://brew.sh), run `ios/iphone_setup.sh`, and put the model in
  `~/models/whittle/` (see [Model files](model-files.md)).

## 2. Prepare the phone (once)

1. Plug the phone in by cable, unlock it, and tap Trust.
2. Turn on Settings > Privacy & Security > Developer Mode. The phone restarts.
3. Set Settings > Display & Brightness > Auto-Lock to Never while measuring.
4. Let the Mac reach the phone without the cable, which the energy step needs. With the phone plugged
   in, open Xcode's Window > Devices and Simulators, select the phone, and tick Connect via network. Keep
   the Mac and the phone on the same Wi-Fi.

Keep the phone on the cable for the first run, which copies the 2.5 GB model to it.

## 3. Check it works

```sh
python3 ios/iphone_bench.py --smoke
```

This takes about 5 minutes, plus 10 the first time while the app and the model are copied. The first time,
iOS refuses to open the app until you trust it: go to Settings > General > VPN & Device Management, choose
your Apple ID and tap Trust, then run the command again. Look for `parity: PASS`.

## 4. Measure

```sh
python3 ios/iphone_bench.py
```

This takes 40 to 50 minutes, or about an hour with llama.cpp set up. Leave the phone unlocked, still and
cool. Each timed job waits for iOS to report the thermal state as nominal.

The run covers:

- the standard bench, with decode at 4k, 16k and 32k of context with both KV caches (`--quick` stops
  at 4k);
- chat prompts with MTP off, 1 draft and 2 drafts;
- the per-stage decode profile;
- the app's memory with the vision tower beside the model, if `whittle-9b-vision.whittlebin` is in
  `~/models/whittle/` (`--no-vision` skips it; see [Images](images.md#memory-on-an-iphone));
- with the WTG1_0 file beside the model, a check that it decodes the model's tokens exactly, and the same
  measurements on it, energy included (about 30 minutes more; `--no-dense` skips it).

`--workloads` adds the Mac bench's copy-heavy and everyday prompt sets with MTP off, 1 and 2 drafts (about
45 minutes more).

### Energy

Stay nearby. At the end, the bench asks you to unplug the phone and press Enter, because iOS reports no
battery drain while it is on a cable. Energy comes out as battery percent per 1,000 tokens, and as joules
per token when the battery's capacity is known. The iPhone 17 Pro's (16.56 Wh, from regulatory filings) is
built in. Other phones' capacities differ by region, so pass yours in Wh with `--battery-wh`.

If energy was skipped (nobody answered the prompt, `--no-energy` was set, or the phone stayed on its
charger), `summary.md` says so. Measure it later into the same folder, with the phone unplugged:

```sh
python3 ios/iphone_bench.py --energy-only --out <the run's folder>
```

## The same model on llama.cpp (optional)

`ios/iphone_setup.sh --with-llama-cpp` also builds
[whittle-llama.cpp](https://github.com/literal-labs/whittle-llama.cpp)'s `llama-bench` for iOS. It clones
the fork into `~/.whittle/src/`, or `--with-llama-cpp=DIR` builds a checkout you already have. With
`whittle-9b-WTG2_0.gguf` (from literal-labs/whittle-9b-gguf; see
[Model files](model-files.md#files-for-other-runtimes)) in `~/models/whittle/` too, `iphone_bench.py` links `llama-bench` into the
app and adds a step: tg128, pp512, time to first token, decode at 4k and peak memory on llama.cpp, each
from the nominal thermal state, shown beside the engine's results in `summary.md`. `--no-llama` skips it.

## Results

Results land in `results/iphone_bench_<phone>_<date>/` in this repository. `summary.md` is the readable report and `csv/` has every
number as a row (see [Results as CSV](benchmarks.md#results-as-csv)). `--by "Your Name"` sets who ran it;
the default is `git config user.name`, or else the Mac account's full name.

`ios/ios_bench.py` has every option for running the steps by hand. The benches choose the KV cache
themselves, as on the Mac (see [The KV cache in the benchmarks](benchmarks.md#the-kv-cache-in-the-benchmarks)).
