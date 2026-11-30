# Contributing

Thanks for helping. Bug reports, fixes and measurements from devices we have not tested are all welcome.

## Report a bug

Open an issue with:

- your Mac or iPhone model, its chip and memory, and the macOS or iOS version;
- the engine commit (`git rev-parse --short HEAD`) and which model file you used;
- the exact command and its output.

For wrong or odd output, say whether the parity check passes:
`python3 tools/device_bench/tg_device_bench.py --model <your model> --only parity` takes about two minutes.

## Build

You need an Apple-silicon Mac on macOS 15 or later, the Xcode command-line tools
(`xcode-select --install`) and CMake (`brew install cmake`).

```sh
make          # tg_cli and tg_server
make mac      # build/mac/libwhittle_engine.a, a static library for Mac apps
make ios      # build/ios/libwhittle_engine.a for the iPhone app (needs the full Xcode app)
make clean
```

The first build fetches and builds libjpeg-turbo and libpng into `build/deps/` with
`tools/build_image_libs.sh`. The build treats warnings as errors.

### Troubleshooting the build

- If the link step fails with `unknown architecture arm64e.x1`, your SDK is newer than the command-line tools'
  linker (for example an Xcode 27 SDK beside Command Line Tools 26.6). Update the command-line tools, or
  build against their own SDK:
  `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk make`.
  `ls /Library/Developer/CommandLineTools/SDKs` lists the SDKs you have.
- On macOS 13 the engine does not build as is: the Metal source needs a newer compiler and SDK than macOS 13 has.

## Test

With a model in `~/whittle-bench/models/`, these are the checks to run before sending a change:

```sh
# The engine against the reference: about two minutes
python3 tools/device_bench/tg_device_bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin --only parity

# With tg_server running (make demo): the API and the chat UI
python3 tests/tg_server_test.py ~/whittle-bench/models/whittle-9b-mlx
node tests/tg_ui_e2e.mjs
```

[Server and chat UI](docs/server.md#testing-the-server-and-the-ui) lists what these need. `tests/` also has
soak and adversarial probes (`tg_soak.py`, `tg_probe.py`), a check that sampled MTP keeps the model's
distribution (`tg_mtp_dist.py`), and prompt-lookup tests (`tg_lookup_test.py`).

If your change touches the kernels or the sampler, run the parity check on both an M5 and an M1 to M4 Mac
if you can, since they take different prefill paths. Say in the pull request which devices you tested.

## Send a change

1. Fork the repository and create a branch.
2. Keep each pull request to one change, and explain what it does and why.
3. Include before and after numbers for performance changes, from the benchmarks in
   [docs/benchmarks.md](docs/benchmarks.md).
4. Update the README or the guide in `docs/` that your change affects.

By contributing, you agree that your contribution is distributed under this repository's licence,
the [Literal Labs Non-Production Licence (version 1.0)](LICENSE.md), as the rest of the code is.
