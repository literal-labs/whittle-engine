#!/usr/bin/env python3
"""Whittle on an attached iPhone: the Mac device bench's parity check and measures, run by the
same tg_cli (compiled into WhittleBench as its `cli` protocol), one app launch per job.

  ios/ios_bench.py --build --push-model whittle-9b-WTG2_0.whittlebin --model whittle-9b-WTG2_0.whittlebin
  ios/ios_bench.py --model whittle-9b-WTG2_0.whittlebin               # later runs
  ios/ios_bench.py --model ... --only parity                           # ~5 min
  ios/ios_bench.py --model ... --only bench,gen --pause 30

--model is the Mac's copy of the file on the phone: its sha256 picks the reference
(tools/device_bench/refs/) and labels the results. WHITTLE_DEVELOPMENT_TEAM (your Apple team id)
is needed with --build; see ios/README.md.

Steps (--only picks a subset):
- parity: the device bench's three greedy generations with MTP off and 2 drafts, and every
  position's logits over a fixed text, with the 8-bit KV cache and again with the 16-bit one, each
  against the M5 reference's runs with the same cache. PASS if MTP 2 is lossless and one of the
  reference's paths (M5 default, or the M1-M4 fallback) matches bit for bit, for each cache.
- bench: tg_bench_std's Whittle measures through tg_cli --time: tg128, pp512, time to first token
  for 128-4,096-token prompts, with the 16-bit KV cache (as llama.cpp and MLX keep theirs); decode
  after a 4k context (and 16k, 32k with --full) with the 16-bit cache and with the 8-bit one, the
  engine's default, which speeds decode as the context grows.
- profile: GPU ms per decode stage (FFN, DeltaNet, attention, head) at depth 0 and 4k, from the
  engine's WHITTLE_TG_PROFILE mode.
- gen: the device bench's four chat prompts x greedy/T 0.6/T 1.0, 512 new tokens, MTP off/1/2, with
  the 8-bit KV cache, the default (short prompts: the cache hardly matters here).
  tg_cli stops at end of sequence, where the Mac's served set ignores it, so the rates are
  comparable but the setting is "tg_cli generate", not "served".
- dense (with --dense, the Mac's copy of a WTG1_0 file (dense trits), on the phone as Documents/dense.whittlebin, copied
  with --push-model): its greedy generations against the model's token for token (MTP off and 2 drafts), then
  the bench's measures and the chat prompts (greedy, MTP 0/1/2) on it; energy adds it too with --dense.
- workloads (not in the default list: about 45 minutes): the Mac bench's prompt sets
  (tools/device_bench/workloads.json; --workload-sets picks them, copy-heavy and everyday by default), each
  prompt through the chat template with thinking off, greedy, 256 tokens past end of sequence
  (tg_cli --ignore-eos), MTP off, 1 and 2 drafts rotated prompt by prompt; a set's rate is its pooled
  tokens over its pooled decode seconds, with the pooled draft acceptance.
- llama (with --gguf, and an app built with --llama-ios): the bench's measures (tg128, pp512, time to
  first token, decode at 4k) and peak memory, for the same model as a GGUF through whittle-llama.cpp's
  llama-bench, linked into the same app.
- energy (with --battery-wh, phone unplugged): J/token of a decode, from an Instruments Power
  Profiler recording of the whole phone (display included) around the job; with --gguf, llama-bench's too.
- workload_energy (opt-in, with --battery-wh, phone unplugged): whole-phone J per generated token on real
  prompts, for each arm (by default the Mac energy protocol's Whittle arms: MTP off, MTP 1, and MTP 2 with prompt
  lookup 8, the last on every set; --all-drafting adds MTP 2 alone and MTP 0 and 1 with lookup 8; --workload-arms
  names them) (and on the dense-trit file with --dense): one Power Profiler
  recording around each run of up to --energy-chunk prompts of a set (4 by default: over Wi-Fi a recording
  past about 5 minutes drops), over every prompt of the sets (by default 8 coding prompts, 4 copy-heavy and 4
  coding-agent, against 8 everyday ones, the Mac protocol's subset; --full-sets takes every prompt, and
  --workload-sets, --everyday-per-category and --set-prompts change it), each prompt's window from its prefill's
  start to its last token
  (tg_cli's own times before the job's end), prompts included; the energy behind drafting's speed-up, on
  text the model would really see.
  Both energy steps: a dropped recording is run again, up to --energy-retries times, before it is marked
  missing; the results are saved after every recording; --energy-repeats N runs every arm N times in one
  sitting, the order alternating round by round, and reports the mean and the spread; --brightness sets
  the display's brightness from the app for every energy job (whole-phone power includes the display);
  --energy-files picks the release file, the dense one or both, and a later run's arms join the earlier
  ones in the results without replacing a measured arm with a missing one.
- memory (with --vision): the app's memory against iOS's limit with the language model alone and with the
  vision tower beside it, set up as tg_server sets them up, through a chat turn with a 640 x 480 image and a
  1600 x 1220 one (WhittleBench's vismem protocol): in use (the physical footprint, what iOS counts) and left
  (os_proc_available_memory), at the peak and after the turn, at 8k and 32k context, with the 8-bit KV
  cache the app ships with. Not timed.

A phone throttles on a scale of seconds (ios/README.md), so before each timed job this waits for
iOS's thermal state to read nominal and then --pause seconds more (--settle nominal), or, for a
phone that will not reach nominal, SECONDS idle and then whatever the state is (--settle
idle:SECONDS). Each job's thermal state before and after is kept, and tables mark with * any
measurement that did not start at nominal.

"""

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "tools" / "device_bench"))
import tg_device_bench as db  # noqa: E402  PARITY, DUMP_TEXT, PROMPTS, SAMPLERS, compare, verdict
import bench_csv  # noqa: E402  (tools/, on the path once tg_device_bench is imported)

# WhittleBench's app id. Each Apple team needs its own (com.whittle.bench belongs to another team), e.g.
# WHITTLE_BUNDLE_ID=com.whittle.bench.<your team id, lower case>; --build signs the app with it.
BUNDLE = os.environ.get("WHITTLE_BUNDLE_ID", "com.whittle.bench")
STEPS = "parity,bench,gen,profile"  # plus llama (with --gguf), energy (with --battery-wh) and memory (with --vision)
LLAMA_GGUF = "model.gguf"  # the GGUF's name in the app's Documents
LLAMA_FLAGS = ["-r", "1", "-ngl", "99", "-fa", "1", "-o", "jsonl"]
TTFT_P = (128, 512, 1024, 4096)
LONG = True  # --short drops the 4,096-token jobs (TTFT 4096, decode at 4k, the 4k profile)
FULL = False  # --full adds decode at 16k and 32k
DEPTHS_FULL = (16384, 32768)


def ttft_p():
    return tuple(P for P in TTFT_P if LONG or P < 4096)


def log(m):
    print(m, file=sys.stderr, flush=True)


def devicectl(*args, check=True, timeout=None):
    p = subprocess.run(["xcrun", "devicectl", *args], capture_output=True, text=True, timeout=timeout)
    if check and p.returncode:
        raise RuntimeError(f"devicectl {' '.join(args[:3])}: {p.stderr[-1500:] or p.stdout[-1500:]}")
    return p


def find_iphone():
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        devicectl("list", "devices", "--quiet", "--json-output", f.name)
        devs = json.load(open(f.name))["result"]["devices"]
    phones = [d for d in devs if str(d.get("hardwareProperties", {}).get("productType", "")).startswith("iPhone")
              and d.get("hardwareProperties", {}).get("reality") == "physical"]
    if len(phones) != 1:
        sys.exit(f"found {len(phones)} physical iPhones; pass --device <identifier>")
    return phones[0]["identifier"]


def xctrace_device(dev):
    """The phone's hardware UDID, which xctrace takes: devicectl's identifier (what find_iphone returns) is a
    CoreDevice UUID that xctrace does not know, and it then stops at an interactive device prompt."""
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        devicectl("list", "devices", "--quiet", "--json-output", f.name)
        devs = json.load(open(f.name))["result"]["devices"]
    for d in devs:
        u = d.get("hardwareProperties", {}).get("udid")
        if dev in (d.get("identifier"), u):
            return u or dev
    return dev


def installed_rev():
    f = HERE / "build" / "engine_rev.txt"
    return f.read_text().strip() if f.exists() else f"unknown (tree at {db.engine_rev(REPO)})"


def device_info(dev):
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        devicectl("device", "info", "details", "--device", dev, "--quiet", "--json-output", f.name)
        r = json.load(open(f.name))["result"]
    hw, dp = r.get("hardwareProperties", {}), r.get("deviceProperties", {})
    return {"device": hw.get("marketingName"), "product": hw.get("productType"), "os": dp.get("osVersionNumber"),
            "os_build": dp.get("osBuildUpdate")}



LLAMA_CLI_LIBS = ["llama-cli-impl", "llama-server-impl", "server-context", "llama-ui", "mtmd", "vendor-hash"]
LLAMA_LIBS = ["llama-bench-impl", "llama-common", "llama-common-base", "llama", "ggml", "ggml-base", "ggml-cpu",
              "ggml-metal", "cpp-httplib"]


def llama_settings(d):
    """xcodebuild settings that link whittle-llama.cpp's llama-bench (an iOS build in d, made by
    ios/iphone_setup.sh --with-llama-cpp) into the app, so WHITTLE_TOOL=llama-bench runs a GGUF on the same phone.
    When the tree also has llama-cli's libraries (cmake --build <tree>/build-ios-metal --target llama-cli-impl, in a
    tree configured with -DCMAKE_MACOSX_BUNDLE=OFF), llama-cli is linked too: WHITTLE_TOOL=llama-cli then runs one
    single-turn generation per launch, with the tree's speculative-decoding modes."""
    d = Path(d).resolve()
    cli = all(any(d.rglob(f"lib{n}.a")) for n in LLAMA_CLI_LIBS)  # llama-cli too, when the tree built it
    names = (LLAMA_CLI_LIBS if cli else []) + LLAMA_LIBS
    dirs = sorted({str(p.parent) for n in names for p in d.rglob(f"lib{n}.a")})
    missing = [n for n in LLAMA_LIBS if not any(d.rglob(f"lib{n}.a"))]
    if missing:
        sys.exit(f"--llama-ios {d}: no lib{missing[0]}.a (ios/iphone_setup.sh --with-llama-cpp builds it)")
    libs = " ".join(f"-l{n}" for n in names)
    # These replace project.yml's settings, so they repeat them: the image decoders the vision code links
    # (build/deps/ios, -ljpeg -lpng16 -lz) as well as the engine.
    return ["GCC_PREPROCESSOR_DEFINITIONS=WHITTLE_LLAMA_BENCH=1" + (" WHITTLE_LLAMA_CLI=1" if cli else ""),
            "LIBRARY_SEARCH_PATHS=" + " ".join([str(REPO / "build/ios"), str(REPO / "build/deps/ios/lib"), *dirs]),
            f"OTHER_LDFLAGS=-lwhittle_engine -ljpeg -lpng16 -lz -lm {libs} -lc++ -framework Accelerate -framework Metal "
            "-framework Foundation"]


def fork_name(tree):
    """The llama.cpp tree's name from its origin remote: "whittle-llama.cpp", or owner/repo for another fork."""
    url = subprocess.run(["git", "-C", str(tree), "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    parts = url.rstrip("/").removesuffix(".git").replace(":", "/").split("/")
    name = "/".join(parts[-2:]) if len(parts) >= 2 else (url or "unknown llama.cpp")
    return "whittle-llama.cpp" if name.endswith("whittle-llama.cpp") else name


def build(dev, llama_ios=None):
    team = os.environ.get("WHITTLE_DEVELOPMENT_TEAM")
    if not team:
        sys.exit("--build needs WHITTLE_DEVELOPMENT_TEAM (your Apple team id; see ios/README.md)")
    subprocess.run(["make", "-C", str(REPO), "ios"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["xcodegen", "generate"], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    p = subprocess.run(["xcodebuild", "-project", "WhittleBench.xcodeproj", "-scheme", "WhittleBench",
                        "-configuration", "Release", "-destination", f"id={dev}", "-derivedDataPath", "build",
                        "-allowProvisioningUpdates", f"PRODUCT_BUNDLE_IDENTIFIER={BUNDLE}",
                        *(llama_settings(llama_ios) if llama_ios else []), "build"], cwd=HERE, capture_output=True, text=True)
    if p.returncode:
        sys.exit("xcodebuild failed:\n" + "\n".join(l for l in p.stdout.splitlines() if "error" in l)[-3000:])
    devicectl("device", "install", "app", "--device", dev, str(HERE / "build/Build/Products/Release-iphoneos/WhittleBench.app"))
    (HERE / "build" / "engine_rev.txt").write_text(db.engine_rev(REPO))  # what the installed app was built from
    rev, fork = HERE / "build" / "llama_rev.txt", HERE / "build" / "llama_fork.txt"
    if llama_ios:  # the llama.cpp tree linked in (whittle-llama.cpp, or another fork): its commit and its remote
        tree = Path(llama_ios).resolve().parent
        rev.write_text(db.engine_rev(tree))
        fork.write_text(fork_name(tree))
    else:
        rev.unlink(missing_ok=True)
        fork.unlink(missing_ok=True)
    log("built and installed WhittleBench")


def push(dev, src, dst):
    devicectl("device", "copy", "to", "--device", dev, "--domain-type", "appDataContainer",
              "--domain-identifier", BUNDLE, "--source", str(src), "--destination", dst)


def pull(dev, src, dst):
    p = devicectl("device", "copy", "from", "--device", dev, "--domain-type", "appDataContainer",
                  "--domain-identifier", BUNDLE, "--source", src, "--destination", str(dst), check=False)
    return p.returncode == 0


def launch(dev, env):
    """Start WhittleBench with env and return at once. Results come back as files tagged with
    WHITTLE_NONCE: a --console launch often misses the app's exit (and the output of one that exits
    at once), so the driver polls for the file instead."""
    t0, told = time.time(), False
    while True:
        try:
            devicectl("device", "process", "launch", "--device", dev, "--terminate-existing", "-e", json.dumps(env), BUNDLE)
            return
        except RuntimeError as e:
            # iOS will not open an app on a locked phone; wait for someone to unlock it rather than lose the run
            if "Locked" not in str(e) or time.time() - t0 > MAX_WAIT_S:
                raise
            if not told:
                log("  the phone is locked: unlock it (and set Settings > Display & Brightness > Auto-Lock to Never); waiting")
                told = True
            time.sleep(30)


def app_running(dev):
    try:
        return "WhittleBench.app/" in devicectl("device", "info", "processes", "--device", dev, timeout=60).stdout
    except (RuntimeError, subprocess.TimeoutExpired):
        return True  # can't tell: keep waiting


def wait_file(dev, remote, n, timeout, every=3.0):
    """Poll for Documents/<remote> whose first token (or "nonce" field) is n; return its text.
    Gives up early once the app has been gone for two checks in a row without writing it (killed by
    iOS: locked or backgrounded mid-job, or out of memory), rather than waiting out the timeout."""
    t0, gone, last_check = time.time(), 0, time.time()
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / Path(remote).name
        while time.time() < t0 + timeout:
            time.sleep(every)
            if time.time() - last_check > 30:
                last_check = time.time()
                gone = 0 if app_running(dev) else gone + 1
                if gone >= 2 and not pull(dev, f"Documents/{remote}", f):
                    return None
            if pull(dev, f"Documents/{remote}", f):
                t = f.read_text(errors="replace")
                try:
                    tag = json.loads(t).get("nonce") if t.lstrip().startswith("{") else t.split()[0]
                except (ValueError, IndexError):
                    tag = None
                if tag == n:
                    return t
    return None


def nonce():
    return f"{os.getpid()}-{time.time_ns()}"


def thermal(dev):
    for _ in range(3):
        n = nonce()
        launch(dev, {"WHITTLE_PROTOCOL": "thermal", "WHITTLE_NONCE": n})
        t = wait_file(dev, "out/thermal.txt", n, 30, every=1.0)
        if t:
            return t.split()[1]
    return "unknown"


MAX_WAIT_S = 3600
SETTLE = "nominal"  # or "idle:SECONDS" (--settle)


class SettleTimeout(RuntimeError):
    pass


def settle(dev, pause):
    """Before a timed job. --settle nominal: wait for iOS's nominal thermal state, then pause seconds
    more (the GPU's power budget refills in well under half a minute); a phone that stays warmer than
    nominal is an error, not a number. --settle idle:SECONDS: SECONDS with nothing launched, then
    run whatever the state is (the job's thermal_start records it, and tables mark it)."""
    if SETTLE.startswith("idle:"):
        time.sleep(float(SETTLE[5:]))
        return None
    t0 = time.time()
    while (st := thermal(dev)) != "nominal":
        if time.time() - t0 > MAX_WAIT_S:
            raise SettleTimeout(f"thermal state still {st} after {MAX_WAIT_S:.0f} s: unplug the charger or let it cool")
        log(f"  thermal {st}: waiting")
        time.sleep(60)
    time.sleep(pause)
    return st


class Cooling:
    """When to wait for nominal (settle) before a job of the prompt sets. "every": before each job, the
    timed steps' rule. "adaptive:N": only after a job that ended above nominal, and after N jobs in a row
    without a wait, since a phone can slow a few percent while iOS still reports nominal; every job's
    thermal state and rate stay in the results, so drift shows. Adaptive is opt-in for the speed step until
    an A/B against "every" agrees within 2%."""

    def __init__(self, policy):
        m = re.fullmatch(r"every|adaptive(?::(\d+))?", policy)
        if not m:
            raise ValueError(f"--settle-policy: {policy!r} is every or adaptive[:N]")
        self.policy, self.every = policy, policy == "every"
        self.n = int(m.group(1) or 4) if not self.every else 0
        self.since, self.warm = None, False

    def before(self, dev, pause):
        if self.every or self.since is None or self.warm or self.since >= self.n:
            settle(dev, pause)
            self.since, self.warm = 0, False

    def after(self, info):
        self.since = (self.since or 0) + 1
        self.warm = info["thermal_end"] != "nominal"


def mark(thermal):
    """'*' if a measurement did not start at nominal (thermal is [start, end])."""
    return "" if thermal and thermal[0] == "nominal" else "*"


def footnote():
    return (f"\\* did not start at iOS's nominal thermal state (settle rule {SETTLE}); the job's own record "
            "has its state before and after.")


class Phone:
    def __init__(self, dev, out, pause, env):
        self.dev, self.out, self.pause, self.env, self.n = dev, out, pause, env, 0
        self.model = "@model"  # the file every tg_cli job opens; "@docs/dense.whittlebin" for the dense step
        (out / "jobs").mkdir(parents=True, exist_ok=True)

    def run(self, name, args, env=None, timed=True, timeout=1800):
        """tg_cli <model> --metal ARGS on the phone (llama-bench ARGS with env WHITTLE_TOOL=llama-bench);
        returns (stdout, stderr, info)."""
        if timed:
            settle(self.dev, self.pause)
        self.n += 1
        job = f"{self.n:03d}_{name}"
        a = self.out / "jobs" / f"{job}.args"
        llama = (env or {}).get("WHITTLE_TOOL", "").startswith("llama-")  # llama-bench and llama-cli take their own -m
        a.write_bytes(b"\0".join(s.encode() for s in ([] if llama else [self.model, "--metal"]) + list(args)))
        push(self.dev, a, f"Documents/jobs/{job}.args")
        for attempt in (1, 2):
            n = nonce()
            launch(self.dev, {**self.env, **(env or {}), "WHITTLE_PROTOCOL": "cli", "WHITTLE_JOB": job, "WHITTLE_NONCE": n})
            info = wait_file(self.dev, f"out/{job}.info.json", n, timeout, every=5.0 if timed else 1.0)
            if info is not None or attempt == 2:
                break
            # seen once: a job that started (its .out existed) and never finished, while the same job
            # ran fine later; most likely the phone locked or the app was backgrounded mid-run
            log(f"  {job}: no result (app killed or hung?); retrying once")
            if timed:
                settle(self.dev, self.pause)
        res = {}
        for ext in ("out", "err"):
            dst = self.out / "jobs" / f"{job}.{ext}"
            res[ext] = dst.read_text(errors="replace") if pull(self.dev, f"Documents/out/{job}.{ext}", dst) else ""
        if info is None:
            raise RuntimeError(f"{job}: no result in {timeout} s (crashed, or killed for memory?)\n{res['err'][-1500:]}")
        (self.out / "jobs" / f"{job}.info.json").write_text(info)
        info = json.loads(info)
        if info.get("rc") != 0:
            raise RuntimeError(f"{job}: rc {info.get('rc')}\n{res['err'][-1500:]}")
        return res["out"], res["err"], info


def last_json(out):
    return json.loads(out.strip().splitlines()[-1])


def tg_stats(err):
    """tg_cli's "[tg] prompt ..." stderr line after a generation, parsed."""
    line = next(l for l in err.splitlines() if l.startswith("[tg] prompt"))
    f = line.replace("|", " ").replace(",", " ").split()
    return {"line": line[5:], "n_gen": int(f[f.index("generated") - 1]), "tps": float(f[f.index("decode") - 2]),
            "ttft_s": float(f[f.index("ttft") + 1].rstrip("s")),
            "drafts": int(f[f.index("drafts") + 1]), "accepted": int(f[f.index("accepted") + 1])}


def parity(ph, dev, out, kv="q8"):
    """The device bench's parity runs with KV cache kv (WHITTLE_KV), named in each job and the result."""
    res = {"kv": kv, "generations": {}}
    env = {"WHITTLE_KV": kv}
    for name, prompt, think, n in db.PARITY:
        for k in (0, 2):
            args = ["-p", prompt, "--chat", "-n", str(n), "--greedy-ids", "--mtp", str(k), "--ctx", "8192"]
            if not think:
                args.append("--no-think")
            o, e, _ = ph.run(f"parity_{name}_mtp{k}_{kv}", args, env=env, timed=False)
            stat = next((l for l in e.splitlines() if l.startswith("[tg] prompt")), "")
            res["generations"][f"{name}_mtp{k}"] = {"tokens": last_json(o)["tokens"], "stats": stat}
            log(f"parity {name} mtp {k} ({kv} cache): {stat[5:]}")
    o, _, _ = ph.run(f"parity_dump_{kv}", ["-p", db.DUMP_TEXT, "--dump", "@docs/out/logits.f32"], env=env, timed=False)
    dump = out / "logits.f32"
    if not pull(dev, "Documents/out/logits.f32", dump):
        raise RuntimeError("could not copy the logits dump back")
    res["dump"] = {"sha256": db.sha256(dump), "argmax": last_json(o)["ids"], "bytes": dump.stat().st_size}
    dump.unlink()
    return res


# KV caches by step, each named in the job's environment: the headline measures with the 16-bit cache (as
# llama.cpp and MLX keep theirs, and as every earlier row was), decode at depth with each, and chat (gen) and
# memory with the engine's default, the 8-bit cache.
KV_BENCH, KV_DEFAULT = "f16", "q8"


def bench(ph):
    b = {}

    def t(label, spec, ctx, kv=KV_BENCH):
        o, _, info = ph.run(label, ["--time", spec, "--reps", "1", "--ctx", str(ctx)], env={"WHITTLE_KV": kv})
        s = last_json(o)["seconds"]
        log(f"{label}: {s:.3f} s (thermal {info['thermal_start']} -> {info['thermal_end']})")
        return s, info

    s, i = t("tg128", "decode:0:128", 160)
    b["tg128"] = {"tps": 128 / s, "thermal": [i["thermal_start"], i["thermal_end"]], "battery": i.get("battery_start"),
                  "footprint": i.get("footprint")}
    o, _, _ = ph.run("bw", ["--time", "bw:512", "--reps", "5"])  # the read bandwidth decode is held against
    b["read_gbps"] = last_json(o)["gbps"]
    log(f"read bandwidth: {b['read_gbps']:.1f} GB/s")
    s, i = t("pp512", "prompt:512", 528)
    b["pp512"] = {"tps": 512 / s, "thermal": [i["thermal_start"], i["thermal_end"]]}
    for P in ttft_p():
        s, i = t(f"ttft{P}", f"prompt:{P}", P + 16)
        b[f"ttft{P}"] = {"s": s, "thermal": [i["thermal_start"], i["thermal_end"]]}
    for d in ((4096,) if LONG else ()) + (tuple(DEPTHS_FULL) if FULL else ()):
        for kv in (KV_BENCH, KV_DEFAULT):  # decode at depth with each cache: "depth4096", "depth4096_q8"
            key = f"depth{d}" + ("" if kv == KV_BENCH else f"_{kv}")
            s, i = t(key, f"decode:{d}:128", d + 160, kv)
            b[key] = {"tps": 128 / s, "kv": kv, "thermal": [i["thermal_start"], i["thermal_end"]],
                      "footprint": i.get("footprint")}
    return b


def llama(ph):
    """The bench's measures through the linked llama-bench, on Documents/model.gguf: tg128, pp512, time to first
    token, decode at 4k, each settled first like the bench; peak memory from the tg128 job (a new chat) and the
    4k one."""
    b = {}

    def t(label, args):
        o, _, info = ph.run(f"llama_{label}", ["-m", f"@docs/{LLAMA_GGUF}", *args, *LLAMA_FLAGS],
                            env={"WHITTLE_TOOL": "llama-bench"})
        r = json.loads(o.strip().splitlines()[-1])
        log(f"llama {label}: {r['avg_ts']:.1f} tok/s (thermal {info['thermal_start']} -> {info['thermal_end']})")
        return r, {"thermal": [info["thermal_start"], info["thermal_end"]], "footprint": info.get("footprint"),
                   "llama": {k: r.get(k) for k in ("build_commit", "model_type", "model_size", "type_k", "flash_attn")}}

    r, x = t("tg128", ["-p", "0", "-n", "128"])
    b["tg128"] = {"tps": r["avg_ts"], **x}
    r, x = t("pp512", ["-p", "512", "-n", "0"])
    b["pp512"] = {"tps": r["avg_ts"], **x}
    for P in ttft_p():
        r, x = t(f"ttft{P}", ["-p", str(P), "-n", "0"])
        b[f"ttft{P}"] = {"s": P / r["avg_ts"], **x}
    if LONG:
        r, x = t("depth4096", ["-p", "0", "-n", "128", "-d", "4096"])
        b["depth4096"] = {"tps": r["avg_ts"], **x}
    return b


def gen(ph, samplers):
    g = {}
    for k in (0, 1, 2):
        runs = []
        for pname, prompt, think in db.PROMPTS:
            for sname, smp in samplers:
                args = ["-p", prompt, "--chat", "-n", str(db.N_SERVED), "--mtp", str(k), "--ctx", "8192",
                        "--temp", str(smp["temperature"]), "--seed", "1"]
                if "top_p" in smp:
                    args += ["--top-p", str(smp["top_p"]), "--top-k", str(smp["top_k"])]
                if not think:
                    args.append("--no-think")
                _, e, info = ph.run(f"gen_mtp{k}_{pname}_{sname}", args, env={"WHITTLE_KV": KV_DEFAULT})
                r = {"prompt": pname, "sampler": sname, **tg_stats(e),
                     "thermal": [info["thermal_start"], info["thermal_end"]], "battery": info.get("battery_start")}
                runs.append(r)
                log(f"gen mtp {k} {pname} {sname}: {r['tps']:.1f} tok/s over {r['n_gen']}, ttft {r['ttft_s']:.2f}s "
                    f"(thermal {info['thermal_start']} -> {info['thermal_end']})")
        tot = sum(r["n_gen"] for r in runs)
        g[f"mtp{k}"] = {"runs": runs, "kv": KV_DEFAULT, "tps_mean": statistics.mean(r["tps"] for r in runs),
                        "tps_weighted": tot / sum(r["n_gen"] / r["tps"] for r in runs),
                        "ttft_median_s": statistics.median(r["ttft_s"] for r in runs),
                        "accepted": f"{sum(r['accepted'] for r in runs)} of {sum(r['drafts'] for r in runs)}"}
    return g


# workload_energy's arms by default: the Mac energy protocol's Whittle arms (tools/mac_energy/run_suite.sh); with
# --all-drafting, MTP off, 1 and 2, each with prompt lookup 8 too
ENERGY_ARMS = "mtp0,mtp1,mtp2+lookup8"
ENERGY_ARMS_ALL = "mtp0,mtp1,mtp2,mtp0+lookup8,mtp1+lookup8,mtp2+lookup8"


def parse_arms(spec):
    """'mtp0,mtp2,mtp2+lookup8' -> [(name, drafts, lookup min-match or 0)]."""
    arms = []
    for a in (x for x in spec.split(",") if x):
        m = re.fullmatch(r"mtp(\d+)(?:\+lookup(\d+))?", a)
        if not m:
            raise ValueError(f"--workload-arms: {a!r} is not mtpK or mtpK+lookupM")
        arms.append((a, int(m.group(1)), int(m.group(2) or 0)))
    return arms


def workload_prompts(wname, per_category, set_prompts=0):
    """A set's prompts; per_category > 0 keeps the first that many of each everyday category (3 gives the
    24-prompt everyday set used before 26 Nov 2026), set_prompts > 0 the first that many of the others."""
    if wname == "everyday" and per_category:
        w = json.loads((HERE.parent / "tools/device_bench/workloads.json").read_text())["everyday"]
        return [p for v in w.values() for p in v[:per_category]]
    return db.WORKLOADS[wname][:set_prompts] if set_prompts and wname != "everyday" else db.WORKLOADS[wname]


def workloads(ph, sets, arms=None, per_category=0, set_prompts=0, policy="every", lookup_sets=None):
    """Each prompt of each set under each arm (MTP drafts, optionally with prompt lookup), the arms rotated
    prompt by prompt so drift lands on each alike; pooled per set and arm."""
    arms = arms or parse_arms("mtp0,mtp1,mtp2")
    res = {}
    cool = Cooling(policy)
    for wname in sets:
        prompts = workload_prompts(wname, per_category, set_prompts)
        set_arms = [x for x in arms if not x[2] or lookup_sets is None or wname in lookup_sets]
        per = {name: [] for name, _, _ in set_arms}
        for i, prompt in enumerate(prompts):
            order = set_arms if i % 2 == 0 else set_arms[::-1]
            for k, (name, drafts, look) in enumerate(order):
                args = ["-p", prompt, "--chat", "--no-think", "-n", str(db.WORKLOAD_TOKENS), "--ignore-eos",
                        "--mtp", str(drafts), "--ctx", "8192", "--temp", "0"] + (["--lookup", str(look)] if look else [])
                cool.before(ph.dev, ph.pause)
                _, e, info = ph.run(f"workload_{wname}_{i}_{name}", args, env={"WHITTLE_KV": KV_DEFAULT}, timed=False)
                cool.after(info)
                r = {"prompt": i, **tg_stats(e), "thermal": [info["thermal_start"], info["thermal_end"]]}
                per[name].append(r)
                log(f"workloads {wname} {i} {name}: {r['tps']:.1f} tok/s over {r['n_gen']} "
                    f"(thermal {info['thermal_start']} -> {info['thermal_end']})")
        for k, runs in per.items():
            n = sum(r["n_gen"] for r in runs)
            s = sum(r["n_gen"] / r["tps"] for r in runs)
            d, acc = sum(r["drafts"] for r in runs), sum(r["accepted"] for r in runs)
            res.setdefault(k, {})[wname] = {"prompts": len(runs), "tokens": n, "decode_s": s, "tps": n / s,
                                                    "drafts": d, "accepted": acc, "kv": KV_DEFAULT, "runs": runs,
                                                    "settle_policy": policy}
            log(f"workloads {wname} {k}: {n / s:.1f} tok/s pooled" + (f", {acc} of {d} drafts accepted" if d else ""))
    return res


SWEEP_JOBS = {  # name: (tg_cli args, how to read tok/s)
    "decode": (["--time", "decode:0:256", "--reps", "1", "--ctx", "300"], "time:256"),
    "decode4k": (["--time", "decode:4096:128", "--reps", "1", "--ctx", "4300"], "time:128"),
    "pp512": (["--time", "prompt:512", "--reps", "1", "--ctx", "528"], "time:512"),
    "mtp2": (["-p", None, "--chat", "-n", "256", "--mtp", "2", "--ctx", "8192", "--temp", "0"], "gen"),
}


def profile(ph, depths=(0, 4096), steps=64, skip=16):
    """GPU ms per decode stage (WHITTLE_TG_PROFILE=1: a command buffer per stage), mean over the
    last steps - skip steps after a depth-D context."""
    out = {}
    for D in depths:
        o, e, info = ph.run(f"profile_d{D}", ["--time", f"decode:{D}:{steps}", "--reps", "1", "--ctx", str(D + steps + 16)],
                            env={"WHITTLE_TG_PROFILE": "1", "WHITTLE_KV": KV_BENCH})
        rows = []
        for l in e.splitlines():
            if l.startswith("[tg-prof]"):
                head, tail = l.split("|", 1)
                t = tail.split()
                rows.append({t[i]: float(t[i + 1]) for i in range(0, len(t), 2)} | {"_span": float(head.split()[4])})
        rows = rows[skip:]
        out[D] = {k: statistics.mean(r[k] for r in rows) for k in rows[0]}
        out[D]["_thermal"] = [info["thermal_start"], info["thermal_end"]]
        log(f"profile depth {D}: " + ", ".join(f"{k} {v:.2f}" for k, v in out[D].items() if not k.startswith("_"))
            + f" (span {out[D]['_span']:.2f} ms)")
    return out


POWER_LEAD_S = 30  # recording before the job: the phone's idle draw (display on) for comparison (--idle-seconds)
POWER_EDGE_S = 2  # left out at each end of the idle window: xctrace starting, the app launching
# The idle window ends before the app launches, so it is at the phone's brightness before the app sets
# --brightness: that moves only the J/token above idle, not the whole-phone figures.


def idle_window(smp, launched):
    """The idle window: from the recording's first sample to the host's time just before the app's launch,
    POWER_EDGE_S trimmed at each end. Returns (mean %/hr, samples in it, mean brightness %)."""
    a, b = (smp[0][0] if smp else 0) + POWER_EDGE_S, launched - POWER_EDGE_S
    return mean_over(smp, a, b), sum(1 for x in smp if a <= x[0] < b), mean_over(smp, a, b, k=3)


def power_samples(trace):
    """[(unix start, seconds, %/hr of battery charge, display brightness %)] from a Power Profiler
    trace's SystemPowerLevel table: iOS's sampled whole-phone power, about once a second."""
    def export(*a):
        return subprocess.run(["xcrun", "xctrace", "export", "--input", str(trace), *a], capture_output=True,
                              text=True, check=True).stdout
    t0 = re.search(r"<start-date>(.*?)</start-date>", export("--toc")).group(1)
    t0 = datetime.datetime.fromisoformat(t0.replace("Z", "+00:00")).timestamp()
    x = export("--xpath", '/trace-toc/run[@number="1"]/data/table[@schema="SystemPowerLevel"]')
    seen, rows = {}, []
    for row in ET.fromstring(x).iter("row"):
        c = []
        for e in row:  # a repeated value is written once with an id, then as ref="id"
            if e.get("ref"):
                e = seen[e.get("ref")]
            elif e.get("id"):
                seen[e.get("id")] = e
            c.append(e)
        pct = float(c[2].get("fmt").split("%")[0].replace(",", ""))  # as displayed, e.g. "41.2%/hr"
        rows.append((t0 + int(c[0].text) / 1e9, int(c[1].text) / 1e9, pct, float(c[3].text or "nan")))
    return rows


def mean_over(samples, a, b, k=2):
    """Time-weighted mean of column k over the samples' overlap with [a, b] (unix seconds)."""
    tot = span = 0.0
    for s in samples:
        o = min(b, s[0] + s[1]) - max(a, s[0])
        if o > 0:
            tot, span = tot + s[k] * o, span + o
    return tot / span if span else None


DENSE = "@docs/dense.whittlebin"


def dense_step(ph, res, greedy_only):
    """The WTG1_0 file (dense): the parity generations against the model's (from res["parity"], or run now), then
    the bench and the chat prompts on it."""
    def gens(model):
        ph.model, g = model, {}
        for name, prompt, think, n in db.PARITY:
            for k in (0, 2):
                args = ["-p", prompt, "--chat", "-n", str(n), "--greedy-ids", "--mtp", str(k), "--ctx", "8192"]
                if not think:
                    args.append("--no-think")
                o, _, _ = ph.run(f"dense_parity_{'dense' if model == DENSE else 'model'}_{name}_mtp{k}", args,
                                 env={"WHITTLE_KV": db.PARITY_KV[0]}, timed=False)
                g[f"{name}_mtp{k}"] = last_json(o)["tokens"]
        return g
    try:
        ref = {k: v["tokens"] for k, v in ((res.get("parity") or {}).get("generations") or {}).items()} \
            if (res.get("parity") or {}).get("kv") == db.PARITY_KV[0] else None
        ref = ref or gens("@model")
        d = gens(DENSE)
        same = {k: "identical" if d[k] == ref.get(k) else
                f"differs at token {db.first_diff(d[k], ref.get(k) or [])}" for k in d}
        out = {"parity": {"generations": same,
                          "result": "PASS" if all(v == "identical" for v in same.values()) else "FAIL"}}
        log(f"WTG1_0 file (dense) against the model: {out['parity']['result']} ({json.dumps(same)})")
        ph.model = DENSE
        out["bench"] = bench(ph)
        out["gen"] = gen(ph, db.SAMPLERS[:1] if greedy_only else db.SAMPLERS)
        return out
    finally:
        ph.model = "@model"


ENERGY_RETRIES = 3  # times a dropped recording is run again before it is marked missing
EXTERNAL_POWER = "on external power (iOS reports no battery drain then): unplug the phone"


def combine_rounds(rs, keys):
    """One result from several rounds of the same measurement: the mean of each of keys over the rounds that
    measured it, with each round's value beside it (keys + "_rounds") for the spread. A single round is
    returned as it is; when every round is missing, the last one is (its reason)."""
    got = [x for x in rs if "missing" not in x]
    if len(rs) == 1 or not got:
        return rs[-1]
    c = dict(got[-1])
    for k in keys:
        v = [x[k] for x in got if x.get(k) is not None]
        if v:
            c[k], c[k + "_rounds"] = statistics.mean(v), v
    c["rounds"], c["rounds_missing"] = len(got), len(rs) - len(got)
    if "thermal" in got[0]:
        c["thermal"] = [got[0]["thermal"][0], got[-1]["thermal"][1]]
    return c


def spread(x, k, p):
    """A value with its rounds' range beside it when there were several: "0.231 (0.226–0.236)"."""
    v = x.get(k)
    if v is None:
        return "–"
    r = x.get(k + "_rounds")
    return f"{v:.{p}f}" + (f" ({min(r):.{p}f}–{max(r):.{p}f})" if r and len(r) > 1 else "")


def with_retries(what, attempt_fn, retries, between):
    """attempt_fn() -> a result dict, "missing" in it when it failed; runs it again (after between()) up to
    retries times while it fails for a reason a rerun can fix, so a dropped recording costs one rerun, not the
    measurement. A phone on external power is not retried: it needs unplugging."""
    for k in range(retries + 1):
        e = attempt_fn()
        if "missing" not in e or e["missing"] == EXTERNAL_POWER:
            break
        log(f"{what}: {e['missing']}" + (f"; again ({k + 1} of {retries})" if k < retries else ""))
        if k < retries:
            between()
    e["attempts"] = k + 1
    return e


ENERGY_KEYS = ("tps", "pct_per_1k_tokens", "W", "idle_W", "J_per_token", "J_per_token_above_idle", "brightness")


def energy(ph, out, wh, tokens, gguf=False, files=("model",), retries=ENERGY_RETRIES, repeats=1, checkpoint=None):
    """Joules per token of a tokens-long decode (Whittle's tg_cli on each of files, "model" and/or "dense"; with
    gguf, llama-bench's on the GGUF too), from an Instruments Power Profiler recording around each job (xctrace,
    all processes). iOS samples the whole phone's power (SoC, memory, display at its current brightness,
    radios) as %/hr of battery charge, about once a second; wh, the battery's capacity in Wh, turns it into
    watts. It is a battery drain rate, so it reads 0 on external power: the phone must be unplugged. The
    decode's window is the last `seconds` before the job's end (the tool's own timing). No per-process or
    per-subsystem figure in watts: the trace's per-process table is a unitless impact score, empty for all
    processes. A failed recording is run again up to retries times; with repeats, every side runs that many
    times, the order alternating round by round, and the result is the mean with each round's value kept.
    checkpoint(res) is called after every recording, so a later failure loses nothing measured."""
    base = ["--time", f"decode:0:{tokens}", "--reps", "1", "--ctx", str(tokens + 32)]
    jobs = [(s, list(base), {"WHITTLE_KV": KV_BENCH}) for s, f in (("whittle", "model"), ("dense", "dense")) if f in files]
    if gguf:
        jobs.append(("llama", ["-m", f"@docs/{LLAMA_GGUF}", "-p", "0", "-n", str(tokens), *LLAMA_FLAGS],
                     {"WHITTLE_TOOL": "llama-bench"}))
    res = {"battery_wh": wh, "tokens": tokens, "method": "xctrace Power Profiler, SystemPowerLevel (%/hr of battery, ~1 s)",
           "covers": "whole phone, display on", "repeats": repeats}
    (out / "energy").mkdir(exist_ok=True)
    rounds = {side: [] for side, _, _ in jobs}
    for r in range(repeats):
        for side, args, env in (jobs if r % 2 == 0 else jobs[::-1]):
            what = f"energy {side}" + (f" round {r + 1}" if repeats > 1 else "")
            e = with_retries(what, lambda: energy_side(ph, out, wh, tokens, side, args, env), retries,
                             lambda: settle(ph.dev, ph.pause))
            rounds[side].append(e)
            res[side] = combine_rounds(rounds[side], ENERGY_KEYS)
            log(f"{what}: " + (e["missing"] if "missing" in e else f"{e['tps']:.1f} tok/s, "
                f"{e['pct_per_1k_tokens']:.3f}% of the battery per 1,000 tokens"
                + (f", {e['W']:.2f} W, {e['J_per_token']:.3f} J/token" if "W" in e else " (no --battery-wh: no watts)")))
            if checkpoint:
                checkpoint(res)
    return res


def energy_side(ph, out, wh, tokens, side, args, env):
    """One recording around one energy job; its result, with "missing" saying why when there is no number."""
    settle(ph.dev, ph.pause)
    trace = out / "energy" / f"{side}_{datetime.datetime.now():%H%M%S}.trace"
    rec = Recorder(["xcrun", "xctrace", "record", "--instrument", "Power Profiler", "--device", xctrace_device(ph.dev),
                    "--all-processes", "--time-limit", "30m", "--output", str(trace)])
    if not rec.started:
        rec.stop(timeout=30)
        return {"missing": f"Instruments did not start recording: {recorder_error(rec)}", "tps": 0.0, "thermal": ["?", "?"]}
    time.sleep(POWER_LEAD_S)
    failed = None
    launched = time.time()  # the idle window ends before the app launches and loads the model
    try:
        ph.model = DENSE if side == "dense" else "@model"
        o, _, info = ph.run(f"energy_{side}", args, env=env, timed=False)
        time.sleep(3)
    except Exception as ex:  # one side failing (a llama-bench built without support, a crash) keeps the others
        failed = str(ex).splitlines()[0][:300]
    finally:
        ph.model = "@model"
        saved = rec.stop()  # ^C: xctrace stops and saves
    if not failed and (not saved or "disconnected" in rec.log.lower()):
        failed = f"the power recording failed: {recorder_error(rec)}"
    if failed:
        return {"missing": f"the job failed: {failed}", "tps": 0.0, "thermal": ["?", "?"]}
    if side in ("whittle", "dense"):
        sec = last_json(o)["seconds"]
    else:
        r = json.loads(o.strip().splitlines()[-1])
        sec = r["n_gen"] / r["avg_ts"]
    try:
        smp = power_samples(trace)
    except (subprocess.CalledProcessError, AttributeError, ET.ParseError) as ex:
        return {"missing": f"the trace could not be read ({str(ex).splitlines()[0][:200]}): {recorder_error(rec)}",
                "tps": tokens / sec, "thermal": [info["thermal_start"], info["thermal_end"]]}
    a, b = info["time_end"] - sec, info["time_end"]
    pct, (idle, idle_n, idle_br) = mean_over(smp, a, b), idle_window(smp, launched)
    e = {"seconds": sec, "tps": tokens / sec, "pct_per_hr": pct, "idle_pct_per_hr": idle,
         "idle_samples": idle_n, "idle_brightness": idle_br, "launched": launched,
         "brightness": mean_over(smp, a, b, k=3), "brightness_set": info.get("brightness_set"),
         "samples": len(smp), "trace": str(trace.relative_to(out)),
         "thermal": [info["thermal_start"], info["thermal_end"]], "battery": [info["battery_start"], info["battery_end"]]}
    if any(x["state"] != "unplugged" for x in e["battery"]):
        e["missing"] = EXTERNAL_POWER
    elif pct is None:
        e["missing"] = "no power samples in the decode's window"
    else:
        # battery percent a thousand tokens take: needs no capacity, and compares engines on one phone
        e["pct_per_1k_tokens"] = pct * sec / 3600 / tokens * 1000
        if wh:  # with the battery's capacity: watts and joules
            W, Wi = pct / 100 * wh, (idle or 0) / 100 * wh
            e |= {"W": W, "J_per_token": W * sec / tokens, "idle_W": Wi if idle is not None else None,
                  "J_per_token_above_idle": (W - Wi) * sec / tokens if idle is not None else None}
    return e


def energy_env(ph, brightness):
    """The energy steps' launches set the display's brightness (WhittleBench applies WHITTLE_BRIGHTNESS
    before the job and records what it set), so whole-phone figures compare across runs and phones."""
    if brightness >= 0:
        ph.env = {**ph.env, "WHITTLE_BRIGHTNESS": f"{brightness:g}"}


def merge_measured(old, new):
    """Earlier results ({name: result}) with a later run's on top, except that a later missing one does not
    replace an earlier measured one (a rerun that drops keeps what was measured, and says so)."""
    m = dict(old or {})
    for k, v in new.items():
        if "missing" in v and k in m and "missing" not in m[k]:
            m[k] = {**m[k], "rerun_missing": v["missing"]}
            log(f"  {k}: kept the earlier measurement (this run's: {v['missing']})")
        else:
            m[k] = v
    return m


class Recorder:
    """xctrace record on a pseudo-terminal: piped, xctrace holds its output until it exits, so its "Ctrl-C to
    stop the recording" line (the recording has started; a ^C before it saves no trace) is only seen on a
    terminal. stop() sends ^C and waits for the trace to be saved."""

    def __init__(self, cmd, timeout=180):
        import pty
        self.m, sl = pty.openpty()
        self.p = subprocess.Popen(cmd, stdout=sl, stderr=sl, close_fds=True)
        os.close(sl)
        self.log = ""
        self.started = self._wait("Ctrl-C to stop", timeout)

    def _wait(self, text, timeout):
        import select
        t0 = time.time()
        while time.time() - t0 < timeout:
            r, _, _ = select.select([self.m], [], [], 1.0)
            if r:
                try:
                    d = os.read(self.m, 4096)
                except OSError:
                    return False
                if not d:
                    return False
                self.log += d.decode(errors="replace")
                if text in self.log:
                    return True
            elif self.p.poll() is not None:
                return text in self.log
        return False

    def stop(self, timeout=600):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGINT)
        saved = self._wait("Output file saved", timeout)
        try:
            self.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.p.kill()
        os.close(self.m)
        return saved


def recorder_error(rec):
    """xctrace's own words about a failed recording (e.g. "Device disconnected"), for the missing note."""
    lines = [l.strip() for l in rec.log.splitlines() if l.strip()]
    bad = [l for l in lines if any(w in l.lower() for w in ("disconnect", "error", "fail", "unable", "malformed"))]
    return (bad or lines or ["no output"])[-1][:200]


def power_preflight(ph, out):
    """A 15 s Power Profiler recording before an energy step: over Wi-Fi the phone can drop out of Instruments
    (every recording then ends in seconds with "Device disconnected") while devicectl still reaches it. Exits
    with what to do rather than run a whole step for nothing."""
    trace = out / "energy" / f"preflight_{datetime.datetime.now():%H%M%S}.trace"
    (out / "energy").mkdir(exist_ok=True)
    rec = Recorder(["xcrun", "xctrace", "record", "--instrument", "Power Profiler", "--device", xctrace_device(ph.dev),
                    "--all-processes", "--time-limit", "15s", "--output", str(trace)], timeout=120)
    ok = rec.started and rec._wait("Output file saved", 120)
    rec.stop(timeout=30)
    n = 0
    if ok and "disconnected" not in rec.log.lower():
        try:
            n = len(power_samples(trace))
        except (subprocess.CalledProcessError, AttributeError, ET.ParseError):
            n = 0
    if n < 5:
        sys.exit(f"energy: Instruments cannot record the phone's power ({recorder_error(rec)}; {n} samples in 15 s). "
                 "Over Wi-Fi: open Xcode > Window > Devices and Simulators with the phone selected and leave it open, "
                 "check that `xcrun xctrace list devices` lists the phone by name, keep it unlocked with the screen on "
                 "and on the Mac's network (no VPN); then run the energy step again. A cable will not do: iOS reports "
                 "no battery drain while charging.")
    log(f"energy preflight: {n} power samples in 15 s")


ENERGY_CHUNK = 4  # prompts per Power Profiler recording: over Wi-Fi, recordings past about 5 minutes drop


SET_KEYS = ("tps", "pct_per_1k_tokens", "J_per_token", "J_per_token_above_idle")


def workload_energy(ph, out, wh, sets, arms, per_category=0, set_prompts=0, files=("model",), policy="adaptive:4",
                    lookup_sets=None, chunk=ENERGY_CHUNK, retries=ENERGY_RETRIES, repeats=1, checkpoint=None):
    """Whole-phone J per generated token on real prompts: for each arm (on each of files, the release file
    "model" and/or the dense-trit one "dense"), the sets' prompts run back to back while the phone stays at
    nominal; after a prompt that ends above it (drafting heats the phone within a few prompts, plain decoding
    does not), the next waits for nominal, outside every prompt's window, so each starts cool. The prompts are
    recorded in short pieces, one Power Profiler recording around each run of up to `chunk` prompts of one set:
    over Wi-Fi a recording past about 5 minutes tends to drop, and a dropped piece is run again (up to `retries`
    times) without losing the rest of the arm. A prompt's energy is the phone's mean power over its window, from
    its prefill's start to its last token (its ttft plus its decode seconds before the job's end), times that
    window; a set's is the sum over its prompts divided by the tokens they generated, so prompts' prefill is
    included and the app's launches between jobs are not. With repeats, every arm runs that many times in this
    sitting, the order alternating round by round; each set's figures are the mean over the rounds, with each
    round's value kept for the spread. checkpoint(res) is called after every arm, and every piece's runs are
    written to energy/ as soon as its recording is read, so a later failure loses nothing measured."""
    res = {"battery_wh": wh, "method": "xctrace Power Profiler, SystemPowerLevel (%/hr of battery, ~1 s)",
           "covers": "whole phone, display on", "tokens": db.WORKLOAD_TOKENS, "chunk": chunk, "repeats": repeats,
           "sets": {w: len(workload_prompts(w, per_category, set_prompts)) for w in sets}, "arms": {}}
    (out / "energy").mkdir(exist_ok=True)
    arm_runs = [(model, pre + name, drafts, look) for model, pre, f in (("@model", "", "model"), (DENSE, "dense_", "dense"))
            if f in files for name, drafts, look in arms]
    rounds = {arm: [] for _, arm, _, _ in arm_runs}
    for r in range(repeats):
        for model, arm, drafts, look in (arm_runs if r % 2 == 0 else arm_runs[::-1]):
            tag = f"{arm}" + (f" round {r + 1}" if repeats > 1 else "")
            a = workload_arm(ph, out, wh, sets, per_category, set_prompts, policy, lookup_sets, chunk, retries,
                             model, arm, drafts, look, tag, f"{arm}_r{r + 1}")
            rounds[arm].append(a)
            res["arms"][arm] = combine_arm(rounds[arm])
            if checkpoint:
                checkpoint(res)
    return res


def combine_arm(rs):
    """An arm's rounds as one result: its sets' figures averaged over the rounds that measured them."""
    c = combine_rounds(rs, ("idle_W",))
    got = [x for x in rs if "missing" not in x]
    if len(got) > 1:
        c["sets"] = {w: combine_rounds([x["sets"][w] for x in got if w in x["sets"]], SET_KEYS) for w in got[-1]["sets"]}
        c["traces"] = [t for x in got for t in x["traces"]]
        c["retried"] = sum(x["retried"] for x in got)
    return c


def workload_arm(ph, out, wh, sets, per_category, set_prompts, policy, lookup_sets, chunk, retries,
                 model, arm, drafts, look, tag, stem):
    """One round of one arm over the sets, in pieces; its result, with "missing" when a piece failed every try."""
    pieces = []  # (set, [(prompt index, prompt)]) of at most `chunk` prompts each
    for wname in sets:
        if look and lookup_sets is not None and wname not in lookup_sets:
            continue
        ps = list(enumerate(workload_prompts(wname, per_category, set_prompts)))
        c = max(1, chunk)
        pieces += [(wname, ps[k:k + c]) for k in range(0, len(ps), c)]
    runs, traces, idles, failed, retried = [], [], [], None, 0
    cool = Cooling(policy)
    settle(ph.dev, ph.pause)
    cool.since = 0  # settled just before the first recording
    for wname, piece in pieces:
        for attempt in range(retries + 1):
            got, why = workload_piece(ph, out, arm, model, wname, piece, drafts, look, cool)
            if got:
                break
            log(f"workload energy {tag} {wname} {piece[0][0]}-{piece[-1][0]}: {why}"
                + (f"; again ({attempt + 1} of {retries})" if attempt < retries else ""))
            if attempt < retries:
                retried += 1
                settle(ph.dev, ph.pause)
                cool.since = 0
        if not got:
            failed = f"{wname} prompts {piece[0][0]}-{piece[-1][0]}: {why}"
            break
        pr, trace, idle = got
        runs += pr
        traces.append(str(trace.relative_to(out)))
        if idle is not None:
            idles.append(idle)
        # every recording's numbers on disk as soon as they are read
        (out / "energy" / f"workloads_{stem}.runs.json").write_text(json.dumps(
            {"arm": arm, "runs": runs, "traces": traces, "idle_pct_per_hr": idles}, indent=1))
    if failed:
        log(f"workload energy {tag}: {failed}")
        return {"missing": f"a recording failed after {retries + 1} tries: {failed}", "traces": traces, "retried": retried}
    idle = statistics.mean(idles) if idles else None
    a = {"drafts": drafts, "lookup": look, "file": "dense" if model == DENSE else "model",
         "traces": traces, "retried": retried, "samples": sum(r["samples"] for r in runs),
         "thermal": [runs[0]["thermal"][0], runs[-1]["thermal"][1]], "sets": {},
         "brightness_set": runs[0].get("brightness_set")}
    if any(x["state"] != "unplugged" for r in runs for x in r["battery"]):
        a["missing"] = EXTERNAL_POWER
    a["settle_policy"] = policy
    for wname in sets:
        rs = [r for r in runs if r["set"] == wname]
        if not rs:
            continue
        pct_s = sec = 0.0
        for r in rs:
            if r["pct"] is None:
                continue
            pct_s, sec = pct_s + r["pct"] * r["window_s"], sec + r["window_s"]
        n = sum(r["n_gen"] for r in rs)
        d, acc = sum(r["drafts"] for r in rs), sum(r["accepted"] for r in rs)
        x = a["sets"][wname] = {"prompts": len(rs), "tokens": n, "seconds": sec, "drafts": d, "accepted": acc,
                                "tps": n / sum(r["n_gen"] / r["tps"] for r in rs), "runs": rs}
        if sec and n and "missing" not in a:
            x["pct_per_1k_tokens"] = pct_s / 3600 / n * 1000
            if wh:
                x["J_per_token"] = pct_s / 100 * wh / n
                if idle is not None:
                    x["J_per_token_above_idle"] = (pct_s - idle * sec) / 100 * wh / n
    if wh and idle is not None:
        a["idle_W"] = idle / 100 * wh
    log(f"workload energy {tag}: " + (a["missing"] if "missing" in a else ", ".join(
        f"{w} {v['tps']:.1f} tok/s" + (f" {v['J_per_token']:.3f} J/token" if "J_per_token" in v else "")
        for w, v in a["sets"].items())) + (f" ({retried} piece(s) run again)" if retried else ""))
    return a


def workload_piece(ph, out, arm, model, wname, piece, drafts, look, cool):
    """One Power Profiler recording around a few prompts of one set. Returns ((runs, trace, idle %/hr), None),
    each run carrying its window's mean power, or (None, why) when a job or the recording failed."""
    trace = out / "energy" / f"workloads_{arm}_{wname}_{piece[0][0]}_{datetime.datetime.now():%H%M%S}.trace"
    cool.before(ph.dev, ph.pause)  # any wait falls before the recording and outside every prompt's window
    rec = Recorder(["xcrun", "xctrace", "record", "--instrument", "Power Profiler", "--device", xctrace_device(ph.dev),
                    "--all-processes", "--time-limit", "20m", "--output", str(trace)])
    if not rec.started:
        rec.stop(timeout=30)
        return None, "Instruments did not start recording (is the phone listed by xcrun xctrace list devices?)"
    time.sleep(POWER_LEAD_S)
    runs, failed = [], None
    launched = time.time()  # the idle window ends before the first prompt's app launch
    try:
        ph.model = model
        for k, (i, prompt) in enumerate(piece):
            if k:
                cool.before(ph.dev, ph.pause)
            args = ["-p", prompt, "--chat", "--no-think", "-n", str(db.WORKLOAD_TOKENS), "--ignore-eos",
                    "--mtp", str(drafts), "--ctx", "8192", "--temp", "0"] + (["--lookup", str(look)] if look else [])
            _, e, info = ph.run(f"wenergy_{arm}_{wname}_{i}", args, env={"WHITTLE_KV": KV_DEFAULT}, timed=False)
            st = tg_stats(e)
            cool.after(info)
            runs.append({"set": wname, "prompt": i, **st, "time_end": info["time_end"],
                         "thermal": [info["thermal_start"], info["thermal_end"]],
                         "battery": [info["battery_start"], info["battery_end"]],
                         "brightness_set": info.get("brightness_set")})
        time.sleep(3)
    except Exception as ex:
        failed = f"a job failed: {str(ex).splitlines()[0][:300]}"
    finally:
        ph.model = "@model"
        saved = rec.stop()
    if failed:
        return None, failed
    if not saved or "disconnected" in rec.log.lower():
        return None, f"the power recording failed: {recorder_error(rec)}"
    try:
        smp = power_samples(trace)
    except (subprocess.CalledProcessError, AttributeError, ET.ParseError) as ex:
        return None, f"the trace could not be read ({str(ex).splitlines()[0][:200]})"
    for r in runs:
        b = r["time_end"]
        w0 = b - r["ttft_s"] - r["n_gen"] / r["tps"]
        r["window_s"], r["pct"] = b - w0, mean_over(smp, w0, b)
        r["samples"] = sum(1 for s in smp if s[0] < b and s[0] + s[1] > w0)
    if any(r["pct"] is None for r in runs):
        return None, f"the recording stopped early ({len(smp)} samples, some prompts' windows not covered)"
    return (runs, trace, idle_window(smp, launched)[0]), None


def workload_energy_table(we):
    names = list(we["sets"])
    L = [f"## Energy on the prompt sets (whole phone, display on; {we['method']}; battery {we.get('battery_wh')} Wh)", "",
         f"Each set's prompts ({', '.join(f'{n} {k}' for k, n in we['sets'].items())}) through the chat template, "
         f"thinking off, greedy, {we['tokens']} tokens; J per generated token over each prompt's prefill and decode"
         + (f"; mean of {we['repeats']} rounds in one sitting, their range in brackets" if we.get("repeats", 1) > 1 else "")
         + ".", "",
         "| Arm | " + " | ".join(f"{w} tok/s | {w} J/token" for w in names) + " | coding J/token, pooled | Thermal |",
         "|---|" + "---|---|" * len(names) + "---|---|"]
    for arm, a in we["arms"].items():
        if "missing" in a and not a.get("sets"):
            L.append(f"| {arm} | missing: {a['missing']} |" + " |" * (2 * len(names) + 1))
            continue
        cells = []
        for w in names:
            x = a["sets"].get(w) or {}
            cells += [f"{x['tps']:.1f}" if x else "-", spread(x, "J_per_token", 3) if "J_per_token" in x else "-"]
        xs = [a["sets"].get(w) or {} for w in ("copy_heavy", "agentic")]
        if all("J_per_token" in x for x in xs):  # coding, pooled: copy-heavy and coding-agent, energy over tokens
            a["coding_J_per_token"] = sum(x["J_per_token"] * x["tokens"] for x in xs) / sum(x["tokens"] for x in xs)
        cells.append(f"{a['coding_J_per_token']:.3f}" if "coding_J_per_token" in a else "-")
        L.append(f"| {arm} | " + " | ".join(cells) + f" | {' → '.join(a['thermal'])} |")
    return "\n".join(L + [""])


def energy_missing(res):
    """The summary's energy section when the step did not run: why (iphone_bench.py records it), and how to
    measure it on its own into the same folder, so a missing number is never silent."""
    why = res.get("energy_skipped") or "the energy step did not run"
    return "\n".join(["## Energy per token", "",
                      f"**Not measured: {why}.** It is part of the results: measure it on its own, into this folder, "
                      "with the phone unplugged: `python3 ios/iphone_bench.py --energy-only --out <this folder>` "
                      "(add `--battery-wh WH` for joules on a phone other than the iPhone 17 Pro).", ""])


def energy_table(en):
    wh = f"battery {en['battery_wh']} Wh" if en.get("battery_wh") else "battery capacity not given: no watts"
    L = [f"## Energy per token ({en['tokens']}-token decode; {en['method']}; {wh})", "",
         "| Engine | tok/s | Battery % per 1k tokens | Power, W | Idle, W | J/token | J/token above idle | Display brightness | Thermal |",
         "|---|---|---|---|---|---|---|---|---|"]
    for side in ("whittle", "dense", "llama"):
        e = en.get(side)
        if not e:
            continue
        if "missing" in e:
            L.append(f"| {side} | {e['tps']:.1f} | missing: {e['missing']} | | | | | | {' → '.join(e['thermal'])} |")
            continue
        f = lambda v, p: "–" if v is None else f"{v:.{p}f}"  # noqa: E731
        L.append(f"| {side} | {e['tps']:.1f}{mark(e['thermal'])} | {spread(e, 'pct_per_1k_tokens', 3)} | {f(e.get('W'), 2)} | "
                 f"{f(e.get('idle_W'), 2)} | {spread(e, 'J_per_token', 3)} | {spread(e, 'J_per_token_above_idle', 3)} | "
                 f"{f(e.get('brightness'), 0)}% | "
                 f"{' → '.join(e['thermal'])} |")
    L += ["", "Whole-phone power as iOS samples it (battery drain rate, ~1 s), display on; not the SoC alone. "
          "Idle is the same phone in the seconds before each job's app launches (nothing launched, display at the "
          "phone's own brightness, before the app sets --brightness); only the J/token above idle subtracts it."
          + (f" Mean of {en['repeats']} rounds in one sitting, the order alternating; their range in brackets."
             if en.get("repeats", 1) > 1 else ""), ""]
    if any("*" in l for l in L[4:]):
        L += [footnote(), ""]
    return "\n".join(L)


def sweep(ph, variants, jobs, rounds):
    """Each variant (a dict of WHITTLE_* settings) on each job, interleaved round by round so the
    phone's thermal drift falls on every variant alike. Returns {label: {job: [tok/s per round]}}."""
    res = {lab: {j: [] for j in jobs} for lab, _ in variants}
    code_prompt = db.PROMPTS[0][1]
    for r in range(rounds):
        order = variants if r % 2 == 0 else variants[::-1]
        for lab, env in order:
            for j in jobs:
                args, how = SWEEP_JOBS[j]
                args = [code_prompt if x is None else x for x in args]
                o, e, info = ph.run(f"sweep_{j}", args, env=env)
                v = int(how[5:]) / last_json(o)["seconds"] if how.startswith("time:") else tg_stats(e)["tps"]
                res[lab][j].append({"tps": v, "thermal": [info["thermal_start"], info["thermal_end"]],
                                    "battery": info.get("battery_start")})
                log(f"round {r + 1} {lab or 'default'} {j}: {v:.2f} tok/s ({info['thermal_start']} -> {info['thermal_end']})")
    return res


def sweep_table(sw):
    labs = list(sw)
    jobs = list(sw[labs[0]])
    med = {l: {j: statistics.median(x["tps"] for x in sw[l][j]) for j in jobs} for l in labs}
    L = ["| Setting | " + " | ".join(f"{j} tok/s (median; rounds)" for j in jobs) + " |", "|---" * (1 + len(jobs)) + "|"]
    for l in labs:
        cells = []
        for j in jobs:
            rel = f", {100 * (med[l][j] / med[labs[0]][j] - 1):+.1f}%" if l != labs[0] else ""
            runs = " ".join(f"{x['tps']:.1f}{mark(x['thermal'])}" for x in sw[l][j])
            cells.append(f"{med[l][j]:.2f}{rel} ({runs})")
        L.append(f"| {l or 'default'} | " + " | ".join(cells) + " |")
    if any("*" in c for c in L[2:]):
        L += ["", footnote()]
    return "\n".join(L)


MEMORY_JOBS = [  # (label, tower, context): the tower as WHITTLE_VISION_PRECISION, None for text only
    ("text, 8k", None, 8192), ("bf16, 8k", "bf16", 8192), ("float32, 8k", "f32", 8192),
    ("text, 32k", None, 32768), ("bf16, 32k", "bf16", 32768)]


def memory(dev, out, apple10):
    """WhittleBench's vismem protocol, a launch per job (each a fresh process): the footprint and
    os_proc_available_memory at launch, at the peak and after the turn. A GPU without matrix units
    (no Apple10) has float32 only, so its bf16 jobs are skipped."""
    res = {}
    os.makedirs(out / "memory", exist_ok=True)
    for label, tower, ctx in MEMORY_JOBS:
        if tower == "bf16" and not apple10:
            continue
        n = nonce()
        env = {"WHITTLE_PROTOCOL": "vismem", "WHITTLE_NONCE": n, "WHITTLE_VISMEM_CTX": str(ctx),
               "WHITTLE_VISMEM_VISION": "0" if tower is None else "1", **({"WHITTLE_VISION_PRECISION": tower} if tower else {}),
               "WHITTLE_KV": KV_DEFAULT}  # the cache the app ships with: its size is part of the memory measured
        log(f"memory {label}")
        launch(dev, env)
        t = wait_file(dev, "out/vismem.json", n, 900)
        if t is None:
            res[label] = {"missing": "no result (killed by iOS for memory?)"}
            log(f"  {label}: no result")
            continue
        d = json.loads(t)
        (out / "memory" / f"{label.replace(', ', '_')}.json").write_text(t)
        st = d["stages"]
        r = {"context": ctx, "tower": tower or "none", "backend": d.get("vision_backend"),
             "launch_left": st[0]["avail"],
             "peak_in_use": max(x["stage_max_footprint"] for x in st), "peak_left": min(x["stage_min_avail"] for x in st),
             "after_in_use": st[-1]["footprint"], "after_left": st[-1]["avail"],
             "images": [{k: x[k] for k in ("width", "height", "patches", "encode_s")} for x in st if "patches" in x]}
        if d.get("error"):
            r["error"] = d["error"]
        res[label] = r
        log(f"  {label}: peak {r['peak_in_use'] / 1e9:.2f} GB in use, {r['peak_left'] / 1e9:.2f} GB left"
            + (f"; error {r['error']}" if r.get("error") else ""))
        time.sleep(5)
    return res


def memory_table(mem):
    first = next((r for r in mem.values() if "launch_left" in r), None)
    L = [f"App memory against iOS's limit, GB (at launch the app may take {first['launch_left'] / 1e9:.2f}). In use is the "
         "physical footprint, what iOS counts; the mapped model files are not in it. Left is os_proc_available_memory. "
         "The KV cache is 8-bit, the engine's default.", "",
         "| Vision tower, context | Peak in use | Left at peak | In use after the turn | Left after the turn |",
         "|---|---|---|---|---|"] if first else []
    for label, r in mem.items():
        if "missing" in r:
            L.append(f"| {label} | {r['missing']} | | | |")
            continue
        L.append(f"| {label} | " + " | ".join(f"{r[k] / 1e9:.2f}" for k in ("peak_in_use", "peak_left", "after_in_use", "after_left"))
                 + (f" (error: {r['error']}) |" if r.get("error") else " |"))
    return "\n".join(L + [""])


def summary(res):
    m, L = res["phone"], []
    L += [f"# Whittle on the {m.get('device')} (iOS {m.get('os')})", "",
          f"GPU {m.get('gpu')}, Apple10 (M5-class matrix units) {m.get('apple10')}, RAM {m.get('ram', 0) / 2**30:.1f} GB, "
          f"GPU budget {m.get('gpu_budget', 0) / 2**30:.1f} GB, low power {m.get('lowpower')}, battery "
          f"{(m.get('battery') or {}).get('state')} at {100 * (m.get('battery') or {}).get('level', -0.01):.0f}%. Model {res['model']['file']} "
          f"({res['model']['sha256'][:12]}), whittle-engine {res['engine']}, {res['date']}. "
          + (f"Pause {res['pause_s']} s after nominal before each timed job." if res.get("settle", "nominal") == "nominal"
             else f"{res['settle'][5:]} s idle before each timed job, whatever the thermal state (--settle {res['settle']})."), ""]
    if res.get("parity_verdict"):
        L += [f"**Parity: {res['parity_verdict']['result']}.**", ""]
    b = res.get("bench")
    if b:
        # every TTFT the results hold, not ttft_p(): a later step run with --short (the profile) rewrites this
        tp = [P for P in TTFT_P if f"ttft{P}" in b]
        L += ["## Bench (tg_cli --time, greedy, random-token prompts, one rep each, 16-bit KV cache)", "",
              "| tg128 | pp512 | " + " | ".join(f"TTFT {P}" for P in tp) + " | Decode at 4k |",
              "|---" * (3 + len(tp)) + "|",
              f"| {b['tg128']['tps']:.1f}{mark(b['tg128']['thermal'])} | {b['pp512']['tps']:.0f}{mark(b['pp512']['thermal'])} | "
              + " | ".join(f"{b[f'ttft{P}']['s']:.2f} s{mark(b[f'ttft{P}']['thermal'])}" for P in tp)
              + (f" | {b['depth4096']['tps']:.1f}{mark(b['depth4096']['thermal'])} |" if "depth4096" in b else " | – |"), ""]
        if b.get("read_gbps") and b.get("decode_gb"):
            L += [db.bandwidth_line(b["read_gbps"], b["decode_gb"], b["tg128"]["tps"]), ""]
        deep = [d for d in DEPTHS_FULL if f"depth{d}" in b]
        if deep:
            L += ["Decode at " + ", ".join(f"{d // 1024}k {b[f'depth{d}']['tps']:.1f}{mark(b[f'depth{d}']['thermal'])}"
                                           for d in deep) + " tok/s (16-bit KV cache).", ""]
        q8 = [d for d in (4096, *DEPTHS_FULL) if f"depth{d}_q8" in b]
        if q8:  # the engine's default cache, beside the table's 16-bit
            L += ["With the 8-bit KV cache, the default: decode at "
                  + ", ".join(f"{d // 1024}k {b[f'depth{d}_q8']['tps']:.1f}{mark(b[f'depth{d}_q8']['thermal'])} "
                              f"({b[f'depth{d}_q8']['tps'] / b[f'depth{d}']['tps'] - 1:+.0%} on 16-bit)"
                              for d in q8 if f"depth{d}" in b) + " tok/s.", ""]
        mem = [f"{name} {b[k]['footprint']['peak'] / 1e9:.2f} GB" for k, name in (("tg128", "new chat"), ("depth4096", "4k"))
               if (b.get(k) or {}).get("footprint")]
        if mem:
            L += ["Peak memory beyond the model file (the app's physical footprint): " + ", ".join(mem) + ".", ""]
    g = res.get("gen")
    if g:
        n = len(next(iter(g.values()))["runs"])
        L += [f"## Generate (tg_cli, chat prompts, {db.N_SERVED} new tokens or end of sequence; {n} runs each)", "",
              "| MTP | Decode tok/s (mean) | Token-weighted | TTFT (median) | Drafts accepted |", "|---|---|---|---|---|"]
        for k, a in g.items():
            hot = "*" if any(mark(r["thermal"]) for r in a["runs"]) else ""
            L.append(f"| {k[3:]} | {a['tps_mean']:.1f}{hot} | {a['tps_weighted']:.1f}{hot} | {a['ttft_median_s']:.2f} s | "
                     f"{a['accepted'] if k != 'mtp0' else ''} |")
        L.append("")
    dn = res.get("dense")
    if dn:
        b0, b1 = res.get("bench") or {}, dn.get("bench") or {}
        L += [f"## Dense-trit file ({dn['file']}, {dn['bytes'] / 1e9:.2f} GB) against the model", "",
              f"**Parity against the model: {dn['parity']['result']}** ("
              + ", ".join(f"{k} {v}" for k, v in dn["parity"]["generations"].items()) + ").", "",
              "| Measure | Model | Dense trits | Change |", "|---|---|---|---|"]
        for key, label in (("tg128", "tg128, tok/s"), ("pp512", "pp512, tok/s"), ("depth4096", "decode at 4k, tok/s")):
            x, y = (b0.get(key) or {}).get("tps"), (b1.get(key) or {}).get("tps")
            if y:
                L.append(f"| {label} | {f'{x:.1f}' if x else '-'} | {y:.1f} | {f'{y / x - 1:+.1%}' if x else ''} |")
        for k, a in (dn.get("gen") or {}).items():
            x, y = ((res.get("gen") or {}).get(k) or {}).get("tps_weighted"), a["tps_weighted"]
            change = f"{y / x - 1:+.1%}" if x else ""
            L.append(f"| chat, MTP {k[3:]}, tok/s (token-weighted) | {f'{x:.1f}' if x else '-'} | {y:.1f} | {change} |")
        L.append("")
    w = res.get("workloads")
    if w:
        sets = list(dict.fromkeys(s for a in w.values() for s in a))
        L += [f"## Prompt sets (thinking off, greedy, {db.WORKLOAD_TOKENS} tokens; pooled decode tok/s, drafts accepted)", "",
              "| Arm | " + " | ".join(f"{db.WORKLOAD_NAME[s]} ({next(a[s]['prompts'] for a in w.values() if s in a)})"
                                    for s in sets) + " |",
              "|---|" + "---|" * len(sets)]
        for k, a in w.items():
            cells = []
            for s in sets:
                x = a.get(s)
                hot = "*" if x and any(mark(r["thermal"]) for r in x["runs"]) else ""
                cells.append(f"{x['tps']:.1f}{hot}" + (f" ({x['accepted'] / x['drafts']:.0%})" if x["drafts"] else "")
                             if x else "-")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
    pr = res.get("profile")
    if pr:
        L += ["## Decode, GPU ms per stage (WHITTLE_TG_PROFILE=1, a command buffer per stage)", ""]
        stages = [k for k in next(iter(pr.values())) if not k.startswith("_")]
        L += ["| Context | " + " | ".join(stages) + " | Sum | Share FFN / DeltaNet / head / attention |",
              "|---" * (len(stages) + 3) + "|"]
        for D, x in pr.items():
            tot = sum(x[k] for k in stages)
            ffn = x.get("ffn_gate_up", 0) + x.get("ffn_down", 0)
            att = sum(x.get(k, 0) for k in ("attn_qkv", "attn_core", "attn_o"))
            L.append(f"| {D}{mark(x['_thermal'])} | " + " | ".join(f"{x[k]:.2f}" for k in stages) + f" | {tot:.2f} | "
                     f"{100 * ffn / tot:.0f}% / {100 * x.get('deltanet', 0) / tot:.0f}% / {100 * x.get('head', 0) / tot:.0f}% / "
                     f"{100 * att / tot:.0f}% |")
        L.append("")
    lb = (res.get("llama") or {}).get("bench")
    if lb:
        ll = res["llama"]
        what = "The same model" if bench_csv.gguf_label(ll)[1] == "WTG2_0" else f"{ll.get('name') or ll['file']} {ll.get('quant', '')}"
        L += [f"## {what} on llama.cpp ({ll['file']}, {ll.get('fork_name', 'whittle-llama.cpp')} {ll.get('fork', '?')}, llama-bench -fa 1, "
              "one rep each)", "", "| Measure | Whittle engine | llama.cpp |", "|---|---|---|"]

        def cell(x, unit):
            if not x:
                return "–"
            return f"{x['s'] * 1000:.0f} ms{mark(x['thermal'])}" if unit == "s" else f"{x['tps']:.1f}{mark(x['thermal'])}"

        rows = [("tg128", "tg128, tok/s", "tps"), ("pp512", "pp512, tok/s", "tps")]
        rows += [(f"ttft{P}", f"time to first token, {P} tokens", "s") for P in TTFT_P]
        rows += [("depth4096", "decode at 4k, tok/s", "tps")]
        for k, name, unit in rows:
            if k in lb:
                L.append(f"| {name} | {cell((b or {}).get(k), unit)} | {cell(lb.get(k), unit)} |")
        for k, name in (("tg128", "new chat"), ("depth4096", "4k")):
            fp = (lb.get(k) or {}).get("footprint")
            efp = ((b or {}).get(k) or {}).get("footprint")
            if fp or efp:
                gbs = [f"{x['peak'] / 1e9:.2f}" if x else "–" for x in (efp, fp)]
                L.append(f"| peak memory beyond the model file, {name}, GB | {gbs[0]} | {gbs[1]} |")
        L.append("")
    if any("*" in l for l in L if l.startswith("|")):
        L += [footnote(), ""]
    if res.get("workload_energy"):
        L += [workload_energy_table(res["workload_energy"])]
    if res.get("energy"):
        L += [energy_table(res["energy"])]
    elif res.get("bench") or res.get("gen"):
        L += [energy_missing(res)]
    if res.get("memory"):
        L += [memory_table(res["memory"]["jobs"])]
    L += ["Qwen3.5-9B BF16 (17.9 GB) does not fit on an iPhone.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the Mac's copy of the .whittlebin that is (or will be) on the phone")
    ap.add_argument("--device", help="devicectl identifier (default: the one attached iPhone)")
    ap.add_argument("--build", action="store_true", help="build and install WhittleBench first")
    ap.add_argument("--llama-ios", help="with --build: whittle-llama.cpp's iOS build directory, to link llama-bench "
                                        "into the app (ios/iphone_setup.sh --with-llama-cpp makes it)")
    ap.add_argument("--gguf", help="llama: the Mac's copy of the model as a GGUF, on the phone (or pushed with "
                                   "--push-model) as Documents/model.gguf")
    ap.add_argument("--gguf-model-id", help="llama: the GGUF's model column in the CSVs (default: from its general.name, "
                                            "e.g. qwen35-9b for Qwen3.5-9B, bonsai2-ternary-9b for Ternary-Bonsai-2-9B)")
    ap.add_argument("--push-model", action="store_true", help="copy --model to the phone (2.5 GB), and --dense with it")
    ap.add_argument("--dense", help="dense: the Mac's copy of the WTG1_0 file (whittle-9b-WTG1_0.whittlebin), on the phone "
                                    "as Documents/dense.whittlebin")
    ap.add_argument("--vision", help="memory: the Mac's copy of the vision whittlebin, copied to the phone as "
                                     "Documents/vision/vision.whittlebin with --push-model")
    ap.add_argument("--short", action="store_true", help="skip the 4,096-token jobs")
    ap.add_argument("--full", action="store_true", help="bench: decode at 16k and 32k too")
    ap.add_argument("--only", default=STEPS, help=f"comma list of {STEPS}")
    ap.add_argument("--pause", type=float, default=30, help="seconds after nominal before each timed job")
    ap.add_argument("--workload-arms", default=None,
                    help="workloads and workload_energy: comma list of mtpK or mtpK+lookupM (MTP drafts, prompt lookup's "
                         "min match); default mtp0,mtp1,mtp2 for workloads and, for workload_energy, the Mac energy "
                         f"protocol's Whittle arms, {ENERGY_ARMS}")
    ap.add_argument("--all-drafting", action="store_true",
                    help=f"workload_energy: every drafting arm, {ENERGY_ARMS_ALL}, not the protocol's three")
    ap.add_argument("--full-sets", action="store_true",
                    help="workload_energy: every prompt of each set (12 copy-heavy, 64 everyday, 22 coding-agent), not the "
                         "protocol's subset (4, 8 and 4)")
    ap.add_argument("--everyday-per-category", type=int, default=0,
                    help="workloads: the first N everyday prompts of each category (3: the 24-prompt set); 0 all")
    ap.add_argument("--settle-policy", help="workloads and workload_energy: every (wait for nominal before each job; "
                                            "the workloads default) or adaptive[:N] (only after a job that ends above "
                                            "nominal, and after N in a row; workload_energy's default, adaptive:4)")
    ap.add_argument("--lookup-sets", default=None,
                    help="workloads and workload_energy: the sets the +lookup arms run on (lookup drafts from the "
                         "context, so it pays where answers copy it; 'all' for every set); default copy_heavy,agentic "
                         "for workloads, all for workload_energy (as on the Mac, where MTP 2 + lookup 8 is the "
                         "protocol's only 2-draft arm)")
    ap.add_argument("--energy-chunk", type=int, default=ENERGY_CHUNK,
                    help="workload_energy: prompts per Power Profiler recording (over Wi-Fi, recordings past about "
                         "5 minutes drop, so keep pieces short)")
    ap.add_argument("--energy-retries", type=int, default=ENERGY_RETRIES,
                    help="energy and workload_energy: times a dropped recording is run again before it is marked missing")
    ap.add_argument("--energy-repeats", type=int, default=1,
                    help="energy and workload_energy: run every arm N times in this sitting (the order alternating "
                         "round by round) and report the mean and the range")
    ap.add_argument("--energy-files", default=None,
                    help="energy and workload_energy: model, dense or model,dense (default: model, and dense with "
                         "--dense); rerun one file's arms without rerunning the other's")
    ap.add_argument("--brightness", type=float, default=0.5,
                    help="energy and workload_energy: the display brightness (0 to 1) the app sets for every job, "
                         "since whole-phone power includes the display; turn Auto-Brightness off "
                         "(Settings > Accessibility > Display & Text Size); a negative value leaves it as it is")
    ap.add_argument("--set-prompts", type=int, default=0,
                    help="workloads and workload_energy: the first N copy-heavy and coding-agent prompts; 0 all")
    ap.add_argument("--workload-sets", default=None,
                    help=f"workloads: comma list of {','.join(db.WORKLOADS)}")
    ap.add_argument("--greedy-only", action="store_true", help="gen with the greedy sampler only (a third of the time)")
    ap.add_argument("--env", default="", help="WHITTLE_* variables for every job, ';'-separated, e.g. WHITTLE_TG_MM=0;WHITTLE_KV=q8")
    ap.add_argument("--sweep", action="append", default=[], metavar="ENV",
                    help="a setting to compare (';'-separated WHITTLE_* variables; '' is the default); give it twice or more. "
                         "Runs only the sweep: --sweep-jobs on each, interleaved over --rounds")
    ap.add_argument("--sweep-jobs", default="decode,mtp2", help=f"comma list of {','.join(SWEEP_JOBS)}")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-wait", type=float, default=3600, help="seconds to wait for nominal before giving up")
    ap.add_argument("--settle", default="nominal", help="before each timed job: nominal (wait for it, then --pause), or "
                                                       "idle:SECONDS (that long with nothing launched, then run at whatever "
                                                       "thermal state; tables mark such results with *)")
    ap.add_argument("--battery-wh", type=float, help="energy: the phone's battery capacity in Wh (its spec, or measured)")
    ap.add_argument("--energy-tokens", type=int, default=1024, help="energy: decode length")
    ap.add_argument("--idle-seconds", type=float, default=30.0,
                    help="energy and workload_energy: seconds of the phone's idle draw (display on, nothing launched) "
                         "recorded before each job, subtracted for the J/token above idle")
    ap.add_argument("--by", help="who ran it, for the CSVs' by column (default: git config user.name)")
    ap.add_argument("--out", help="result directory (default results/ios_bench_<phone>_<date>; an existing one is added to)")
    a = ap.parse_args()
    a.workload_sets_given = a.workload_sets is not None
    a.workload_sets = a.workload_sets or "copy_heavy,everyday"  # the speed step's default
    def parse_sets(spec):
        return None if spec == "all" else set(filter(None, spec.split(",")))
    lookup_sets = parse_sets(a.lookup_sets or "copy_heavy,agentic")  # workloads
    energy_lookup_sets = parse_sets(a.lookup_sets or "all")  # workload_energy
    if a.settle_policy:
        Cooling(a.settle_policy)  # a bad policy fails here, before any step runs
    bad = [w for w in a.workload_sets.split(",") if w and w not in db.WORKLOADS]
    if bad:  # before any step runs, not after the earlier ones are done
        ap.error(f"--workload-sets: unknown {','.join(bad)} (known: {','.join(db.WORKLOADS)})")
    global MAX_WAIT_S, LONG, SETTLE, FULL, POWER_LEAD_S
    POWER_LEAD_S = a.idle_seconds
    MAX_WAIT_S = a.max_wait
    LONG = not a.short
    FULL = a.full
    SETTLE = a.settle
    if SETTLE != "nominal" and not re.fullmatch(r"idle:\d+(\.\d+)?", SETTLE):
        sys.exit("--settle is nominal or idle:SECONDS")
    if "dense" in a.only.split(",") and not a.dense:
        sys.exit("--only dense needs --dense, the Mac's copy of the WTG1_0 file (dense)")
    energy_files = tuple(filter(None, (a.energy_files or ("model,dense" if a.dense else "model")).split(",")))
    if not energy_files or set(energy_files) - {"model", "dense"}:
        sys.exit("--energy-files is model, dense or model,dense")
    if "dense" in energy_files and not a.dense:
        sys.exit("--energy-files dense needs --dense, the Mac's copy of the WTG1_0 file (dense) that is on the phone")
    if a.energy_repeats < 1 or a.energy_retries < 0:
        sys.exit("--energy-repeats is 1 or more and --energy-retries 0 or more")
    if a.brightness > 1:
        sys.exit("--brightness is between 0 and 1 (a negative value leaves the phone's as it is)")
    if "memory" in a.only.split(",") and not a.vision:
        sys.exit("memory needs --vision: the Mac's copy of the vision whittlebin on the phone (or pushed with --push-model)")
    dev = a.device or find_iphone()
    model = Path(a.model).expanduser()
    if a.build:
        build(dev, a.llama_ios)
    if a.push_model:
        log(f"copying {model.name} to the phone ...")
        push(dev, model, "Documents/model.whittlebin")
        if a.vision:
            log(f"copying {Path(a.vision).name} to the phone ...")
            push(dev, Path(a.vision).expanduser(), "Documents/vision/vision.whittlebin")
        if a.gguf:
            log(f"copying {Path(a.gguf).name} to the phone ...")
            push(dev, Path(a.gguf).expanduser(), f"Documents/{LLAMA_GGUF}")
        if a.dense:
            log(f"copying {Path(a.dense).name} to the phone ...")
            push(dev, Path(a.dense).expanduser(), "Documents/dense.whittlebin")
    env = dict(kv.split("=", 1) for kv in a.env.split(";") if kv)
    pinfo = device_info(dev)
    out = Path(a.out or f"results/ios_bench_{(pinfo['device'] or 'iPhone').replace(' ', '_')}_{datetime.date.today()}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ios_bench.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    res.update({"date": str(datetime.date.today()), "engine": installed_rev(), "pause_s": a.pause, "settle": a.settle, "env": env,
                "model": {"file": model.name, "sha256": db.sha256(model), "bytes": model.stat().st_size}})
    ph = Phone(dev, out, a.pause, env)
    # the device as the app sees it: GPU family, memory budget, thermal state
    _, _, info = ph.run("probe", ["--time", "decode:0:4", "--reps", "1", "--ctx", "64"], timed=False)
    res["phone"] = {**pinfo, **{k: info[k] for k in ("gpu", "apple10", "apple9", "gpu_budget", "ram", "lowpower")},
                    "battery": info.get("battery_start")}
    log(f"{pinfo['device']} iOS {pinfo['os']}: {info['gpu']}, Apple10 {info['apple10']}, "
        f"GPU budget {info['gpu_budget'] / 2**30:.1f} GB, thermal {info['thermal_start']}")
    only = set() if a.sweep else set(a.only.split(","))
    save = lambda: path.write_text(json.dumps(res, indent=1))  # noqa: E731
    if "parity" in only:
        res["parity"] = parity(ph, dev, out, kv=db.PARITY_KV[0])
        res["parity_f16"] = parity(ph, dev, out, kv="f16")
        ref_path = REPO / "tools/device_bench/refs" / f"{res['model']['sha256'][:12]}.json"
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
        res["parity_verdict"] = db.compare(res["parity"], ref, res["parity_f16"])
        res["parity_verdict"]["result"] = db.verdict(res["parity_verdict"])
        log(f"parity: {res['parity_verdict']['result']}")
        save()
    if "bench" in only:
        res["bench"] = bench(ph)
        res["bench"]["decode_gb"] = db.decode_bytes(model) / 1e9
        save()
    if "gen" in only:
        res["gen"] = gen(ph, db.SAMPLERS[:1] if a.greedy_only else db.SAMPLERS)
        save()
    if "dense" in only:
        if not a.dense:
            sys.exit("dense: pass --dense, the Mac's copy of the WTG1_0 file (dense) that is on the phone")
        dn = Path(a.dense).expanduser()
        res["dense"] = {"file": dn.name, "sha256": db.sha256(dn), "bytes": dn.stat().st_size,
                        **dense_step(ph, res, a.greedy_only)}
        save()
    if "workloads" in only:
        res.setdefault("workloads", {})
        for k, sets in workloads(ph, [w for w in a.workload_sets.split(",") if w], parse_arms(a.workload_arms or "mtp0,mtp1,mtp2"),
                                 a.everyday_per_category, a.set_prompts, a.settle_policy or "every", lookup_sets).items():
            res["workloads"].setdefault(k, {}).update(sets)
        save()
    if "profile" in only:
        res["profile"] = profile(ph, depths=(0, 4096) if LONG else (0,))
        save()
    if "llama" in only:
        if not a.gguf:
            sys.exit("llama needs --gguf (the model as a GGUF, made by whittle-llama.cpp's convert_whittlebin_to_gguf.py)")
        g = Path(a.gguf).expanduser()
        rev, fork = HERE / "build" / "llama_rev.txt", HERE / "build" / "llama_fork.txt"
        meta = bench_csv.gguf_meta(g)  # the GGUF's own model and quant, so its rows aren't labelled Whittle
        mid = a.gguf_model_id or bench_csv.gguf_model_id(meta.get("name"))
        if not mid:
            sys.exit(f"{g.name} is {meta.get('name') or 'unnamed'} ({meta.get('quant', '?')}): pass --gguf-model-id, "
                     "its model column in the CSVs")
        log(f"llama: {g.name}, {meta.get('name')} {meta.get('quant')}, model {mid}")
        res["llama"] = {"file": g.name, "sha256": db.sha256(g), "bytes": g.stat().st_size, **meta, "model_id": mid,
                        "fork": rev.read_text().strip() if rev.exists() else "unknown",
                        "fork_name": fork.read_text().strip() if fork.exists() else "whittle-llama.cpp", "bench": llama(ph)}
        save()
    missing = 0
    if "energy" in only:
        if res["phone"]["battery"]["state"] != "unplugged":
            sys.exit(f"energy: the phone is on external power ({res['phone']['battery']['state']}); iOS reports no "
                     "battery drain then, so unplug it first")
        power_preflight(ph, out)
        old_en = res.get("energy") or {}
        sides = ("whittle", "llama", "dense")

        def save_energy(en):  # after every recording: this run's sides over the earlier run's
            joined = merge_measured({k: v for k, v in old_en.items() if k in sides}, {k: v for k, v in en.items() if k in sides}) \
                if old_en.get("tokens") == en["tokens"] else {k: v for k, v in en.items() if k in sides}
            res["energy"] = {**{k: v for k, v in en.items() if k not in sides}, **joined}
            res.pop("energy_skipped", None)
            save()
        energy_env(ph, a.brightness)
        save_energy(energy(ph, out, a.battery_wh, a.energy_tokens, gguf=bool(a.gguf), files=energy_files,
                           retries=a.energy_retries, repeats=a.energy_repeats, checkpoint=save_energy))
        ph.env = dict(env)
        missing += sum("missing" in res["energy"][k] for k in sides if k in res["energy"])
    if "workload_energy" in only:
        if res["phone"]["battery"]["state"] != "unplugged":
            sys.exit(f"workload_energy: the phone is on external power ({res['phone']['battery']['state']}); iOS reports "
                     "no battery drain then, so unplug it first")
        power_preflight(ph, out)
        # energy's own defaults, the Mac energy protocol's: 8 coding prompts (4 copy-heavy, 4 coding-agent) against 8
        # everyday ones, since drafting's gains differ by kind of text (everyday chat is the headline), with plain,
        # MTP 1 and MTP 2 + lookup 8 on every set, unless the flags say otherwise (--full-sets, --all-drafting)
        e_sets = a.workload_sets if a.workload_sets_given else "copy_heavy,everyday,agentic"
        old = res.get("workload_energy") or {}

        def save_we(we):  # after every arm: a later run of other arms on the same sets joins the earlier ones
            j = dict(we)
            if old and old.get("sets") == we["sets"]:
                j["arms"] = merge_measured(old.get("arms", {}), we["arms"])
            res["workload_energy"] = j
            save()
        energy_env(ph, a.brightness)
        save_we(workload_energy(ph, out, a.battery_wh, [w for w in e_sets.split(",") if w],
                                parse_arms(a.workload_arms or (ENERGY_ARMS_ALL if a.all_drafting else ENERGY_ARMS)),
                                a.everyday_per_category or (0 if a.full_sets else 1),
                                a.set_prompts or (0 if a.full_sets else 4),
                                files=energy_files, policy=a.settle_policy or "adaptive:4",
                                lookup_sets=energy_lookup_sets,
                                chunk=a.energy_chunk, retries=a.energy_retries, repeats=a.energy_repeats,
                                checkpoint=save_we))
        ph.env = dict(env)
        missing += sum("missing" in x for x in res["workload_energy"]["arms"].values())
    if "memory" in only:
        v = Path(a.vision).expanduser()
        res["memory"] = {"vision": {"file": v.name, "sha256": db.sha256(v), "bytes": v.stat().st_size},
                         "jobs": memory(dev, out, info["apple10"])}
        missing += sum("missing" in r for r in res["memory"]["jobs"].values())
        save()
    if a.sweep:
        variants = [(v, dict(kv.split("=", 1) for kv in v.split(";") if kv)) for v in a.sweep]
        res.setdefault("sweeps", []).append({"jobs": a.sweep_jobs, "rounds": a.rounds, "pause_s": a.pause,
                                             "when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                                             "results": sweep(ph, variants, a.sweep_jobs.split(","), a.rounds)})
        save()
        t = sweep_table(res["sweeps"][-1]["results"])
        (out / f"sweep_{len(res['sweeps'])}.md").write_text(t + "\n")
        print(t)
        return
    (out / "summary.md").write_text(summary(res))
    print(summary(res))
    bench_csv.write(out, a.by)
    if missing:
        sys.exit(f"{missing} result(s) missing (see {path})")


if __name__ == "__main__":
    main()
