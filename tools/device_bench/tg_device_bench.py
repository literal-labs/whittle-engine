#!/usr/bin/env python3
"""One command for Whittle's numbers on any Apple-silicon Mac: parity against the reference Mac,
served chat requests and the standard on-device bench. Writes one JSON file and a summary.md.

  make tg                                                              # once
  tools/device_bench/tg_device_bench.py --model whittle-9b-WTG2_0.whittlebin  # 25-35 min on an M5, on mains, Mac left alone
  tools/device_bench/tg_device_bench.py --model ... --only parity      # two minutes, battery is fine
  tools/device_bench/tg_device_bench.py --model ... --smoke --allow-battery  # ~1 min: the whole bench, briefly (a check of the tool)
  tools/device_bench/tg_device_bench.py --model ... --make-ref         # on the reference Mac

What it runs, in order (--only picks a subset):

- parity: greedy generations of three prompts (short, thinking on, a ~3k-token prompt) with MTP off
  and with 2 drafts, and every position's logits over a fixed text (tg_cli --dump), with the 8-bit
  KV cache and again with the 16-bit one. Against the reference's runs with the same cache in
  refs/<model sha256[:12]>.json, on both prefill paths (the M5's and the M1-M4's): the
  dump's sha256 (equal = bit-identical logits), argmax agreement, and each generation token for
  token. Within this Mac, MTP 2 must give the same tokens as MTP off.
- served (the headline): tg_server with MTP off, 1 and 2 drafts, 4 prompts x 3 samplers x 512
  tokens. Client-side decode tok/s and TTFT, and macmon's CPU + GPU + ANE power over each reply's decode
  (tokens per joule). With --lookup M, the same three again with prompt lookup on (tg_server
  --lookup M), beside them in the table, with each prompt's rate (lookup pays on the copy prompt);
  parity then also checks that MTP 2 with lookup gives MTP off's tokens.
- workloads: the prompt sets of workloads.json, by default the Mac energy protocol's subset
  (tools/mac_energy/run_suite.sh): 4 copy-heavy prompts (edit or test a module and return it), 8 everyday ones
  (one per category) and 4 coding-agent turns whose answers copy what the context holds; --full-sets takes all
  of them (12, 64 and 22). Each prompt through the chat template with thinking off (the server's /v1/render),
  completed greedily for 256 tokens with end of sequence ignored (/v1/completions); a set's rate is its pooled
  tokens over its pooled decode seconds (the server's own timings), with the pooled draft acceptance, and its
  energy macmon's over the whole set, prompts included, on every basis, total and net of idle. tg_server's arms
  (--arms) are by default the protocol's: plain, MTP 1, and MTP 2 with prompt lookup 8; --all-drafting runs
  MTP off, 1 and 2, each with lookup too (--lookup M, default 8); --no-drafting plain alone. --backend
  mlx-swift runs them on an MLX folder on MLX Swift instead (mlx_swift/'s whittle-mlx-bench, plain decoding):
    ~/.whittle/venv-mlx/bin/python tools/device_bench/tg_device_bench.py --backend mlx-swift \
        --model <MLX folder> --model-id <model column> --out <dir>
  --backend llama-server runs a GGUF on a llama.cpp llama-server (PrismML's for PQ2_0, or whittle-llama.cpp's for
  a WTG2_0 GGUF) with --server-arms of plain, mtp1-3, mtp2_lookup, mtp3_lookup and ngram, by default the
  protocol's plain, mtp3 and mtp3_lookup (a GGUF with an MTP head; --no-drafting for plain alone, --all-drafting
  for all); --backend mlx-lm an MLX folder on mlx-lm in this process:
    python3 tools/device_bench/tg_device_bench.py --backend llama-server --server <llama.cpp>/build/bin/llama-server \
        --model <GGUF> --model-id <model column> --out <dir>
    ~/.whittle/venv-mlx/bin/python tools/device_bench/tg_device_bench.py --backend mlx-lm \
        --model <MLX folder> --model-id <model column> --out <dir>
- request: the energy of one request as other ternary-model reports measure it on a Mac: a 64-token
  prompt and 512 generated tokens, the model warm, five repetitions; joules per generated token over the
  whole request, from macmon's CPU + GPU power (as powermetrics-based figures measure it) and with
  macmon's DRAM power added, each total and net of the idle draw measured before the arm. MTP off and
  2 drafts. (The other steps report CPU + GPU + ANE, without DRAM.)
- dense: with a WTG1_0 file (dense trits) beside the model (whittle-9b-WTG1_0.whittlebin, or the older name
  whittle-9b-dense.whittlebin, or --dense; --no-dense skips
  it), its greedy generations must equal the model's token for token (parity), and the bench adds it as
  an arm (whittle_dense: tg128, pp512, time to first token, decode at depth, energy).
- bench: tools/tg_bench_std.py, one round: tg128, pp512, TTFT 128-4k, decode at depth 0-32k,
  energy over a 1,024-token decode, with the 16-bit KV cache (WHITTLE_KV=f16, as llama.cpp and MLX
  keep theirs); then tg128, pp512 and decode at depth 0-32k again with the 8-bit cache, the
  engine's default, which changes decode as the context grows (--full adds the MLPerf pairs, 64k,
  16k/32k TTFT, and the whole set with the 8-bit cache).
Served chat runs with the 8-bit cache, the default (its prompts are short, so the cache hardly
matters there), and each arm's engine text names it.

Energy bases: CPU + GPU and CPU + GPU + ANE + DRAM are the headline; with DRAM and DCS beside them; the Mac's
system power and the power supply's input are supporting data only, counted with the battery not charging and a
window of 3 s or more (connect the charger straight to the Mac: through a USB-C hub one Mac's dc_in_power read
bogus). On macmon 0.12.1 sys_power reads as dc_in_power one sample late, and at a change of load sometimes equals
CPU + GPU + ANE + DRAM + DCS exactly (a stale SMC reading, it seems), so over short windows (--smoke, a short
prompt set) "system" can be the SoC and DRAM sum.

Served and bench refuse to start on battery or in Low Power Mode (it caps the GPU's clock); an
idle-power check before each served arm, each bench arm and each energy run flags the result BUSY
when something else is loading the Mac, and names the processes using the most CPU.
"""


import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "mlx_bench"))  # mlx_bench: MLX Swift's binary and versions, for --backend mlx-swift
import bench_csv  # noqa: E402
import tg_bench_std as bs  # noqa: E402  (Power, cool, power_source)

MODEL_NAME = "whittle-ternary-9b"
# A Mac at rest draws well under 1 W (an M5: 0.2-0.4 W, macmon CPU + GPU + ANE). Above this, with
# nothing of ours running, something else is working (a call, a build, indexing) and the speed
# and energy that follow aren't the engine's alone: the arm is kept but flagged BUSY.
IDLE_MAX_W = bs.IDLE_MAX_W


def log(m):
    print(m, file=sys.stderr, flush=True)


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ machine


def machine():
    d = json.loads(sh("system_profiler", "SPHardwareDataType", "SPDisplaysDataType", "-json") or "{}")
    hw = (d.get("SPHardwareDataType") or [{}])[0]
    gpu = (d.get("SPDisplaysDataType") or [{}])[0]
    chip = hw.get("chip_type") or sh("sysctl", "-n", "machdep.cpu.brand_string")
    name = hw.get("machine_name", "Mac")
    short = chip.replace("Apple ", "")
    return {"device": f"{short} {name}", "chip": chip, "model_id": hw.get("machine_model"),
            "cpu_cores": hw.get("number_processors"), "gpu_cores": gpu.get("sppci_cores"),
            "metal": gpu.get("spdisplays_mtlgpufamilysupport"),
            "mem_gb": int(sh("sysctl", "-n", "hw.memsize")) / 2**30, "os": platform.mac_ver()[0],
            "os_build": sh("sw_vers", "-buildVersion"), "power": bs.power_source(), "low_power": low_power(),
            "energy_mode": bs.energy_mode(), "macmon": bs.macmon_version(),
            "dram_fields": bs.DRAM_FIELDS, "display": bs.display_state()}


def low_power():
    """Low Power Mode on (pmset's lowpowermode 1, or powermode 1 on a Mac with the three-way setting): True or
    False, or "" when pmset says neither."""
    mode = bs.energy_mode()
    return mode == "Low Power Mode" if mode else ""


def mode_slug():
    """The energy mode for a default folder name: a High Power run and an Automatic one never share a folder."""
    return {"High Power Mode": "_high-power", "Low Power Mode": "_low-power", "Automatic": "_automatic"}.get(
        bs.energy_mode(), "")


def engine_rev(bin_dir):
    rev = sh("git", "-C", str(bin_dir), "rev-parse", "--short", "HEAD") or "unknown"
    dirty = sh("git", "-C", str(bin_dir), "status", "--porcelain", "--untracked-files=no")
    return rev + ("+dirty" if dirty else "")


def decode_bytes(path):
    """Bytes of weights a decode step reads from a .whittlebin: every tensor but the embedding table (a token
    reads one row of it), the MTP head (plain decode doesn't run it) and the tokenizer. The KV cache and the
    DeltaNet state come on top, and grow with the context."""
    with open(path, "rb") as f:
        f.seek(8)  # WHITLBIN
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    return sum(t["nbytes"] for t in header["tensors"]
               if not t["name"].startswith(("token_embd.", "mtp.", "tokenizer.")))


def read_bandwidth(bin_dir, model, mb=2048):
    """The GPU's sustained read bandwidth, GB/s (tg_cli --time bw), or None."""
    p = subprocess.run([str(Path(bin_dir).resolve() / "tg_cli"), str(model), "--time", f"bw:{mb}", "--reps", "5"],
                       capture_output=True, text=True)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])["gbps"]
    except (IndexError, ValueError, KeyError):
        return None


def bandwidth_line(gbps, gb, tps):
    """How close decode is to the memory's limit: tg128 x the weights a token reads, against the read bandwidth."""
    eff = tps * gb
    return (f"Decode reads {gb:.2f} GB of weights a token (the model file less its embedding table, of which a token "
            f"reads one row, and the MTP head): tg128 at {tps:.1f} tok/s is {eff:.0f} GB/s, {100 * eff / gbps:.0f}% of "
            f"this GPU's read bandwidth, {gbps:.0f} GB/s (tg_cli --time bw)"
            + ("; above 100%, so the read bandwidth was measured while something else used the memory: re-run on an idle "
               "device." if eff > gbps else "."))


def model_parts(path):
    """A model's weight files: the file, or an MLX folder's safetensors in name order."""
    return sorted(path.glob("*.safetensors")) if path.is_dir() else [path]


def sha256(path, bufsize=1 << 24):
    """A file's sha256; an MLX folder's is its safetensors' (model_parts), hashed as one stream."""
    h = hashlib.sha256()
    for part in model_parts(Path(path)):
        with open(part, "rb") as f:
            while b := f.read(bufsize):
                h.update(b)
    return h.hexdigest()


def on_mains():
    return bs.power_source().startswith("AC Power")


# ------------------------------------------------------------------ parity

DUMP_TEXT = ("The quick brown fox jumps over the lazy dog. In computer science, a hash table is a data "
             "structure that implements an associative array, also called a dictionary or simply map; an "
             "associative array is an abstract data type that maps keys to values. A hash table uses a hash "
             "function to compute an index, also called a hash code, into an array of buckets or slots, from "
             "which the desired value can be found.")


def long_prompt():
    """~2k tokens, deterministic: enough to take the batched prefill (matrix units on an M5)."""
    towns = ["Leeds", "Bergen", "Utrecht", "Gdansk", "Porto", "Tallinn", "Lyon", "Aarhus", "Cork", "Graz"]
    goods = ["crates of apples", "barrels of oil", "rolls of cloth", "sacks of grain", "boxes of nails"]
    lines = [f"Item {i + 1}: the warehouse in {towns[(i * 7) % 10]} holds {(i * 37) % 500 + 20} "
             f"{goods[(i * 3) % 5]}, last counted on day {(i * 11) % 28 + 1}." for i in range(110)]
    return ("Here is an inventory list.\n\n" + "\n".join(lines) +
            "\n\nWhich town's warehouses hold the most items in total? Explain how you worked it out.")


PARITY = [  # name, prompt, thinking, new tokens
    ("short", "Explain what a hash map is in two sentences.", False, 128),
    ("think", "A train leaves at 9:40 and travels 214 km at 83 km/h, then 96 km at 64 km/h after a 12 minute "
              "stop. When does it arrive? Show your reasoning.", True, 256),
    ("long", long_prompt(), False, 128),
]


def tg_cli(bin_dir, model, *args, env=None):
    cmd = [str(bin_dir / "tg_cli"), str(model), "--metal", *args]
    p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd[:3])} ...: {p.stderr[-1500:]}")
    return json.loads(p.stdout.strip().splitlines()[-1]), p.stderr


def lookup_args(lookup):
    """tg_cli's and tg_server's prompt-lookup flags for (M, K): [] when M is 0 (off)."""
    m, k = lookup or (0, 0)
    return (["--lookup", str(m)] + (["--lookup-draft", str(k)] if k else [])) if m else []


def lookup_name(lookup):
    m, k = lookup
    return f"lookup {m}" + (f", drafts up to {k}" if k else "")


# The KV caches parity checks, the engine's default first: each run names its cache, so a change of default
# can't turn a reference recorded with one cache into a comparison against the other.
PARITY_KV = ("q8", "f16")


def parity(bin_dir, model, out, env=None, lookup=None, kv="q8"):
    env = {**(env or {}), "WHITTLE_KV": kv}
    res = {"kv": kv, "generations": {}}
    runs = [(k, []) for k in (0, 2)] + ([(2, lookup_args(lookup))] if lookup_args(lookup) else [])
    for name, prompt, think, n in PARITY:
        for k, lk in runs:
            args = ["-p", prompt, "--chat", "-n", str(n), "--greedy-ids", "--mtp", str(k), "--ctx", "8192", *lk]
            if not think:
                args.append("--no-think")
            r, err = tg_cli(bin_dir, model, *args, env=env)
            stat = next((l for l in err.splitlines() if l.startswith("[tg] prompt")), "")
            g = res["generations"][f"{name}_mtp{k}" + ("_lookup" if lk else "")] = {"tokens": r["tokens"], "stats": stat}
            lstat = next((l for l in err.splitlines() if l.startswith("[tg] lookup")), "")
            if lstat:
                g["lookup"] = lstat
            log(f"parity {name} mtp {k}{' + ' + lookup_name(lookup) if lk else ''}: {len(r['tokens'])} tokens; {stat[5:]}"
                + (f"; {lstat[5:]}" if lstat else ""))
    dump = out / "logits.f32"
    r, _ = tg_cli(bin_dir, model, "-p", DUMP_TEXT, "--dump", str(dump), env=env)
    res["dump"] = {"sha256": sha256(dump), "argmax": r["ids"], "bytes": dump.stat().st_size}
    dump.unlink()
    return res


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def against(p, rp):
    rd, md = rp["dump"], p["dump"]
    agree = sum(x == y for x, y in zip(rd["argmax"], md["argmax"]))
    gens = {}
    for key, g in p["generations"].items():
        if key not in rp["generations"]:  # a lookup generation: checked within this Mac (compare)
            continue
        d = first_diff(rp["generations"][key]["tokens"], g["tokens"])
        gens[key] = "identical" if d is None else f"differs from token {d}"
    return {"logits": "bit-identical" if rd["sha256"] == md["sha256"] else "differ",
            "argmax_agreement": f"{agree}/{len(rd['argmax'])}", "generations": gens}


# A reference's parity runs: key, prefill path, and the cache it used (a reference from before parity named its
# cache was recorded with the 16-bit cache, then the default).
REF_RUNS = (("parity", "default_path"), ("parity_fallback", "fallback_path"),
            ("parity_f16", "default_path"), ("parity_f16_fallback", "fallback_path"))


def ref_paths(ref, kv):
    """The reference's runs with cache kv, by prefill path."""
    return {path: ref[key] for key, path in REF_RUNS if ref.get(key) and ref[key].get("kv", "f16") == kv}


def compare(p, ref, p_f16=None):
    """Verdicts for each cache parity ran (p with the default cache, p_f16 with the 16-bit one, under "f16"):
    within this Mac (MTP lossless), and against the reference Mac's two prefill paths with the same cache:
    its default (on an M5, the matrix-unit GEMM and flash attention) and the one every other GPU
    takes (WHITTLE_TG_MM=0: the bit-plane GEMM, llama.cpp's flash attention). The GEMMs give the
    same integers; the two attention kernels add in different orders, so a long prompt can turn at
    a near-tie. An M1-M4 should match the second; an M5 the first."""
    v = compare_one(p, ref)
    if p_f16:
        v["f16"] = compare_one(p_f16, ref)
    return v


def compare_one(p, ref):
    v = {"kv": p.get("kv", "f16"), "mtp_lossless": {}, "vs_ref": None}
    for name, *_ in PARITY:
        d = first_diff(p["generations"][f"{name}_mtp0"]["tokens"], p["generations"][f"{name}_mtp2"]["tokens"])
        v["mtp_lossless"][name] = "identical" if d is None else f"differs from token {d}"
        if f"{name}_mtp2_lookup" in p["generations"]:
            d = first_diff(p["generations"][f"{name}_mtp0"]["tokens"], p["generations"][f"{name}_mtp2_lookup"]["tokens"])
            v.setdefault("lookup_lossless", {})[name] = "identical" if d is None else f"differs from token {d}"
    paths = ref_paths(ref, v["kv"]) if ref else {}
    if paths:
        v["vs_ref"] = {"ref_device": ref["machine"]["device"], "ref_engine": ref["engine"],
                       **{path: against(p, rp) for path, rp in paths.items()}}
    return v


KV_NAME = {"q8": "8-bit cache", "f16": "16-bit cache"}


def verdict(v):
    """One line for a tester: PASS, or FAIL and why, over each cache parity ran. Against the reference, either
    path may match."""
    parts = [verdict_one(v)] + ([verdict_one(v["f16"])] if v.get("f16") else [])
    bad = [f"{KV_NAME.get(k, k)}: {x}" for k, ok, x in parts if not ok]
    if bad:
        return "FAIL: " + "; ".join(bad)
    return "PASS (" + "; ".join(f"{KV_NAME.get(k, k)}: {x}" for k, ok, x in parts) + ")"


def verdict_one(v):
    """(cache, passed, what): one cache's verdict."""
    bad = [f"MTP 2 not lossless on '{k}' ({d})" for k, d in v["mtp_lossless"].items() if d != "identical"]
    bad += [f"MTP 2 + lookup not lossless on '{k}' ({d})" for k, d in (v.get("lookup_lossless") or {}).items()
            if d != "identical"]
    ref, kv = v.get("vs_ref"), v.get("kv", "f16")
    if not ref:
        return (kv, False, "; ".join(bad)) if bad else (kv, True, "within this device; no reference with this cache")
    paths = {k: x for k, x in ref.items() if k.endswith("_path")}
    ok = [k for k, x in paths.items()
          if x["logits"] == "bit-identical" and all(g == "identical" for g in x["generations"].values())]
    if not ok:
        bad.append("no reference path matches: " + "; ".join(
            f"{k.replace('_', ' ')}: logits {x['logits']}, "
            f"{sum(g == 'identical' for g in x['generations'].values())}/{len(x['generations'])} generations identical"
            for k, x in paths.items()))
    return (kv, False, "; ".join(bad)) if bad else (kv, True, f"matches the {ref['ref_device']}'s {ok[0].replace('_', ' ')}")


# ------------------------------------------------------------------ arms

LABEL = {"whittle": "Whittle ternary 9B"}


def bench_arms(ctx):
    """name, family, model file, tg_bench_std kind, setting suffix, engine text, TTFT setting."""
    eng = ctx["engine"]
    # The 16-bit cache for the headline measures (as llama.cpp and MLX keep theirs, and as every earlier row was), and
    # the 8-bit default beside it: decode at depth, where the two differ (the whole set with --full).
    arms = [("whittle", "whittle", ctx["model"], "whittle", "", f"Whittle tg_cli, Metal, whittle-engine {eng}, f16 KV cache", eng),
            ("whittle_q8", "whittle", ctx["model"], "whittle", ", 8-bit KV cache",
             f"Whittle tg_cli, Metal, whittle-engine {eng}, q8 KV cache (WHITTLE_KV=q8)", f"{eng}, 8-bit KV cache")]
    if ctx.get("dense"):  # the WTG1_0 file (dense, 5 trits a byte), its own arm with the 16-bit cache
        arms.append(("whittle_dense", "whittle", ctx["dense"], "whittle", ", dense trits",
                     f"Whittle tg_cli, Metal, whittle-engine {eng}, f16 KV cache, WTG1_0 file (dense)", f"{eng}, dense trits"))
    return [x for x in arms if x[1] in ctx["families"] and x[2]]


SERVED_KV = "q8"  # served chat runs with the engine's default cache, named in each arm's engine text


def tg_arm(ctx, k, look):
    """One tg_server arm: name, family, model file, server command, MTP drafts, engine text, prompt lookup (M, K)
    or None."""
    tg, eng = str(ctx["bin_dir"] / "tg_server"), ctx["engine"]
    name = f"whittle_{'mtp%d' % k if k else 'plain'}" + (f"_lookup{look[0]}" if look else "")
    text = (f"Whittle tg_server, Metal, whittle-engine {eng}, 8-bit KV cache"
            + (f", MTP {k} draft{'s' if k > 1 else ''}" if k else "")
            + ((" + " if k else ", ") + f"prompt {lookup_name(look)}" if look else ""))
    return (name, "whittle", ctx["model"],
            [tg, str(ctx["model"]), "--ctx", "4096", "--mtp-greedy", str(k), "--mtp-sampled", str(k), *lookup_args(look)],
            k, text, look)


def served_arms(ctx):
    """The served and request steps' arms (tg_arm's tuple): MTP off, 1 and 2 drafts; with --lookup, each a second
    time with prompt lookup on."""
    lk = ctx.get("lookup") if (ctx.get("lookup") or (0, 0))[0] else None
    if not ctx["model"] or "whittle" not in ctx["families"]:
        return []
    return [tg_arm(ctx, k, look) for look in ([None, lk] if lk else [None]) for k in (0, 1, 2)]


# The workloads step's tg_server arms (--arms): the Mac energy protocol's by default, plain, MTP 1, and MTP 2 with
# prompt lookup 8 (tools/mac_energy/run_suite.sh); --all-drafting: MTP off, 1 and 2, each with lookup too;
# --no-drafting: plain only.
TG_ARMS = "plain,mtp1,mtp2_lookup8"


def tg_arms_spec(a):
    """--arms as given, else the protocol's, --all-drafting's or --no-drafting's list."""
    if a.arms:
        return a.arms
    if a.no_drafting:
        return "plain"
    if a.all_drafting:
        m = a.lookup or 8
        return ",".join(x + suf for suf in ("", f"_lookup{m}") for x in ("plain", "mtp1", "mtp2"))
    return TG_ARMS


def parse_tg_arms(spec, lookup_draft=0):
    """'plain,mtp1,mtp2_lookup8' -> [(MTP drafts, prompt lookup (M, K) or None)]; raises ValueError."""
    out = []
    for x in filter(None, spec.split(",")):
        m = re.fullmatch(r"(plain|mtp(\d+))(?:_lookup(\d+))?", x)
        if not m:
            raise ValueError(f"--arms: {x!r} is not plain, mtpK, plain_lookupM or mtpK_lookupM")
        out.append((int(m.group(2) or 0), (int(m.group(3)), lookup_draft) if m.group(3) else None))
    return out


def workload_tg_arms(ctx):
    """The workloads step's tg_server arms (tg_arm's tuple), from --arms."""
    if not ctx["model"] or "whittle" not in ctx["families"]:
        return []
    return [tg_arm(ctx, k, look) for k, look in ctx["tg_arms"]]


def gpu_budget():
    """Bytes the GPU may keep resident (Metal's recommendedMaxWorkingSetSize); macOS's default is about
    two thirds of RAM up to 36 GB and three quarters above, which is the fallback without swift."""
    p = subprocess.run(["swift", "-e", "import Metal; print(MTLCreateSystemDefaultDevice()!.recommendedMaxWorkingSetSize)"],
                       capture_output=True, text=True, timeout=120)
    if p.returncode == 0 and p.stdout.strip().isdigit():
        return int(p.stdout.strip())
    mem = int(sh("sysctl", "-n", "hw.memsize"))
    return int(mem * (0.75 if mem > 36 * 2**30 else 0.67))


def fits(path, budget, headroom=1.5 * 2**30):
    """A model (a file, or an MLX folder's safetensors) fits if its weights plus ~1.5 GB (a 32k f16 KV cache and compute buffers) are under
    the GPU budget; otherwise it would page and its numbers would measure the SSD."""
    need = sum(f.stat().st_size for f in model_parts(Path(path))) + headroom
    return need <= budget, need


# ------------------------------------------------------------------ served

# The module the "copy" prompt asks the model to edit and return: mostly copying, MTP's best case.
COPY_SRC = (HERE / "copy_prompt_input.py").read_text()
PROMPTS = [
    ("code", "Write a Python function that parses an ISO-8601 duration string such as P3DT4H12M into total "
             "seconds, with tests.", True),
    ("arith", "A train leaves at 9:40 and travels 214 km at 83 km/h, then 96 km at 64 km/h after a 12 minute "
              "stop. When does it arrive? Show your reasoning.", True),
    ("prose", "Write a short essay on why coastal towns in northern Europe developed distinctive "
              "architecture.", True),
    ("copy", "Return this Python module unchanged except: rename the function parse_rows to read_rows "
             "everywhere and add type hints to every function signature. Output only the code.\n\n" + COPY_SRC,
     False),
]
SAMPLERS = [("greedy", {"temperature": 0.0}), ("T0.6", {"temperature": 0.6, "top_p": 0.95, "top_k": 20}),
            ("T1.0", {"temperature": 1.0, "top_p": 0.95, "top_k": 20})]
N_SERVED = 512


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# The served protocol beyond SAMPLERS' fields, so it does not follow tg_server's defaults (until 30 Nov, what
# they gave these requests): per phase, thinking min_p 0 / presence 1.5, answer min_p 0.05 / presence 0.5; and
# with thinking on, a 256-token budget (the "low" effort's until 30 Nov, set by number so it stays put)
SERVED_PHASES = dict(thinking={"min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
                     answer={"min_p": 0.05, "presence_penalty": 0.5, "repetition_penalty": 1.0})
SERVED_THINK = 256


def request(url, prompt, think, samp, power, whittle=False):
    # tg_server's demo behaviour off
    body = dict(model="m", messages=[{"role": "user", "content": prompt}], max_tokens=N_SERVED, stream=True,
                ignore_eos=True, seed=7, stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": think}, **samp,
                builtin_tools=[], no_tools_system="", system_prompt="", loop_restarts=0, loop_line_repeats=0,
                answer_repeat_window=0, penalty_protect=0)
    if whittle:
        body.update(SERVED_PHASES)
        if think:
            body["thinking_budget"] = SERVED_THINK
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    first = last = None
    chunks, usage, timings = 0, None, None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            timings = d.get("timings") or timings
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.time()
                    first = first or now
                    last = now
                    chunks += 1
    n = (usage or {}).get("completion_tokens") or chunks
    out = {"ttft": first - t0, "tps": (n - 1) / (last - first) if last > first else None, "n": n,
           "drafts": (timings or {}).get("draft_n"), "accepted": (timings or {}).get("draft_n_accepted")}
    if (timings or {}).get("draft_n_lookup") is not None:  # tg_server with --lookup: lookup's share of the drafts
        out.update(lookup_drafts=timings["draft_n_lookup"], lookup_accepted=timings.get("draft_n_lookup_accepted"),
                   lookup_steps=timings.get("lookup_steps"))
    s, sec = power.span(first, last) if power and first and last > first else ([], [])
    w = bs.basis_w(s, weights=sec)["chip"] if s else None
    if w is not None and out["tps"]:
        out["all_w"] = w
        out["mwh_per_tok"] = out["all_w"] / out["tps"] / 3.6
    return out


def ready(step, name, path, power, budget):
    """Before an arm: whether it fits (else the skip reason), then a cool GPU and an idle check. Returns
    (skip reason or None, idle baseline, busy)."""
    ok, need = fits(path, budget)
    if not ok:
        why = f"doesn't fit: needs {need / 2**30:.1f} GB, the GPU may use {budget / 2**30:.1f} GB"
        log(f"{step} {name}: {why}")
        return why, None, False
    bs.cool()
    t = bs.recent_gpu_temp(power)
    hot = t is not None and t >= bs.COOL_C
    base = bs.idle(power)
    busy = base["w"] > IDLE_MAX_W
    if busy or hot:
        why = ([f"something else is drawing power (idle {base['w']:.2f} W, above {IDLE_MAX_W:.0f} W)"] if busy else []) + \
              ([f"the GPU is still above {bs.COOL_C:.0f} C from the last run"
                + (" (a smoke check skips the cool-down)" if bs.COOL_MAX_S == 0 else "")] if hot else [])
        log(f"{step} {name}: {'; '.join(why)}; measuring anyway, flagged BUSY")
    return None, base, busy or hot


class Server:
    """tg_server on a free port with the served cache, up once /health answers; stopped on exit."""

    def __init__(self, cmd, out, name):
        self.cmd, self.logpath = cmd, out / f"server_{name}.log"

    def __enter__(self):
        port = free_port()
        self.logf = open(self.logpath, "w")
        self.srv = subprocess.Popen([*self.cmd, "--port", str(port)], stdout=self.logf, stderr=subprocess.STDOUT,
                                    env={**os.environ, "WHITTLE_KV": SERVED_KV})
        self.url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(600):
                try:
                    urllib.request.urlopen(self.url + "/health", timeout=2)
                    return self
                except OSError:
                    if self.srv.poll() is not None:
                        raise RuntimeError(f"{Path(self.cmd[0]).name} exited; see {self.logpath}")
                    time.sleep(1)
            raise RuntimeError(f"{Path(self.cmd[0]).name} did not come up; see {self.logpath}")
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        self.srv.terminate()
        self.srv.wait()
        self.logf.close()


def post(url, path, body):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


# tg_server's demo behaviour off, as request() sends it
PLAIN = dict(builtin_tools=[], no_tools_system="", system_prompt="", loop_restarts=0, loop_line_repeats=0,
             answer_repeat_window=0, penalty_protect=0)


def served(arms, out, power, budget):
    res = {}
    for name, fam, path, cmd, k, engine, look in arms:
        skip, base, busy = ready("served", name, path, power, budget)
        if skip:
            res[name] = {"family": fam, "skipped": skip}
            continue
        with Server(cmd, out, name) as s:
            url = s.url
            request(url, PROMPTS[0][1], True, SAMPLERS[0][1], None, fam == "whittle")  # warm-up
            runs = []
            for pname, prompt, think in PROMPTS:
                for sname, samp in SAMPLERS:
                    r = request(url, prompt, think, samp, power, fam == "whittle")
                    r.update(prompt=pname, sampler=sname)
                    runs.append(r)
                    pw = f", {r['all_w']:.2f} W, {r['mwh_per_tok'] * 3.6:.3f} J/tok" if "all_w" in r else ""
                    log(f"served {name} {pname} {sname}: {r['tps']:.1f} tok/s, ttft {r['ttft']:.3f}s{pw}")
            a = res[name] = {"family": fam, "mtp": k, "lookup": list(look) if look else None, "engine": engine,
                             "runs": runs, "idle": base, "busy": busy,
                             "tps": statistics.mean(r["tps"] for r in runs),
                             "ttft_s": statistics.median(r["ttft"] for r in runs)}
            e = [r for r in runs if "all_w" in r]
            if e:
                a["all_w"] = statistics.mean(r["all_w"] for r in e)
                a["mwh_per_tok"] = statistics.mean(r["mwh_per_tok"] for r in e)
            if k or look:
                a["accepted"] = f"{sum(r['accepted'] or 0 for r in runs)} of {sum(r['drafts'] or 0 for r in runs)}"
            if look:
                a["lookup_accepted"] = (f"{sum(r.get('lookup_accepted') or 0 for r in runs)} of "
                                        f"{sum(r.get('lookup_drafts') or 0 for r in runs)} in "
                                        f"{sum(r.get('lookup_steps') or 0 for r in runs)} steps")
                a["by_prompt"] = {p: statistics.mean(r["tps"] for r in runs if r["prompt"] == p)
                                  for p in dict.fromkeys(r["prompt"] for r in runs)}
    return res


# ------------------------------------------------------------------ workloads

def load_workloads():
    """The three prompt sets, in order: copy_heavy, everyday (its 8 categories flattened), agentic."""
    w = json.loads((HERE / "workloads.json").read_text())
    return {"copy_heavy": w["copy_heavy"], "everyday": [p for v in w["everyday"].values() for p in v],
            "agentic": w["agentic"]}


WORKLOADS = load_workloads()


def subset_workloads(per_category=0, set_prompts=0):
    """A smaller prompt set, for energy on slow models and phones: the first per_category everyday prompts of
    each of its 8 categories, and the first set_prompts of the copy-heavy and coding-agent sets (0: all)."""
    w = json.loads((HERE / "workloads.json").read_text())
    every = [p for v in w["everyday"].values() for p in (v[:per_category] if per_category else v)]
    cut = (lambda x: x[:set_prompts]) if set_prompts else (lambda x: x)
    WORKLOADS.update({"copy_heavy": cut(w["copy_heavy"]), "everyday": every, "agentic": cut(w["agentic"])})
WORKLOAD_NAME = {"copy_heavy": "copy-heavy", "everyday": "everyday", "agentic": "coding-agent"}
WORKLOAD_TOKENS = 256


# A backend runs one arm's prompts: BACKENDS[name](arm, out) is a context manager whose ask(prompt, n) generates one
# reply (the model's chat template with thinking off, greedy, n tokens with end of sequence ignored) and returns
# that prompt's counts and its wall-clock window (Unix seconds, as macmon's samples are stamped): prompt_n, n,
# ms (decode, first token to last, so it times the reply's n - 1 later tokens), drafts, accepted, t0, t1.
# workloads() meters every backend's sets the same way, from these windows. Each backend names how it times
# (TIMED_BY), for the CSV rows' source.


class TgServerPrompts:
    """tg_server: the chat template applied by the server (/v1/render, thinking off), then a plain completion of
    that text: the chat endpoint's answer safeguards (a stray </think>, loop detection) could end a reply early."""
    TIMED_BY = ("tg_server", "the server's timings")

    @staticmethod
    def arms(ctx):
        return workload_tg_arms(ctx)

    def __init__(self, arm, out):
        self.server = Server(arm[3], out, arm[0])

    def __enter__(self):
        self.url = self.server.__enter__().url
        return self

    def __exit__(self, *_):
        self.server.__exit__()

    def ask(self, prompt, n):
        t0 = time.time()
        text = post(self.url, "/v1/render", dict(messages=[{"role": "user", "content": prompt}],
                                                 chat_template_kwargs={"enable_thinking": False}))["prompt"]
        t = post(self.url, "/v1/completions",
                 dict(model="m", prompt=text, max_tokens=n, ignore_eos=True, temperature=0.0, top_k=1, seed=0,
                      stream=False, **PLAIN))["timings"]
        # predicted_ms starts at the first token (both servers): it times each reply's n - 1 later ones
        return {"prompt_n": t.get("prompt_n"), "n": t["predicted_n"], "ms": t["predicted_ms"],
                "drafts": t.get("draft_n") or 0, "accepted": t.get("draft_n_accepted") or 0, "t0": t0, "t1": time.time()}


class MlxSwiftPrompts:
    """An MLX folder on MLX Swift: mlx_swift/'s whittle-mlx-bench --prompts, the model loaded once (before the
    warm-up, outside every set's window), fed one prompt at a time. The chat template (thinking off) is the folder's
    own, applied by its tokenizer (transformers, as mlx_bench.py's MLX Swift runs do); the binary generates as
    mlx-lm's stream_generate does (greedy, end of sequence suppressed), prefilling in mlx-swift-lm's 512-token
    steps, and stamps each prompt's start, first token and end. Models mlx-swift-lm registers run as they are
    (Ternary Bonsai 2's MLX release: its prism_hadamard_qwen35), Whittle's folder with its WhittleQwen35."""
    TIMED_BY = ("MLX Swift (whittle-mlx-bench --prompts)", "whittle-mlx-bench's timings")

    @staticmethod
    def arms(ctx):
        return mlx_swift_arms(ctx)

    @staticmethod
    def check(model, a):
        import mlx_bench
        if not (model and model.is_dir()):
            return "--backend mlx-swift: --model is an MLX folder"
        if not mlx_bench.SWIFT_BIN.exists():
            return f"{mlx_bench.SWIFT_BIN} not found: run tools/mlx_bench/setup.sh --swift (needs Xcode)"
        try:
            import transformers  # noqa: F401
        except ImportError:
            return ("--backend mlx-swift applies the folder's chat template with transformers: run this with the "
                    "venv's python from tools/mlx_bench/setup.sh")
        return None

    def __init__(self, arm, out):
        self.model, self.logpath = arm[2], out / f"mlx_swift_{arm[0]}.log"

    def __enter__(self):
        import mlx_bench
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(self.model))
        self.logf = open(self.logpath, "w")
        self.p = subprocess.Popen([str(mlx_bench.SWIFT_BIN), str(self.model), "--prompts", "-",
                                   str(mlx_bench.SWIFT_PREFILL)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.logf, text=True)
        return self

    def __exit__(self, *_):
        self.p.stdin.close()
        self.p.wait()
        self.logf.close()

    def ask(self, prompt, n):
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                            enable_thinking=False, tokenize=False)
        ids = self.tok.encode(text, add_special_tokens=False)
        self.p.stdin.write(json.dumps({"ids": ids, "n": n}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"whittle-mlx-bench exited; see {self.logpath}")
        r = json.loads(line)
        return {"prompt_n": int(r["prompt_tokens"]), "n": int(r["tokens"]), "ms": r["decode_s"] * 1e3, "drafts": 0,
                "accepted": 0, "prefill_s": r["ttft_s"], "t0": r["t_start"], "t1": r["t_end"]}


class LlamaServerPrompts:
    """A GGUF on a llama.cpp llama-server (PrismML's fork for its PQ2_0 files and their MTP head; --server): each
    prompt through the server's chat template (thinking off), greedy (temperature 0, top-k 1), end of sequence
    ignored, prompt cache off, one slot. The arms are LLAMA_ARMS (--server-arms): plain, MTP with 1-3 drafts, MTP
    with prompt lookup (the fork's ngram-simple) and ngram-simple alone."""
    TIMED_BY = ("llama.cpp llama-server", "the server's timings")

    @staticmethod
    def arms(ctx):
        v = subprocess.run([ctx["server"], "--version"], capture_output=True, text=True)
        ver = next((x.split(":", 1)[1].strip() for x in (v.stderr + v.stdout).splitlines() if x.startswith("version:")),
                   "version unknown")
        out = []
        for name in ctx["server_arms"]:
            flags, k, look = LLAMA_ARMS[name]
            cmd = [ctx["server"], "-m", str(ctx["model"]), "-ngl", "99", "-fa", "on", "-c", "8192", "-np", "1", *flags]
            out.append((f"llama_{name}", "llama", ctx["model"], cmd, k, f"llama-server ({ver}), Metal"
                        + (f", MTP {k} draft{'s' if k > 1 else ''}" if k else "")
                        + ((" + " if k else ", ") + "prompt lookup (ngram-simple)" if look else ""), look))
        return out

    @staticmethod
    def check(model, a):
        if not (model and model.is_file()):
            return "--backend llama-server: --model is a GGUF file"
        if not (a.server and Path(a.server).exists()):
            return "--backend llama-server needs --server <llama.cpp>/build/bin/llama-server"
        bad = [x for x in a.server_arms.split(",") if x not in LLAMA_ARMS]
        return f"--server-arms: {', '.join(bad)} not in {', '.join(LLAMA_ARMS)}" if bad else None

    def __init__(self, arm, out):
        self.server = Server(arm[3], out, arm[0])

    def __enter__(self):
        self.url = self.server.__enter__().url
        return self

    def __exit__(self, *_):
        self.server.__exit__()

    def ask(self, prompt, n):
        t0 = time.time()
        t = post(self.url, "/v1/chat/completions", dict(
            messages=[{"role": "user", "content": prompt}], max_tokens=n, temperature=0.0, top_k=1, seed=0,
            ignore_eos=True, cache_prompt=False, chat_template_kwargs={"enable_thinking": False}))["timings"]
        return {"prompt_n": t.get("prompt_n"), "n": t["predicted_n"], "ms": t["predicted_ms"],
                "drafts": t.get("draft_n") or 0, "accepted": t.get("draft_n_accepted") or 0, "t0": t0, "t1": time.time()}


_MTP = ["--spec-type", "draft-mtp", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
_MTP_LOOKUP = ["--spec-type", "draft-mtp,ngram-simple", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"]
LLAMA_DEFAULT_ARMS = "plain,mtp3,mtp3_lookup"  # the energy protocol's (tools/mac_energy/run_suite.sh)
LLAMA_ARMS = {  # name: (llama-server flags, MTP drafts, prompt lookup as bench_csv's [M, K] or None)
    "plain": ([], 0, None),
    "mtp1": ([*_MTP, "--spec-draft-n-max", "1"], 1, None),
    "mtp2": ([*_MTP, "--spec-draft-n-max", "2"], 2, None),
    "mtp3": ([*_MTP, "--spec-draft-n-max", "3"], 3, None),
    "mtp2_lookup": ([*_MTP_LOOKUP, "--spec-draft-n-max", "2"], 2, ["ngram-simple", 0]),
    "mtp3_lookup": ([*_MTP_LOOKUP, "--spec-draft-n-max", "3"], 3, ["ngram-simple", 0]),
    "ngram": (["--spec-type", "ngram-simple"], 0, ["ngram-simple", 0]),
}


class MlxLmPrompts:
    """An MLX folder on Python's mlx-lm, in this process (run this script with the venv's python from
    tools/mlx_bench/setup.sh): the model loaded once, outside every set's window; each prompt through the folder's
    chat template (thinking off), stream_generate greedy with end of sequence suppressed (as mlx_bench.py's runs),
    timed here from the first token to the last."""
    TIMED_BY = ("mlx-lm stream_generate, in process", "first token to last, timed in process")

    @staticmethod
    def arms(ctx):
        import mlx.core as mx
        import mlx_lm
        return [("mlx_lm", "mlx_lm", ctx["model"], None, 0, f"mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, "
                 f"stream_generate", None)]

    @staticmethod
    def check(model, a):
        if not (model and model.is_dir()):
            return "--backend mlx-lm: --model is an MLX folder"
        try:
            import mlx_lm  # noqa: F401
        except ImportError:
            return "--backend mlx-lm needs mlx-lm: run this with the venv's python from tools/mlx_bench/setup.sh"
        return None

    def __init__(self, arm, out):
        self.model = arm[2]

    def __enter__(self):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        self.mx = mx
        self.m, self.tok = load(str(self.model))
        self.sampler = make_sampler(0.0)
        eos = mx.array(sorted(set(getattr(self.tok, "eos_token_ids", None) or [self.tok.eos_token_id])))
        self.no_eos = lambda tokens, logits: logits.at[..., eos].add(-mx.inf)
        return self

    def __exit__(self, *_):
        self.m = None

    def ask(self, prompt, n):
        from mlx_lm import stream_generate

        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           enable_thinking=False)
        t0, p0 = time.time(), time.perf_counter()
        first = last = r = None
        for r in stream_generate(self.m, self.tok, ids, max_tokens=n, sampler=self.sampler,
                                 logits_processors=[self.no_eos]):
            last = time.perf_counter()
            first = first or last
        return {"prompt_n": r.prompt_tokens, "n": r.generation_tokens, "ms": (last - first) * 1e3, "drafts": 0,
                "accepted": 0, "prefill_s": first - p0, "t0": t0, "t1": time.time()}


BACKENDS = {"tg_server": TgServerPrompts, "mlx-swift": MlxSwiftPrompts, "llama-server": LlamaServerPrompts,
            "mlx-lm": MlxLmPrompts}
BACKEND = "tg_server"  # --backend


def mlx_swift_arms(ctx):
    """The MLX folder on MLX Swift, plain decoding (the arms' tuple, as served_arms())."""
    import mlx_bench

    return [("mlx_swift", "mlx_swift", ctx["model"], None, 0,
             f"MLX Swift ({mlx_bench.swift_versions()}), whittle-mlx-bench, prefill in {mlx_bench.SWIFT_PREFILL}-token "
             f"steps", None)]


def workloads(arms, out, power, budget):
    """Each arm on every prompt of each set, through the --backend: chat template, thinking off, greedy,
    WORKLOAD_TOKENS with end of sequence ignored. A set's rate is its pooled tokens over its pooled decode seconds
    (the backend's timings). A set's energy is macmon's CPU + GPU power (and with DRAM) over the whole set, from
    its first prompt's start to its last reply's end, prompts' prefill included, divided by the tokens generated:
    J per generated token on real prompts, each total and net of the idle draw measured before the arm."""
    res = {}
    backend = BACKENDS[BACKEND]
    for arm in arms:
        name, fam, path, cmd, k, engine, look = arm
        skip, base, busy = ready("workloads", name, path, power, budget)
        if skip:
            res[name] = {"family": fam, "skipped": skip}
            continue
        t_idle = time.time()
        time.sleep(bs.IDLE_S)
        idle_cg, idle_all = window_w(power, t_idle, time.time()) if power else (None, None)
        idle_x = idle_extra(power, t_idle, time.time(), idle_all)
        with backend(arm, out) as s:
            s.ask(WORKLOADS["everyday"][0], 16)  # warm-up
            sets = {}
            for wname, prompts in WORKLOADS.items():
                per = [{"prompt": i, **s.ask(prompt, WORKLOAD_TOKENS)} for i, prompt in enumerate(prompts)]
                n, ms = sum(p["n"] for p in per), sum(p["ms"] for p in per)
                timed = n - sum(1 for p in per if p["n"] > 0)
                d, acc = sum(p["drafts"] for p in per), sum(p["accepted"] for p in per)
                t0, t1 = per[0]["t0"], per[-1]["t1"]
                sets[wname] = {"prompts": len(per), "tokens": n, "decode_s": ms / 1e3, "tps": timed / (ms / 1e3),
                               "drafts": d, "accepted": acc, "per_prompt": per, "wall_s": t1 - t0}
                cg, al = window_w(power, t0, t1) if power else (None, None)
                if cg is not None and n:
                    e = sets[wname]
                    e.update(cpu_gpu_w=cg, dram_w=al, j_cpu_gpu=cg * (t1 - t0) / n, j_dram=al * (t1 - t0) / n)
                    if idle_cg is not None:
                        e.update(j_cpu_gpu_net=(cg - idle_cg) * (t1 - t0) / n, j_dram_net=(al - idle_all) * (t1 - t0) / n)
                    e.update(wider_j(power, t0, t1, n, idle_x))
                short = [p["prompt"] for p in per if p["n"] != WORKLOAD_TOKENS]
                if short:
                    sets[wname]["short"] = short
                log(f"workloads {name} {wname}: {timed / (ms / 1e3):.1f} tok/s over {len(per)} prompts"
                    + (f", {acc} of {d} drafts accepted" if d else "")
                    + (f", CPU+GPU {sets[wname]['j_cpu_gpu']:.3f} J/token" if "j_cpu_gpu" in sets[wname] else "")
                    + (f"; {len(short)} replies under {WORKLOAD_TOKENS} tokens" if short else ""))
        res[name] = {"family": fam, "mtp": k, "lookup": list(look) if look else None, "engine": engine,
                     "idle": base, "busy": busy, "sets": sets, "idle_cpu_gpu_w": idle_cg, "idle_with_dram_w": idle_all,
                     "set_sizes": {k2: len(v) for k2, v in WORKLOADS.items()}, "timed_by": list(backend.TIMED_BY)}
    return res


# ------------------------------------------------------------------ request energy

REQUEST_PROMPT_TOKENS = 64
REQUEST_TOKENS = 512
REQUEST_REPS = 5
REQUEST_TEXT = ("The lighthouse stood at the end of a long stone pier, and every evening the keeper climbed its "
                "spiral stairs to light the lamp. Ships far out at sea watched for its beam, which swept across "
                "the dark water in a slow and steady circle. On stormy nights the waves broke over the pier and "
                "the keeper stayed awake until dawn, listening to the wind and writing in his logbook.")


def request_prompt(url):
    """A raw-text prompt of exactly REQUEST_PROMPT_TOKENS tokens: the longest prefix of REQUEST_TEXT, by words,
    that the server reads as that many (its timings' prompt_n)."""
    words = REQUEST_TEXT.split()

    def count(m):
        t = post(url, "/v1/completions", dict(model="m", prompt=" ".join(words[:m]), max_tokens=1, temperature=0.0,
                                              stream=False, **PLAIN))["timings"]
        return t["prompt_n"]

    lo, hi = 1, len(words)
    while lo < hi:  # the largest m with count(m) <= target
        mid = (lo + hi + 1) // 2
        if count(mid) <= REQUEST_PROMPT_TOKENS:
            lo = mid
        else:
            hi = mid - 1
    text = " ".join(words[:lo])
    return text, count(lo)


def window_w(power, t0, t1):
    """Mean CPU + GPU, and CPU + GPU + ANE + DRAM, in W over [t0, t1]: each sample weighted by the part of the
    window it covers (bs.Power.span), so W x (t1 - t0) is the window's energy."""
    s, sec = power.span(t0, t1)
    if not s:
        return None, None
    w = bs.basis_w(s, weights=sec)
    return w["cpu_gpu"], w["with_dram"]


def wider_j(power, t0, t1, n, idle):
    """J per token on the wider bases over [t0, t1] (bs.wider_bases), each total and net of the idle window's:
    with DRAM and DCS (the memory controller and fabric; macmon 0.12), the Mac's system power (sys_power) and
    the adapter's DC input (dc_in_power; 0.12). The last two only with the battery not charging for the whole
    window, else "<basis>_not_valid" says why. Each sample weighs the part of the window it covers."""
    s, sec = power.span(t0, t1) if power else ([], [])
    if not s or not n:
        return {}
    return {k.replace("j_with_dram_dcs", "j_dram_dcs"): v
            for k, v in bs.wider_bases(s, n / (t1 - t0), idle, sec).items()}


def idle_extra(power, t0, t1, with_dram):
    """The idle window's wider-basis watts (see wider_j)."""
    ex = bs.extra_w(power.window(t0, t1)) if power else {}
    return {"with_dram_w": with_dram, **ex}


def request_energy(arms, out, power, budget):
    """Joules per generated token of one request (REQUEST_PROMPT_TOKENS in, REQUEST_TOKENS out, warm), over the
    whole request, REQUEST_REPS times; CPU + GPU, and with DRAM, each total and net of the arm's idle draw."""
    res = {}
    for name, fam, path, cmd, k, engine, look in arms:
        skip, base, busy = ready("request", name, path, power, budget)
        if skip:
            res[name] = {"family": fam, "skipped": skip}
            continue
        t_idle = time.time()
        time.sleep(bs.IDLE_S)
        idle_cg, idle_all = window_w(power, t_idle, time.time())
        idle_x = idle_extra(power, t_idle, time.time(), idle_all)
        with Server(cmd, out, name) as s:
            text, n_prompt = request_prompt(s.url)
            body = dict(model="m", prompt=text, max_tokens=REQUEST_TOKENS, ignore_eos=True, temperature=0.0, top_k=1,
                        seed=0, stream=False, **PLAIN)
            post(s.url, "/v1/completions", body)  # warm
            reps = []
            for _ in range(REQUEST_REPS):
                time.sleep(1)
                t0 = time.time()
                t = post(s.url, "/v1/completions", body)["timings"]
                t1 = time.time()
                cg, al = window_w(power, t0, t1)
                n = t["predicted_n"]
                r = {"s": t1 - t0, "n": n, "prompt_n": t.get("prompt_n"), "tps": (n - 1) / (t["predicted_ms"] / 1e3),
                     "drafts": t.get("draft_n") or 0, "accepted": t.get("draft_n_accepted") or 0}
                if cg is not None:
                    r.update(cpu_gpu_w=cg, dram_w=al, j_cpu_gpu=cg * (t1 - t0) / n, j_dram=al * (t1 - t0) / n)
                    if idle_cg is not None:
                        r.update(j_cpu_gpu_net=(cg - idle_cg) * (t1 - t0) / n, j_dram_net=(al - idle_all) * (t1 - t0) / n)
                    r.update(wider_j(power, t0, t1, n, idle_x))
                reps.append(r)
                log(f"request {name}: {r['s']:.2f} s, {r['tps']:.1f} tok/s"
                    + (f", CPU+GPU {cg:.2f} W, {r['j_cpu_gpu']:.3f} J/token" if cg is not None else ""))
        a = res[name] = {"family": fam, "mtp": k, "engine": engine, "idle": base, "busy": busy, "prompt": text,
                         "prompt_tokens": n_prompt, "tokens": REQUEST_TOKENS, "reps": reps,
                         "idle_cpu_gpu_w": idle_cg, "idle_with_dram_w": idle_all}
        for key in ("tps", "j_cpu_gpu", "j_dram", "j_cpu_gpu_net", "j_dram_net", "cpu_gpu_w", "dram_w",
                    "j_dram_dcs", "j_dram_dcs_net", "j_system", "j_system_net", "j_dc_in", "j_dc_in_net"):
            v = [r[key] for r in reps if key in r]
            if v and len(v) == len(reps):  # a basis invalid in any rep (the battery charging) is left out
                a[key] = statistics.median(v)
        if k:
            a["accepted"] = f"{sum(r['accepted'] for r in reps)} of {sum(r['drafts'] for r in reps)}"
    return res


# ------------------------------------------------------------------ main


def latest_out(device, smoke=False):
    """The newest results/device_bench_<device>_* directory here, for the optional scripts to add to. Smoke runs
    have their own (..._smoke)."""
    c = sorted((d for d in Path("results").glob(f"device_bench_{device.replace(' ', '_')}_*")
                if d.name.endswith("_smoke") == smoke), key=lambda d: d.stat().st_mtime)
    return c[-1] if c else None


def main(families=("whittle",), prog=None):
    families = set(families)
    ap = argparse.ArgumentParser(prog=prog, description=__doc__.split("\n\n")[0])
    if "whittle" in families:
        ap.add_argument("--model", required=True, help="the .whittlebin (with --backend mlx-swift, an MLX folder)")
        ap.add_argument("--make-ref", action="store_true", help="write this Mac's parity as the reference")
    ap.add_argument("--bin-dir", default=str(REPO), help="where tg_cli and tg_server are (default: repo root)")
    ap.add_argument("--out", help="result directory (default: results/device_bench_<Mac>_<date>, with --smoke ..._smoke; an existing one is added to)")
    steps = "parity,served,workloads,request,bench" if "whittle" in families else "served,bench"
    ap.add_argument("--only", default=steps, help=f"comma list of {steps}")
    ap.add_argument("--full", action="store_true", help="bench with the MLPerf pairs, 64k depth, 16k/32k TTFT "
                                                        "(and Whittle with an 8-bit KV cache); several hours")
    ap.add_argument("--by", help="who ran it, for the CSVs' by column (default: git config user.name)")
    ap.add_argument("--allow-battery", action="store_true", help="run on battery (numbers flagged)")
    ap.add_argument("--allow-low-power", action="store_true", help="run in Low Power Mode (no CSV rows)")
    ap.add_argument("--lookup", type=int, default=0, metavar="M",
                    help="also serve each MTP setting with prompt lookup on (tg_server --lookup M; 8 is the engine's "
                         "recommended match), and check in parity that it keeps MTP off's tokens")
    ap.add_argument("--lookup-draft", type=int, default=0, metavar="K",
                    help="with --lookup: drafts a lookup step at most (tg_server --lookup-draft; default the engine's 6)")
    if "whittle" in families:
        ap.add_argument("--dense", help="the WTG1_0 file, dense (default: whittle-9b-WTG1_0.whittlebin, or "
                                         "whittle-9b-dense.whittlebin, beside --model, if there)")
        ap.add_argument("--no-dense", action="store_true", help="skip the WTG1_0 file (dense) even if it is there")
    ap.add_argument("--everyday-per-category", type=int, default=0, metavar="K",
                    help="workloads: the first K everyday prompts of each of its 8 categories (default 1: 8 prompts, "
                         "the energy protocol's; with --full-sets all 8: 64)")
    ap.add_argument("--set-prompts", type=int, default=0, metavar="N",
                    help="workloads: the first N copy-heavy and coding-agent prompts (default 4, the energy protocol's; "
                         "with --full-sets all: 12 and 22)")
    ap.add_argument("--full-sets", action="store_true",
                    help="workloads: every prompt of the three sets (12 copy-heavy, 64 everyday, 22 coding-agent) instead "
                         "of the default subset (4, 8 and 4)")
    ap.add_argument("--energy-sets", action="store_true",
                    help="workloads: the energy subset, 8 coding prompts (4 copy-heavy, 4 coding-agent) and 8 everyday "
                         "ones (one per category), now the default (kept for older commands): drafting's gains differ by "
                         "kind of text, so coding and everyday are balanced and reported apart; quote everyday chat first")
    ap.add_argument("--arms", help=f"workloads, tg_server: comma list of plain, mtpK, plain_lookupM, mtpK_lookupM "
                                   f"(default {TG_ARMS}, the energy protocol's; --lookup-draft applies to the lookup arms)")
    ap.add_argument("--all-drafting", action="store_true",
                    help="workloads: every drafting arm, not the protocol's. tg_server: plain, MTP 1 and 2, each with "
                         "prompt lookup (--lookup M, default 8) too; llama-server: every --server-arms arm")
    ap.add_argument("--no-drafting", action="store_true", help="workloads: the plain arm only (both servers)")
    ap.add_argument("--backend", choices=tuple(BACKENDS), default="tg_server",
                    help="workloads: what runs the prompt sets. tg_server (default) serves --model; mlx-swift runs an MLX "
                         "folder (--model) on MLX Swift, plain decoding: mlx_swift/'s whittle-mlx-bench, built by "
                         "tools/mlx_bench/setup.sh --swift, and this script run with that venv's python (the folder's "
                         "tokenizer applies its chat template); llama-server runs a GGUF (--model) on a llama.cpp "
                         "llama-server (--server, --server-arms); mlx-lm runs an MLX folder on mlx-lm in process (the "
                         "venv's python); workloads only")
    ap.add_argument("--server", help="--backend llama-server: the llama-server binary (PrismML's llama.cpp for PQ2_0)")
    ap.add_argument("--server-arms", help=f"--backend llama-server: comma list of {','.join(LLAMA_ARMS)} (default "
                                          f"{LLAMA_DEFAULT_ARMS}, the energy protocol's, which needs a GGUF with an MTP "
                                          f"head; --no-drafting for plain alone)")
    ap.add_argument("--model-id", default=bench_csv.MODEL_ID,
                    help=f"the CSVs' model column (default {bench_csv.MODEL_ID}; bonsai2-ternary-9b for Ternary Bonsai 2)")
    ap.add_argument("--smoke", action="store_true", help="plumbing check: one short request per arm, tg128/pp512 "
                                                         "only, no cool-down waits (minutes)")
    a = ap.parse_args()
    if a.all_drafting and a.no_drafting:
        ap.error("--all-drafting or --no-drafting, not both")
    if not a.server_arms:
        a.server_arms = "plain" if a.no_drafting else ",".join(LLAMA_ARMS) if a.all_drafting else LLAMA_DEFAULT_ARMS
    try:
        tg_arms = parse_tg_arms(tg_arms_spec(a), a.lookup_draft)
    except ValueError as e:
        ap.error(str(e))
    if not a.full_sets:  # the energy protocol's subset (--energy-sets, the default since 30 Nov 2026)
        a.everyday_per_category, a.set_prompts = a.everyday_per_category or 1, a.set_prompts or 4
    if a.everyday_per_category or a.set_prompts:
        subset_workloads(a.everyday_per_category, a.set_prompts)
    if a.smoke:
        global PROMPTS, SAMPLERS, N_SERVED, WORKLOAD_TOKENS, REQUEST_TOKENS, REQUEST_REPS
        PROMPTS, SAMPLERS, N_SERVED = PROMPTS[:1], SAMPLERS[:1], 64
        WORKLOADS.update({k: v[:1] for k, v in WORKLOADS.items()})
        WORKLOAD_TOKENS, REQUEST_TOKENS, REQUEST_REPS = 32, 32, 1
        bs.COOL_MAX_S, bs.IDLE_S = 0, 2
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("needs an Apple-silicon Mac")
    only = set(filter(None, a.only.split(",")))
    bin_dir = Path(a.bin_dir).resolve()
    model = Path(a.model).resolve() if "whittle" in families else None
    global BACKEND
    BACKEND = a.backend
    if BACKEND != "tg_server":  # another runtime: the prompt sets only (parity, served, request and bench are tg_server's)
        if a.only == steps:
            only = {"workloads"}
        if only != {"workloads"}:
            sys.exit(f"--backend {BACKEND} runs the workloads step only (--only workloads)")
        why = BACKENDS[BACKEND].check(model, a)
        if why:
            sys.exit(why)
    elif model:
        for b in ("tg_cli", "tg_server"):
            if not (bin_dir / b).exists():
                sys.exit(f"{bin_dir / b} not found: run make tg in {REPO}")
    if only & {"bench", "served", "workloads", "request"}:
        if not bs.have_macmon():
            sys.exit("macmon not found: brew install macmon, or MACMON=<path to macmon>")
        if not on_mains() and not a.allow_battery:
            sys.exit(f"on battery ({bs.power_source()}): plug in (or --allow-battery)")
        if low_power() is True and not a.allow_low_power:
            sys.exit("Low Power Mode is on (pmset -g: lowpowermode 1), which caps the GPU's clock: turn it off in "
                     "System Settings > Battery > Low Power Mode (Never), or sudo pmset -a lowpowermode 0, "
                     "then run this again (or --allow-low-power)")
    files = {}
    m = machine()
    budget = gpu_budget()
    m["gpu_budget_gb"] = budget / 2**30
    if a.out:
        out = Path(a.out)
    elif "whittle" not in families and latest_out(m["device"], a.smoke):
        out = latest_out(m["device"], a.smoke)
    else:
        out = Path("results", f"device_bench_{m['device'].replace(' ', '_')}_{datetime.date.today()}{mode_slug()}"
                   + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "device_bench.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    if res and res.get("machine", {}).get("device") != m["device"]:
        sys.exit(f"{path} is from a {res['machine']['device']}, this is a {m['device']}: pass a new --out")
    # the folder's energy mode: recorded since the guard, else read from its power line; a folder from before
    # either says none, and is added to
    old = res.get("machine", {})
    was = old.get("energy_mode") or next((x for x in ("High Power Mode", "Low Power Mode", "Automatic")
                                          if x in (old.get("power") or "")), "")
    if res and was and bs.energy_mode() and bs.energy_mode() != was:
        sys.exit(f"{path} was measured in {was}; this run is in {bs.energy_mode()}: pass a new --out, so the "
                 f"two modes' numbers stay apart")
    log(f"{m['device']}: {m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB (GPU may use "
        f"{m['gpu_budget_gb']:.1f}), macOS {m['os']}; {m['power']}" + (f"; adding to {out}" if res else ""))
    res["machine"] = m  # this run's power state, OS and battery: the header shows the latest run (each run's own is in runs)
    res.setdefault("date", str(datetime.date.today()))
    res.setdefault("engine", engine_rev(bin_dir))
    res.setdefault("files", {})
    res["files"].update({k: {"file": v.name, "gb": v.stat().st_size / 1e9} for k, v in files.items()})
    run = {"script": prog or "tg_device_bench.py", "when": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
           "power": m["power"], "smoke": a.smoke, "low_power": m["low_power"] is True}
    res.setdefault("runs", []).append(run)
    dense = None
    if model and not a.no_dense and BACKEND == "tg_server":
        if a.dense:
            dense = Path(a.dense).expanduser().resolve()
            if not dense.exists():
                sys.exit(f"{dense} not found")
        else:  # beside the model: by its format's name, else by its name before the formats were named (the same file)
            dense = next((p for p in (model.parent / n for n in ("whittle-9b-WTG1_0.whittlebin", "whittle-9b-dense.whittlebin"))
                          if p.exists() and p.resolve() != model.resolve()), None)
    if dense:
        log(f"WTG1_0 file (dense): {dense.name} (parity against the model, and its own bench arm)")
        res["files"]["whittle_dense"] = {"file": dense.name, "gb": dense.stat().st_size / 1e9, "sha256": sha256(dense)}
    res["model_id"] = a.model_id
    if model:
        log("hashing the model ...")
        res["engine"] = engine_rev(bin_dir)
        size = sum(f.stat().st_size for f in model_parts(model))
        res["model"] = {"file": model.name, "sha256": sha256(model), "bytes": size}
        res["files"]["whittle"] = {"file": model.name, "gb": size / 1e9}
    ctx = {"engine": res["engine"], "model": model, "bin_dir": bin_dir, "full": a.full, "families": families,
           "lookup": (a.lookup, a.lookup_draft), "dense": dense,
           "server": a.server, "server_arms": a.server_arms.split(","), "tg_arms": tg_arms}

    def save():
        path.write_text(json.dumps(res, indent=1, default=str))

    save()
    if model and "parity" in only:
        ref_path = HERE / "refs" / f"{res['model']['sha256'][:12]}.json"
        res["parity"] = parity(bin_dir, model, out, lookup=ctx["lookup"], kv=PARITY_KV[0])
        res["parity_f16"] = parity(bin_dir, model, out, kv="f16")
        if a.make_ref:
            log("the reference's fallback path (WHITTLE_TG_MM=0, as on an M1-M4), with each cache ...")
            res["parity_fallback"] = parity(bin_dir, model, out, env={"WHITTLE_TG_MM": "0"}, kv=PARITY_KV[0])
            res["parity_f16_fallback"] = parity(bin_dir, model, out, env={"WHITTLE_TG_MM": "0"}, kv="f16")
            keep = ("machine", "engine", "model", "date", *(key for key, _ in REF_RUNS))
            ref_path.write_text(json.dumps({k: res[k] for k in keep}, indent=1))
            log(f"wrote the reference {ref_path}")
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
        if not ref:
            log(f"no reference for this model ({ref_path.name}): parity within this Mac only")
        res["parity_verdict"] = compare(res["parity"], ref, res["parity_f16"])
        res["parity_verdict"]["result"] = verdict(res["parity_verdict"])
        log(f"parity details: {json.dumps(res['parity_verdict'], indent=1)}")
        log(f"parity: {res['parity_verdict']['result']}")
        if dense:  # the dense file decodes the same weights: every greedy generation must match the model's,
            # with the f16 KV cache its bench arm runs
            dp = parity(bin_dir, dense, out, kv="f16")
            mp = res["parity_f16"]
            same = {k: ("identical" if g["tokens"] == mp["generations"][k]["tokens"] else
                        f"differs at token {first_diff(g['tokens'], mp['generations'][k]['tokens'])}")
                    for k, g in dp["generations"].items()}
            res["dense_parity"] = {"kv": "f16", "generations": same,
                                   "result": "PASS" if all(v == "identical" for v in same.values()) else "FAIL",
                                   "logits": "bit-identical" if dp["dump"]["sha256"] == mp["dump"]["sha256"] else "differ"}
            log(f"WTG1_0 file (dense) against the model: {res['dense_parity']['result']} ({json.dumps(same)}; logits "
                f"{res['dense_parity']['logits']})")
        save()
    if model and BACKEND == "tg_server":
        res["mtp_default"] = mtp_default(bin_dir, model)
    if "served" in only:
        power = bs.POWER = bs.Power()
        try:
            arms = served(served_arms(ctx), out, power, budget)
            for x in arms.values():
                x["when"] = run["when"]  # which run made it: bench_csv keeps it only if that run was on mains
            res.setdefault("served", {}).update(arms)
        finally:
            save()
            bs.close_power(power)
    for step, fn, source, pick in (("workloads", workloads, BACKENDS[BACKEND].arms, lambda x: True),
                                   ("request", request_energy, served_arms, lambda x: x[4] in (0, 2) and not x[6])):
        if step not in only:
            continue
        power = bs.POWER = bs.Power()
        try:
            arms = fn([x for x in source(ctx) if pick(x)], out, power, budget)
            for x in arms.values():
                x["when"] = run["when"]
            res.setdefault(step, {}).update(arms)
        finally:
            save()
            bs.close_power(power)
    if "bench" in only:
        b = res.setdefault("bench", {})
        for k in ("arms", "meta", "skipped", "when"):
            b.setdefault(k, {})
        arms = []
        for arm in bench_arms(ctx):
            name, fam, p, kind, *_ = arm
            ok, need = fits(p, budget)
            if not ok:
                b["skipped"][name] = f"doesn't fit: needs {need / 2**30:.1f} GB, the GPU may use {budget / 2**30:.1f} GB"
                log(f"bench {name}: {b['skipped'][name]}")
                continue
            arms.append(arm)
        if arms:
            skip = "idle,mlperf,qcom,depth,energy" if a.smoke else "mlperf" if not a.full else ""
            # without --full the 8-bit arm measures only what the cache changes: decode at depth (and tg128, pp512)
            groups = ([arms] if a.full or a.smoke else
                      [[x for x in arms if x[0] != "whittle_q8"], [x for x in arms if x[0] == "whittle_q8"]])
            raw = {}
            for i, group in enumerate(g for g in groups if g):
                extra_skip = ",qcom,energy" if group[0][0] == "whittle_q8" and not (a.full or a.smoke) else ""
                bdir = out / f"bench_std_{'_'.join(sorted(families))}" / f"part{i}"
                cmd = [sys.executable, str(TOOLS / "tg_bench_std.py"), "--rounds", "1", "--out", str(bdir)]
                for name, fam, p, kind, *_ in group:
                    kv = "q8" if name == "whittle_q8" else "f16"  # each arm names its cache: the default is 8-bit
                    cmd += ["--arm", f"{name}={kind}:{bin_dir / 'tg_cli'}:{p}:WHITTLE_KV={kv}"]
                if a.smoke or not a.full:
                    cmd += ["--quick"]
                if skip or extra_skip:
                    cmd += ["--skip", (skip + extra_skip).strip(",")]
                subprocess.run(cmd, check=True)
                raw.update(json.loads((bdir / "bench_std.json").read_text())["rounds"][0])
            for name, fam, p, kind, suf, engine, ttft_set in arms:
                b["arms"][name] = raw[name]
                b["meta"][name] = [fam, str(p), kind, suf, engine, ttft_set]
                b["when"][name] = run["when"]
                b["skipped"].pop(name, None)
            if model and not a.smoke:  # the ceiling decode is held against, and the weights a token reads
                b["read_gbps"] = read_bandwidth(bin_dir, model)
                b["decode_gb"] = decode_bytes(model) / 1e9
                log(f"read bandwidth {b['read_gbps']} GB/s; decode reads {b['decode_gb']:.3f} GB of weights a token")
        save()
    run["power_after"] = bs.power_source()
    save()
    clean = all(r["power"].startswith("AC Power") and r.get("power_after", "AC Power").startswith("AC Power")
                and not r.get("smoke") and not r.get("low_power") for r in res["runs"])
    if only & {"bench", "served", "workloads", "request"} and not clean:
        log("a run was on battery, in Low Power Mode or a smoke run: treat these numbers as a check only")
    text = summary(res)
    if not res.get("bench", {}).get("arms") and not res.get("served") and not res.get("workloads"):
        text += ("\n**No measurements yet: this was the parity check only.** For the speed, memory and energy "
                 "numbers, plug the Mac in and run the same command without `--only` (25-35 min on an M5 with a "
                 "fan; about 3 hours on a MacBook Air, which cools slowly before each measurement).\n")
    (out / "summary.md").write_text(text)
    print(text)
    bench_csv.write(out, a.by, model_id=a.model_id)
    log(f"wrote {path}, {out / 'summary.md'} and {out / 'csv'} (every number as a CSV row, the Mac's spec in "
        f"device.csv); everything is in {out}")


def mtp_default(bin_dir, model):
    """The draft count the engine picks on this GPU: tg_server's start-up line with no MTP flags."""
    srv = subprocess.Popen([str(bin_dir / "tg_server"), str(model), "--port", str(free_port()), "--ctx", "512"],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in srv.stdout:
            mm = re.search(r"MTP greedy (\d+) / sampled (\d+)", line)
            if mm:
                return int(mm.group(1))
    finally:
        srv.terminate()
        srv.wait()
    return None


def summary(res):
    """The launch comparison as markdown: served short requests (the headline), then the bench."""
    m = res["machine"]
    title = ("Whittle ternary 9B" if res.get("model_id", bench_csv.MODEL_ID) == bench_csv.MODEL_ID
             else f"{res['model_id']} ({res['model']['file']})")
    L = [f"# {title} on the {m['device']}", "",
         f"{m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB (GPU may use {m['gpu_budget_gb']:.1f} GB), "
         f"macOS {m['os']}; {m['power']}. Engine {res['engine']}, "
         f"{res['date']}." + (f" Whittle's MTP default on this GPU: {res['mtp_default']} draft(s)."
                              if res.get("mtp_default") is not None else ""), ""]
    if res.get("runs"):
        L += ["Runs: " + "; ".join(f"{r['script']} {r['when']} ({r['power']})" for r in res["runs"]) + ".", ""]
    v = res.get("parity_verdict")
    if v:
        L.append(f"**Parity: {v.get('result') or verdict(v)}.**")
        for vv in [v] + ([v["f16"]] if v.get("f16") else []):
            kv = KV_NAME.get(vv.get("kv", "f16"), vv.get("kv"))
            L.append(f"With the {kv}: MTP 2 lossless: " + ", ".join(f"{k} {s}" for k, s in vv["mtp_lossless"].items()) + "."
                     + (" MTP 2 + prompt lookup lossless: " + ", ".join(f"{k} {s}" for k, s in vv["lookup_lossless"].items())
                        + "." if vv.get("lookup_lossless") else ""))
            r = vv["vs_ref"]
            paths = [p for p in ("default_path", "fallback_path") if r and r.get(p)]
            match = [p for p in paths if r[p]["logits"] == "bit-identical"
                     and all(g == "identical" for g in r[p]["generations"].values())]
            for p in paths:
                x = r[p]
                same = sum(s == "identical" for s in x["generations"].values())
                note = ""
                if match and p not in match:
                    # see compare(): the two prefill paths' attention kernels add in different orders
                    note = (" Expected: this Mac takes the other path, whose prefill attention adds in a different "
                            "order. A long greedy reply can reach a token whose top two logits are tied on one path "
                            "(logits are bf16) and one bf16 step apart on the other; from there the paths pick different "
                            "tokens.")
                L.append(f"With the {kv}, this Mac's own path against the {r['ref_device']}'s {p.replace('_', ' ')} "
                         f"({r['ref_engine']}): decode logits {x['logits']}, argmax {x['argmax_agreement']} (one token "
                         f"at a time: the decode kernels, the same on both of the reference's paths), generations "
                         f"identical {same}/{len(x['generations'])} (their prompts take the reference path's "
                         f"prefill).{note}")
        L.append("")
    dpv = res.get("dense_parity")
    if dpv:
        f = (res.get("files") or {}).get("whittle_dense") or {}
        L += [f"**Dense-trit file ({f.get('file')}, {f.get('gb', 0):.2f} GB) against the model: {dpv['result']}** "
              f"(greedy generations: " + ", ".join(f"{k} {v}" for k, v in dpv["generations"].items())
              + f"; logits {dpv['logits']}).", ""]
    s = res.get("served") or {}
    if s:
        n = max((len(a.get("runs") or []) for a in s.values()), default=0)
        L += [f"## Served, short requests ({len(PROMPTS)} prompts x {len(SAMPLERS)} samplers, {N_SERVED} tokens; "
              f"mean of {n})", "",
              "| Arm | Decode tok/s | TTFT (median) | Chip W | Tokens per joule | Drafts accepted |", "|---|---|---|---|---|---|"]
        for name, a in s.items():
            if a.get("skipped"):
                L.append(f"| {name} | {a['skipped']} | | | | |")
                continue
            tpj = f"{1 / (a['mwh_per_tok'] * 3.6):.2f}" if "mwh_per_tok" in a else "-"
            busy = " (BUSY: re-run)" if a.get("busy") else ""
            acc = a.get("accepted", "") + (f" (lookup {a['lookup_accepted']})" if a.get("lookup_accepted") else "")
            L.append(f"| {name}{busy} | {a['tps']:.1f} | {a['ttft_s']:.2f} s | {a.get('all_w', float('nan')):.1f} | "
                     f"{tpj} | {acc} |")
        L.append("")
        look = [n for n, a in s.items() if a.get("lookup") and not a.get("skipped")]
        if look:  # lookup pays on output that copies its input: each prompt's rate, without and with it
            pnames = [p for p, *_ in PROMPTS]
            L += ["Decode tok/s by prompt (mean over the samplers): prompt lookup drafts from the context, so it "
                  "pays on the copy prompt and should cost the others nothing.", "",
                  "| Arm | " + " | ".join(pnames) + " |", "|---|" + "---|" * len(pnames)]
            for name, a in s.items():
                if a.get("skipped") or not a.get("runs"):
                    continue
                bp = a.get("by_prompt") or {p: statistics.mean(r["tps"] for r in a["runs"] if r["prompt"] == p)
                                            for p in pnames if any(r["prompt"] == p for r in a["runs"])}
                L.append(f"| {name} | " + " | ".join(f"{bp[p]:.1f}" if p in bp else "-" for p in pnames) + " |")
            L.append("")
        L.append("")
    w = res.get("workloads") or {}
    if w:
        names = [n for n in WORKLOAD_NAME if n in WORKLOADS]
        L += [f"## Prompt sets (thinking off, greedy, {WORKLOAD_TOKENS} tokens; pooled decode tok/s, drafts accepted)", "",
              "| Arm | " + " | ".join(f"{WORKLOAD_NAME[n]} ({len(WORKLOADS[n])})" for n in names) + " |",
              "|---|" + "---|" * len(names)]
        for name, a in w.items():
            if a.get("skipped"):
                L.append(f"| {name} | {a['skipped']} |" + " |" * (len(names) - 1))
                continue
            cells = []
            for n in names:
                x = (a.get("sets") or {}).get(n)
                cells.append(f"{x['tps']:.1f}" + (f" ({x['accepted'] / x['drafts']:.0%})" if x and x["drafts"] else "")
                             if x else "-")
            L.append(f"| {name}{' (BUSY: re-run)' if a.get('busy') else ''} | " + " | ".join(cells) + " |")
        L.append("")
        if any("j_cpu_gpu" in x for a in w.values() for x in (a.get("sets") or {}).values()):
            L += ["Energy on the prompt sets: CPU + GPU J per generated token over each whole set, prompts included "
                  "(net of idle in brackets); with DRAM after the slash.", "",
                  "| Arm | " + " | ".join(WORKLOAD_NAME[n] for n in names) + " |", "|---|" + "---|" * len(names)]
            pool = all(n in names for n in ("copy_heavy", "agentic"))
            if pool:
                L[-2] = L[-2] + " coding, pooled |"
                L[-1] = L[-1] + "---|"
            for name, a in w.items():
                if a.get("skipped"):
                    continue
                cells = []
                for n in names:
                    x = (a.get("sets") or {}).get(n) or {}
                    cells.append(f"{x['j_cpu_gpu']:.3f} ({x.get('j_cpu_gpu_net', float('nan')):.3f}) / {x['j_dram']:.3f}"
                                 if "j_cpu_gpu" in x else "-")
                if pool:  # copy-heavy and coding-agent together: energy over tokens
                    xs = [(a.get("sets") or {}).get(n) or {} for n in ("copy_heavy", "agentic")]
                    cells.append(f"{sum(x['j_cpu_gpu'] * x['tokens'] for x in xs) / sum(x['tokens'] for x in xs):.3f}"
                                 if all("j_cpu_gpu" in x for x in xs) else "-")
                L.append(f"| {name} | " + " | ".join(cells) + " |")
            L.append("")
    q = res.get("request") or {}
    if q:
        L += [f"## One request's energy ({REQUEST_PROMPT_TOKENS}-token prompt, {REQUEST_TOKENS} generated, warm; "
              f"median of {REQUEST_REPS})", "",
              "CPU + GPU is what powermetrics-based figures measure; with DRAM adds macmon's ram_power (and the ANE, "
              "idle here). Net subtracts the idle draw measured before the arm.", "",
              "| Arm | Prompt tokens | Decode tok/s | CPU + GPU W | J/token, CPU + GPU (net) | J/token, with DRAM (net) |",
              "|---|---|---|---|---|---|"]
        for name, a in q.items():
            if a.get("skipped"):
                L.append(f"| {name} | {a['skipped']} | | | | |")
                continue
            f = lambda key: f"{a[key]:.3f}" if key in a else "-"  # noqa: E731
            L.append(f"| {name}{' (BUSY: re-run)' if a.get('busy') else ''} | {a['prompt_tokens']} | {a['tps']:.1f} | "
                     f"{a.get('cpu_gpu_w', float('nan')):.2f} | {f('j_cpu_gpu')} ({f('j_cpu_gpu_net')}) | "
                     f"{f('j_dram')} ({f('j_dram_net')}) |")
        L.append("")
    b = res.get("bench") or {}
    if b.get("arms") or b.get("skipped"):
        L += ["## Bench (tg_bench_std, one round, greedy, random-token prompts)", "",
              "| Arm | File | tg128 | pp512 | TTFT 4k prompt | Decode 4k / 16k / 32k | Energy, 1,024-token decode |",
              "|---|---|---|---|---|---|---|"]
        for name, (fam, p, *_) in b["meta"].items():
            x = b["arms"].get(name, {})
            dd = x.get("decode_at_depth") or {}
            depth = " / ".join(f"{dd[k]:.1f}" if k in dd else "-" for k in ("4096", "16384", "32768"))
            t4 = (x.get("ttft_s") or {}).get("4096")
            en = x.get("energy")
            busy = " (BUSY: re-run)" if x.get("busy") else ""
            L.append(f"| {name}{busy} | {Path(p).stat().st_size / 1e9:.2f} GB | {x.get('tg128', float('nan')):.1f} | "
                     f"{x.get('pp512', float('nan')):.0f} | {f'{t4:.2f} s' if t4 else '-'} | {depth} | "
                     + (f"{en['mwh_per_tok_total'] * 3.6:.3f} J/tok" + (" (busy)" if en['idle_w'] > IDLE_MAX_W else "") if en else "-") + " |")
        for name, why in (b.get("skipped") or {}).items():
            L.append(f"| {name} | {why} | | | | | |")
        L.append("")
        tg = (b["arms"].get("whittle") or {}).get("tg128")
        if b.get("read_gbps") and b.get("decode_gb") and tg:
            L += [bandwidth_line(b["read_gbps"], b["decode_gb"], tg), ""]
        for name, x in b["arms"].items():
            if x.get("failed"):
                L += [f"{name}: not measured: " + "; ".join(f"{k} ({v})" for k, v in x["failed"].items()) + ".", ""]
            if x.get("busy"):
                top = ", ".join((x.get("idle") or {}).get("top") or [])
                L += [f"{name}: the Mac drew {x['idle']['w']:.1f} W at idle (above {IDLE_MAX_W:.0f} W), so these numbers "
                      f"are kept out of the CSVs" + (f"; using the most CPU then: {top}" if top else "") + ".", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
