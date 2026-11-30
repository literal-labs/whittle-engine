#!/usr/bin/env python3
"""Whittle 9B on MLX, on any Apple-silicon Mac: a parity check against the Whittle engine, then the standard
numbers for the MLX pack twice, with Whittle's MLX kernels and with stock MLX operations only. On Python's mlx-lm
(the default) or, with --runtime swift, on MLX Swift (mlx-swift-lm, the folder's WhittleQwen35.swift as built in
mlx_swift/ by setup.sh --swift).

    tools/mlx_bench/setup.sh                                                   # once: a venv with mlx and mlx-lm
    ~/whittle-bench/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx --smoke
    ~/whittle-bench/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx
    tools/mlx_bench/setup.sh --swift                                           # once, for MLX Swift (needs Xcode)
    ~/whittle-bench/venv-mlx/bin/python tools/mlx_bench/mlx_bench.py --model ~/whittle-bench/models/whittle-9b-mlx --runtime swift

What it runs:

- parity: the argmax at every position of the Whittle engine's fixed text, and a greedy chat reply, against
  the engine's reference for the same model (tools/device_bench/refs/, found through refs/<model.safetensors
  sha256[:12]>.json). The argmax (one forward pass: the prefill kernels) passes within 2 positions, as MLX
  sums in its own order; the greedy reply (the decode kernels) must match the engine's for its first 16 tokens.
- bench (on mains), for each version: tg128 (a 128-token decode from a new chat), time to first token at 128,
  512, 1,024 and 4,096 prompt tokens (pp512 is the 512-token prompt's prefill rate), decode at depth 4k
  (--full, as tg_bench_std.py's: time to first token at 16k and 32k, decode at 16k, 32k and 64k), the
  process's peak memory, and with macmon (brew install macmon; required unless --no-energy) the chip's
  energy per token over a 1,024-token decode. Every measurement is a fresh process (mlx-lm's
  stream_generate, greedy, random-token prompts, end of sequence suppressed), after a warm-up, and starts
  with the GPU below 50 C when macmon is there.

MLX Swift runs the same jobs and prompts through the same loop as stream_generate (whittle-mlx-bench), except
that it prefills in mlx-swift-lm's 512-token steps, as a Swift app does (mlx-lm prefills in 2,048-token steps).

Results land in mlx_bench_<Mac>_<date>/ (..._swift/ for MLX Swift): mlx_bench.json, summary.md, and csv/
(tools/bench_csv.py's columns, so rows from the engine's, the port's and this bench append to one table; the
settings end in ", MLX" and ", MLX stock", or ", MLX Swift" and ", MLX Swift stock"). Send the whole folder back.
"""

import argparse
import datetime
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "device_bench"))
import bench_csv  # noqa: E402
import tg_bench_std as bs  # noqa: E402  (Power, idle, power_source)
import tg_device_bench as dbm  # noqa: E402  (machine, gpu_budget, sha256, the parity text and prompts)

SWIFT_DIR = REPO / "mlx_swift"
SWIFT_BIN = SWIFT_DIR / ".build" / "Build" / "Products" / "Release" / "whittle-mlx-bench"
SWIFT_PREFILL = 512  # mlx-swift-lm's prefill step
RUNTIME = "python"  # or "swift" (--runtime)

REFS = HERE / "refs"
ENGINE_REFS = TOOLS / "device_bench" / "refs"
TTFT_P, TTFT_FULL = (128, 512, 1024, 4096), (16384, 32768)
DEPTHS, DEPTHS_FULL = (4096,), (4096, 16384, 32768, 65536)
ARMS = {  # name: (environment, setting suffix, what it runs)
    "whittle": ({}, ", MLX", "with Whittle's MLX kernels (decode GEMV and activation coder)"),
    "stock": ({"WHITTLE_MLX_STOCK": "1"}, ", MLX stock", "on stock MLX operations only (WHITTLE_MLX_STOCK=1)"),
}
SHORT = dbm.PARITY[0]  # ("short", prompt, thinking, new tokens)
GREEDY_MIN_SAME = 16  # parity: the greedy reply must match the engine's for at least this many tokens


def log(m):
    print(m, file=sys.stderr, flush=True)


def swift_versions():
    """mlx-swift-lm's and mlx-swift's revisions, from mlx_swift/Package.resolved."""
    try:
        pins = {p["identity"]: p["state"] for p in json.loads((SWIFT_DIR / "Package.resolved").read_text())["pins"]}
    except (OSError, ValueError, KeyError):
        return "versions unknown"
    lm, sw = pins.get("mlx-swift-lm", {}), pins.get("mlx-swift", {})
    return (f"mlx-swift-lm {lm.get('version') or lm.get('revision', '?')[:12]}, "
            f"mlx-swift {sw.get('version') or sw.get('revision', '?')[:12]}")


# The tensors mlx-lm's loaders drop for a text model: a vision-language pack (Ternary Bonsai 2's MLX release, say)
# carries its vision tower in the same safetensors, which mlx-lm's sanitize() skips.
UNLOADED = ("vision_tower.", "model.visual.", "visual.")


def loaded_bytes(model):
    """Bytes of the tensors mlx-lm loads from the folder's safetensors: the file size less any vision tower it skips,
    so a process's peak "beyond the weights" is measured from what it holds, not from what the files hold."""
    n = 0
    for f in sorted(model.glob("*.safetensors")):
        with open(f, "rb") as fh:
            h = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        h.pop("__metadata__", None)
        n += sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in h.items() if not k.startswith(UNLOADED))
    return n


# ------------------------------------------------------------------ one measurement, in its own process


def child(job):
    import mlx.core as mx
    import numpy as np
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(job["model"], trust_remote_code=True)
    if job["kind"] == "parity":
        ids = tok.encode(dbm.DUMP_TEXT, add_special_tokens=False)
        argmax = mx.argmax(model(mx.array(ids)[None])[0], axis=-1).tolist()
        prompt = tok.apply_chat_template([{"role": "user", "content": SHORT[1]}], add_generation_prompt=True,
                                         enable_thinking=SHORT[2])
        out = [r.token for r in stream_generate(model, tok, prompt, max_tokens=SHORT[3], sampler=make_sampler(0.0))]
        return {"ids": ids, "argmax": argmax, "short": out}
    sampler = make_sampler(0.0)
    eos = mx.array(sorted(set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])))
    rng = np.random.default_rng(job["P"])

    def no_eos(tokens, logits):  # every run decodes exactly N tokens: one that stopped early would time less
        return logits.at[..., eos].add(-mx.inf)

    def run(P, N):
        prompt = rng.integers(1000, 100000, P).tolist()
        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        first, last = None, None
        for r in stream_generate(model, tok, prompt, max_tokens=N, sampler=sampler, logits_processors=[no_eos]):
            first = first or time.perf_counter() - t0
            last = r
        return {"ttft_s": first, "pp_tps": last.prompt_tps, "tg_tps": last.generation_tps, "tokens": last.generation_tokens,
                "t_end": time.time(), "mlx_peak_gb": last.peak_memory}

    run(64, 16)  # warm-up: the kernels' first compile
    return [run(job["P"], job["N"]) for _ in range(job["reps"])]


def swift_run(args, env, what):
    """whittle-mlx-bench under /usr/bin/time -l: (its JSON, stderr)."""
    p = subprocess.run(["/usr/bin/time", "-l", str(SWIFT_BIN), *map(str, args)], capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(f"{what} failed:\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1]), p.stderr


def swift_job(model, kind, P, N, reps, env, tmp):
    """The child's job on MLX Swift: the same prompts (the same generator, warm-up first), the same loop. The folder's
    real path: whittle-mlx-bench fails on a symlinked folder (keyNotFound language_model.lm_head.weight)."""
    import numpy as np

    model = os.path.realpath(model)

    if kind == "parity":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model))
        ids = tok.encode(dbm.DUMP_TEXT, add_special_tokens=False)
        (tmp / "ids.json").write_text(json.dumps(ids))
        am, _ = swift_run([model, "--argmax", tmp / "ids.json"], env, "parity argmax")
        text = tok.apply_chat_template([{"role": "user", "content": SHORT[1]}], add_generation_prompt=True,
                                       enable_thinking=SHORT[2], tokenize=False)
        prompt = tok.encode(text, add_special_tokens=False)
        (tmp / "short.json").write_text(json.dumps(prompt))
        g, err = swift_run([model, "--greedy", tmp / "short.json", SHORT[3]], env, "parity reply")
        return {"ids": ids, "argmax": am["argmax"], "short": g["tokens"]}, err
    rng = np.random.default_rng(P)
    prompts = [rng.integers(1000, 100000, 64).tolist()] + [rng.integers(1000, 100000, P).tolist() for _ in range(reps)]
    (tmp / "job.json").write_text(json.dumps({"N": N, "prompts": prompts, "prefill_step": SWIFT_PREFILL}))
    return swift_run([model, tmp / "job.json"], env, f"MLX Swift P={P} N={N}")


def measure(model, arm, kind, P=1, N=1, reps=1, power=None):
    """Run one job in a fresh process under /usr/bin/time -l; the GPU cooled first."""
    if power:
        bs.POWER = power
        bs.cool()
    env = {**os.environ, **ARMS[arm][0]}
    job = json.dumps({"model": str(model), "kind": kind, "P": P, "N": N, "reps": reps})
    t0 = time.time()
    if RUNTIME == "swift":
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            res, err = swift_job(model, kind, P, N, reps, env, Path(d))
        p = subprocess.CompletedProcess([], 0, "", err)
    else:
        p = subprocess.run(["/usr/bin/time", "-l", sys.executable, __file__, "--child", job], capture_output=True,
                           text=True, env=env)
    t1 = time.time()
    if p.returncode:
        raise RuntimeError(f"{arm} {kind} P={P} N={N} failed:\n{p.stderr[-3000:]}")
    if RUNTIME != "swift":
        res = json.loads(p.stdout.strip().splitlines()[-1])
    peak = next((int(line.split()[0]) for line in p.stderr.splitlines() if "peak memory footprint" in line), None)
    w = power.window(t0, t1) if power else []
    return {"runs": res, "peak_bytes": peak, "t0": t0, "t1": t1, "gpu_temp_max": bs.gpu_temp(w)}


def med(x, k):
    return statistics.median(r[k] for r in x["runs"])


def bench(model, arm, power, full, smoke, b):
    """Fill b with the arm's measurements as each lands, so a run stopped part way keeps them."""
    reps = 1 if smoke else 3
    if power and not smoke:  # the speed numbers need an idle Mac too
        bs.POWER = power
        bs.cool()
        b["idle"] = bs.idle(power)
        b["busy"] = b["idle"]["w"] > dbm.IDLE_MAX_W
        if b["busy"]:
            log(f"  {arm}: idle {b['idle']['w']:.2f} W, above {dbm.IDLE_MAX_W:.0f} W: something else is running; "
                f"measuring anyway, flagged BUSY")
    x = measure(model, arm, "gen", 1, 128, reps, power)
    b["tg128"] = {"tps": med(x, "tg_tps"), "reps": reps, "peak_bytes": x["peak_bytes"]}
    log(f"  {arm} tg128: {b['tg128']['tps']:.1f} tok/s, peak memory {x['peak_bytes'] / 1e9:.2f} GB")
    b["ttft"] = {}
    for P in (512,) if smoke else TTFT_P + (TTFT_FULL if full else ()):
        r = 1 if smoke or P > 1024 else 3
        x = measure(model, arm, "gen", P, 1, r, power)
        b["ttft"][P] = {"s": med(x, "ttft_s"), "pp_tps": med(x, "pp_tps"), "reps": r}
        log(f"  {arm} ttft {P}: {b['ttft'][P]['s'] * 1000:.0f} ms ({b['ttft'][P]['pp_tps']:.0f} tok/s prefill)")
    b["pp512"] = {"tps": b["ttft"][512]["pp_tps"], "reps": b["ttft"][512]["reps"]}
    if smoke:
        return b
    b["depth"] = {}
    for d in DEPTHS_FULL if full else DEPTHS:
        x = measure(model, arm, "gen", d, 128, 1, power)
        b["depth"][d] = {"tps": med(x, "tg_tps"), "reps": 1, "peak_bytes": x["peak_bytes"]}
        log(f"  {arm} decode at {d}: {b['depth'][d]['tps']:.1f} tok/s, peak memory {x['peak_bytes'] / 1e9:.2f} GB")
    if power:
        bs.POWER = power
        bs.cool()
        base = bs.idle(power)
        x = measure(model, arm, "gen", 1, 1024, 1, None)
        r = x["runs"][0]
        # the decode is the last 1024/tps seconds of the child; the rest is load, warm-up and the first token
        # each sample weighs the part of the decode it covers (bs.Power.span)
        w, sec = power.span(r["t_end"] - 1024 / r["tg_tps"], r["t_end"])
        if w:
            bw = bs.basis_w(w, weights=sec)
            watts = bw["chip"]
            ram = bw["with_dram"] - watts  # macmon's DRAM (ram_power), apart from the chip
            ex = bs.extra_w(w, sec)  # DCS, system, DC in, SoC, display, GPU SRAM (see bs.Power)
            # with DRAM and DCS, system and DC in (the last two only with the battery not charging): J/token
            idle_x = {k[len("idle_"):]: v for k, v in base.items() if k.startswith("idle_")}
            wider = {k.replace("j_", "j_per_tok_", 1) if k.startswith("j_") else k: v for k, v in
                     bs.wider_bases(w, r["tg_tps"], {**idle_x, "with_dram_w": base.get("with_dram_w")}, sec).items()}
            b["energy"] = {"tps": r["tg_tps"], "all_w": watts, "idle_w": base["w"], "j_per_tok": watts / r["tg_tps"],
                           "ram_w": ram, "j_per_tok_with_dram": (watts + ram) / r["tg_tps"], **ex, **wider,
                           "gpu_mhz": bs.weighted_mean([s[4] for s in w], sec), "busy": base["w"] > dbm.IDLE_MAX_W}
            log(f"  {arm} energy: {r['tg_tps']:.1f} tok/s at {watts:.2f} W + DRAM {ram:.2f} W (idle {base['w']:.2f} W): "
                f"{b['energy']['j_per_tok_with_dram']:.3f} J/token with DRAM, {b['energy']['j_per_tok']:.3f} without")
    return b


# ------------------------------------------------------------------ parity


def parity(model, sha):
    ref_path = REFS / f"{sha[:12]}.json"
    if not ref_path.exists():
        return None, {"result": "no reference for this model.safetensors: nothing to compare with"}
    ref = json.loads(ref_path.read_text())
    eng = json.loads((ENGINE_REFS / f"{ref['engine_ref']}.json").read_text())
    p = measure(model, "whittle", "parity")["runs"]
    want = eng["parity"]["dump"]["argmax"]
    n = len(want)
    if len(p["argmax"]) != n:
        return p, {"result": f"FAIL (the text tokenized to {len(p['argmax'])} tokens, the engine's to {n})"}
    agree = sum(a == b for a, b in zip(p["argmax"], want))
    short = eng["parity"]["generations"]["short_mtp0"]["tokens"]
    diff = next((i for i, (a, b) in enumerate(zip(p["short"], short)) if a != b), None)
    if diff is None and len(p["short"]) != len(short):
        diff = min(len(p["short"]), len(short))
    v = {"engine_ref": ref["engine_ref"], "ref_device": eng["machine"]["device"], "argmax_vs_engine": f"{agree}/{n}",
         "greedy_short": "identical" if diff is None else f"first difference at token {diff}"}
    if ref.get("argmax"):
        v["argmax_vs_ref_mlx"] = f"{sum(a == b for a, b in zip(p['argmax'], ref['argmax']))}/{n}"
    # The argmax is one forward pass (the prefill kernels); the greedy reply runs the decode kernels, so it is
    # gated too. A wrong decode kernel parts from the engine's reply at once; a near-tie (the engine's
    # activations are coded to int8, MLX's attention and norms add in another order) can turn it later on.
    bad = []
    if agree < n - 2:
        bad.append(f"argmax {agree}/{n}")
    if diff is not None and diff < GREEDY_MIN_SAME:
        bad.append(f"greedy reply differs at token {diff}")
    what = f"against the Whittle engine on the {v['ref_device']}"
    v["result"] = (f"FAIL ({'; '.join(bad)} {what})" if bad else
                   f"PASS (argmax {agree}/{n}, greedy reply {v['greedy_short']}, {what})")
    return p, v


# ------------------------------------------------------------------ summary


def precision(folder):
    """The pack's weight precision from its config.json: "4-bit" (its quantization), else "bf16"."""
    try:
        c = json.loads((Path(folder) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    q = c.get("quantization") or c.get("quantization_config")
    return f"{q['bits']}-bit" if isinstance(q, dict) and q.get("bits") else "bf16"


def summary(res):
    m = res["machine"]
    who = "Whittle" if res.get("model_id", bench_csv.MODEL_ID) == bench_csv.MODEL_ID else res["model_id"]
    rt = "MLX Swift" if res.get("runtime") == "swift" else "MLX"
    L = [f"# {who} on {rt} ({res['model']['file']}), {m['device']}", "",
         f"{m['chip']}, {bench_csv.cpu_cores(m.get('cpu_cores'))} CPU cores, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB "
         f"(GPU may use {m['gpu_budget_gb']:.1f} GB), macOS {m['os']}; {m['power']}. {res['mlx']}, whittle-engine "
         f"{res['engine']}, {res['date']}." + (" Smoke check: the numbers are only a check." if res["smoke"] else ""), "",
         f"## {res['model']['file']} ({res['model']['bytes'] / 1e9:.2f} GB, model.safetensors sha256 "
         f"{res['model']['sha256'][:12]})", ""]
    v = res.get("parity_verdict")
    if v:
        L += [f"**Parity: {v['result']}**.", ""]
    arms = [a for a in ARMS if (res.get("bench") or {}).get(a)]
    if arms:
        L += ["| Measure | " + " | ".join(f"{rt}{ARMS[a][1][5:]}" + (" (BUSY: re-run)" if res["bench"][a].get("busy") else "")
                                         for a in arms) + " |", "|---|" + "---|" * len(arms)]

        def row(name, f):
            vals = []
            for a in arms:
                try:
                    vals.append(f(res["bench"][a]))
                except (KeyError, TypeError):
                    vals.append("")
            if any(vals):
                L.append(f"| {name} | " + " | ".join(vals) + " |")

        row("tg128", lambda b: f"{b['tg128']['tps']:.1f} tok/s")
        row("pp512", lambda b: f"{b['pp512']['tps']:.0f} tok/s")
        def at(x, k):  # a results dict's int key, also as read back from mlx_bench.json (a string)
            return x[k] if k in x else x[str(k)]

        for P in TTFT_P + TTFT_FULL:
            row(f"time to first token, {P:,} tokens", lambda b, P=P: f"{at(b['ttft'], P)['s'] * 1000:.0f} ms")
        for d in DEPTHS_FULL:
            row(f"decode at {d // 1024}k", lambda b, d=d: f"{at(b['depth'], d)['tps']:.1f} tok/s")
        wb = res["model"]["bytes"]
        row("peak memory, new chat", lambda b: f"{b['tg128']['peak_bytes'] / 1e9:.2f} GB, "
            f"{(b['tg128']['peak_bytes'] - wb) / 1e9:.2f} beyond the weights")
        row("energy, 1,024-token decode", lambda b: (f"{b['energy']['j_per_tok_with_dram']:.3f} J/token with DRAM, "
                                                      if "j_per_tok_with_dram" in b["energy"] else "")
            + f"{b['energy']['j_per_tok']:.3f} CPU + GPU"
            + (" (BUSY: re-run with the Mac idle)" if b["energy"]["busy"] else ""))
        L.append("")
    for what, why in (res.get("stopped") or {}).items():
        L += [f"**{'The run' if what == 'run' else rt + ARMS[what][1][5:]} stopped before the end:** "
              + why.strip().splitlines()[-1] if why.strip() else "", ""]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="the MLX pack folder (whittle-9b-mlx)")
    ap.add_argument("--smoke", action="store_true", help="parity, tg128 and a 512-token prompt once per version (minutes)")
    ap.add_argument("--full", action="store_true", help="time to first token at 16k and 32k, decode at 16k, 32k and 64k too")
    ap.add_argument("--only", default="parity,bench", help="comma list of parity,bench")
    ap.add_argument("--arms", default="whittle,stock", help="comma list of whittle (Whittle's MLX kernels), stock (stock MLX)")
    ap.add_argument("--allow-battery", action="store_true", help="bench on battery (no CSV rows)")
    ap.add_argument("--allow-low-power", action="store_true", help="bench in Low Power Mode (no CSV rows)")
    ap.add_argument("--no-energy", action="store_true", help="measure without macmon: no energy and no cool-down")
    ap.add_argument("--make-ref", metavar="ENGINE_SHA12", help="write refs/<sha>.json for --model, pointing at the engine's "
                                                               "tools/device_bench/refs/<ENGINE_SHA12>.json for the same weights")
    ap.add_argument("--by", default=bench_csv.default_by(), help="who ran it, for the CSVs' by column")
    ap.add_argument("--out", help="result directory (default mlx_bench_<Mac>_<date>[_<model id>]_<energy mode>)")
    ap.add_argument("--model-id", default=bench_csv.MODEL_ID,
                    help="the CSVs' model column, for another model's MLX folder with --arms stock (qwen35-9b, "
                         "bonsai2-ternary-9b); default Whittle's")
    ap.add_argument("--runtime", choices=("python", "swift"), default="python",
                    help="python: mlx-lm (default); swift: MLX Swift, mlx_swift/'s whittle-mlx-bench (setup.sh --swift)")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        print(json.dumps(child(json.loads(a.child))))
        return
    global RUNTIME
    RUNTIME = a.runtime
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("needs an Apple-silicon Mac")
    if not a.model:
        ap.error("--model is required")
    try:
        import importlib.metadata as md
        mlx_ver = f"mlx-lm {md.version('mlx-lm')}, mlx {md.version('mlx')}"
    except Exception:  # noqa: BLE001
        sys.exit(f"{sys.executable} has no mlx-lm: run tools/mlx_bench/setup.sh, then use the python it prints")
    if a.runtime == "swift":
        if not SWIFT_BIN.exists():
            sys.exit(f"{SWIFT_BIN} not found: run tools/mlx_bench/setup.sh --swift (needs Xcode)")
        mlx_ver = f"MLX Swift ({swift_versions()}), prefill in {SWIFT_PREFILL}-token steps"
    model = Path(a.model).expanduser()
    weights = model / "model.safetensors"
    if not weights.exists() and (model / "model.safetensors.index.json").exists():
        weights = model / "model.safetensors.index.json"  # a sharded pack (a reference model's): its index names it
    if not weights.exists():
        sys.exit(f"{weights} not found: --model is the whittle-9b-mlx folder")
    only = set(a.only.split(","))
    if "bench" in only and not a.smoke and not bs.power_source().startswith("AC Power") and not a.allow_battery:
        sys.exit(f"on battery ({bs.power_source()}): plug in (or --smoke, or --allow-battery)")
    if "bench" in only and not a.smoke and dbm.low_power() is True and not a.allow_low_power:
        sys.exit("Low Power Mode is on (pmset -g: lowpowermode 1), which caps the GPU's clock: turn it off in "
                 "System Settings > Battery > Low Power Mode (Never), or sudo pmset -a lowpowermode 0, "
                 "then run this again (or --allow-low-power)")
    if "bench" in only and not bs.have_macmon():
        if not (a.smoke or a.no_energy):  # energy is part of every measuring run, as in the device bench
            sys.exit("macmon not found: brew install macmon (it reads the chip's energy; --no-energy measures without it)")
        log("macmon not found (brew install macmon): no energy, and no cool-down between measurements")

    m = dbm.machine()
    m["gpu_budget_gb"] = dbm.gpu_budget() / 2**30
    tag = "" if a.model_id == bench_csv.MODEL_ID else f"_{a.model_id}"
    rt = "_swift" if a.runtime == "swift" else ""
    out = Path(a.out or f"mlx_bench_{m['device'].replace(' ', '_')}_{datetime.date.today()}{tag}{rt}{dbm.mode_slug()}"
               + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    log(f"{m['device']}: {m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB, macOS {m['os']}; {m['power']}. "
        f"{mlx_ver}. Results go to {out}")
    log(f"hashing {weights.name} ...")
    res = {"machine": m, "engine": dbm.engine_rev(REPO), "mlx": mlx_ver, "runtime": a.runtime,
           "date": str(datetime.date.today()),
           "smoke": a.smoke, "runs": [{"power": m["power"], "smoke": a.smoke, "low_power": m["low_power"] is True}],
           "model_id": a.model_id, "model": {"file": model.name, "precision": precision(model), "bytes": loaded_bytes(model), "file_bytes": sum(f.stat().st_size for f in model.glob("*.safetensors")),
                     "sha256": dbm.sha256(weights)}}
    path = out / "mlx_bench.json"

    def save():
        path.write_text(json.dumps(res, indent=1, default=str))

    save()
    if "parity" in only:
        if a.make_ref:
            REFS.mkdir(exist_ok=True)
            (REFS / f"{res['model']['sha256'][:12]}.json").write_text(json.dumps(
                {"model": res["model"], "engine_ref": a.make_ref, "machine": m["device"], "mlx": mlx_ver, "date": res["date"]},
                indent=1))
        log("parity: argmax over the engine's fixed text, and a greedy chat reply ...")
        p, res["parity_verdict"] = parity(model, res["model"]["sha256"])
        if a.make_ref and p:
            rp = REFS / f"{res['model']['sha256'][:12]}.json"
            ref = json.loads(rp.read_text())
            ref["argmax"] = p["argmax"]
            rp.write_text(json.dumps(ref, indent=1))
            log(f"wrote the reference {rp}")
        res["parity"] = p
        log(f"parity: {res['parity_verdict']['result']}")
        save()
    if "bench" in only:
        budget = m["gpu_budget_gb"] * 2**30
        if res["model"]["bytes"] + 1.5 * 2**30 > budget:
            res["skipped"] = f"doesn't fit: the GPU may use {m['gpu_budget_gb']:.1f} GB"
            log(res["skipped"])
        else:
            power = bs.Power() if bs.have_macmon() else None
            res["bench"] = {}
            try:
                for arm in a.arms.split(","):
                    log(f"bench, {arm}: {ARMS[arm][2]} ...")
                    try:
                        bench(model, arm, power, a.full, a.smoke, res["bench"].setdefault(arm, {}))
                    except Exception as e:  # keep the other arms and write what was measured
                        res.setdefault("stopped", {})[arm] = str(e)[-1500:]
                        log(f"bench, {arm}: stopped: {str(e)[-1500:]}")
                    save()
            except KeyboardInterrupt:
                res.setdefault("stopped", {})["run"] = "interrupted (Ctrl-C)"
                log("interrupted: writing what was measured")
            finally:
                save()
                bs.close_power(power)
    res["runs"][0]["power_after"] = bs.power_source()
    save()
    d = bench_csv.write(out, a.by, model_id=a.model_id)
    text = summary(res)
    (out / "summary.md").write_text(text)
    print(text)
    log(f"wrote {path}, {out / 'summary.md'} and {d}. Send the whole {out} folder back.")


if __name__ == "__main__":
    main()
