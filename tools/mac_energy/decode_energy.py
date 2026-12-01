#!/usr/bin/env python3
"""Energy per token of a 1,024-token decode, engine against engine, back to back on one Mac.

    python3 tools/mac_energy/decode_energy.py --out results/decode_energy_<Mac>_<date> [--rounds 2] \\
        --arm wtg2_0=whittle:./tg_cli:~/models/whittle/whittle-9b-WTG2_0.whittlebin \\
        --arm bonsai_pq2_0=llama:~/.whittle/src/prism-llama.cpp/build/bin/llama-bench:~/models/whittle/bonsai2-gguf/Ternary-Bonsai-2-9B-PQ2_0.gguf \\
        --arm qwen_mlx_4bit=mlx:~/.whittle/venv-mlx/bin/python:~/models/whittle/qwen-mlx-4bit

An arm is NAME=KIND:BIN:MODEL[:ENV=VAL,...] (ENV sets environment variables for that arm, e.g. WHITTLE_KV=f16):

  whittle  BIN is tg_cli:                 tg_cli MODEL --metal --time decode:0:N --reps 1
  llama    BIN is llama-bench, of any llama.cpp build (PrismML's for its PQ2_0 files):
                                           llama-bench -m MODEL -p 0 -n N -r 1 -ngl 99 -fa 1 -o json
  mlx      BIN is a Python with mlx-lm;   MODEL is an MLX folder; tools/mlx_bench/mlx_bench.py's own child process
                                           (a warm-up, then a 1-token random prompt and N greedy tokens, end of
                                           sequence suppressed)
  swift    BIN is whittle-mlx-bench (tools/mlx_bench/setup.sh --swift); MODEL is an MLX folder that mlx-swift-lm
                                           loads (Whittle's MLX pack, Ternary Bonsai 2's MLX release): the same job as
                                           mlx_bench.py --runtime swift (a 64-token warm-up, then a 1-token random
                                           prompt and N greedy tokens, end of sequence suppressed, prefill in
                                           512-token steps)

Each arm decodes N tokens (default 1,024) from an empty context, or after a D-token random prompt with --depth D
(a comma list runs every depth in turn, each arm at each depth its own row), every round; the arms run back to
back, the order reversed every other round (--rounds, default 2), so neither the first nor the last arm is always
the one on a warmer Mac. The prefill of a --depth prompt is outside the energy window. Before each arm: the GPU below 50 C, then an idle window (tg_bench_std.idle: the arm is
flagged BUSY when something else draws power). The decode's window is its last N / tok/s seconds, which leaves
out model load and warm-up.

Energy, from macmon (tools/tg_bench_std.py's sampler, at 200 ms; MACMON=<path> for a pinned copy), J per
generated token = W / tok/s on each basis, from the median over the window of each sample's own sum, and from
its mean beside it (each sample weighted by the part of the window it covers: tg_bench_std.Power.span):

  cpu_gpu        cpu_power + gpu_power                 what powermetrics-based figures measure
  chip           + ane_power
  with_dram      + ram_power (DRAM)
  with_dram_dcs  + dcs_power (the memory controller and fabric; macmon 0.12)
  system         sys_power, the Mac's own system power sensor (display included; not wall power)
  dc_in          dc_in_power, the DC power from the power supply (macmon 0.12; not wall power: no supply losses)

The headline bases are cpu_gpu and with_dram; system and dc_in are supporting data only. They count only when the
battery was not charging for the whole window and the window was 3 s or longer (tg_bench_std.battery); connect
the charger straight to the Mac, no USB-C hub or dock between them (one Mac's dc_in_power read bogus through a
hub). Net of idle beside each basis, here and in summary.md. macmon's all_power is never used: 0.8 makes it CPU + GPU + ANE, 0.12 the whole SoC. sys_power and
dc_in_power come from the SMC, which lags the load by about a second: they need a window of several seconds (a
1,024-token decode is 10-40 s), so --smoke's 64 tokens check the tool, not those two bases. On macmon 0.12.1
sys_power also reads as dc_in_power one sample late, and at a change of load sometimes equals CPU + GPU + ANE +
DRAM + DCS exactly (a stale SMC reading, it seems): over a short window "system" can be the SoC and DRAM sum.

An arm whose model doesn't fit the GPU's memory budget (Metal's recommendedMaxWorkingSetSize, less 1.5 GB for the
cache and buffers) is skipped and named in summary.md. Refuses to start, and stops before an arm, on battery or in
Low Power Mode. caffeinate -dims holds the display
awake for the run; its brightness is recorded. Writes OUT/decode_energy.json after every arm, and OUT/summary.md
(per arm the median over rounds, total and net of idle, and the first arm's energy saved against each other arm)
and OUT/csv/ (tools/bench_csv.py: tok/s, every basis, and each net of idle in energy_net.csv) at the end.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "device_bench"))
import bench_csv  # noqa: E402  (arm_label, write)
import tg_bench_std as bs  # noqa: E402  (Power, cool, idle, basis_w, battery, power_source)
import tg_device_bench as dbm  # noqa: E402  (machine, low_power, engine_rev, sha256)

MLX_BENCH = TOOLS / "mlx_bench" / "mlx_bench.py"
KINDS = ("whittle", "llama", "mlx", "swift")
END_GUARD_S = 0.3  # whittle and llama: the process's exit after its timed decode, left out of the window


def log(m):
    print(m, file=sys.stderr, flush=True)


def parse_arm(s):
    a = bs.parse_arm(s)
    if a["kind"] not in KINDS:
        sys.exit(f"--arm {s}: KIND is one of {', '.join(KINDS)}")
    a["bin"], a["model"] = os.path.expanduser(a["bin"]), os.path.expanduser(a["model"])
    for k in ("bin", "model"):
        if not Path(a[k]).exists():
            sys.exit(f"--arm {s}: {a[k]} not found")
    return a


def command(arm, n, d=0):
    if arm["kind"] == "whittle":
        return [arm["bin"], arm["model"], "--metal", "--time", f"decode:{d}:{n}", "--reps", "1", "--ctx", str(d + n + 16)]
    if arm["kind"] == "llama":
        return [arm["bin"], "-m", arm["model"], "-p", "0", "-n", str(n), "-d", str(d), "-r", "1", "-ngl", "99", "-fa", "1",
                "-o", "json"]
    if arm["kind"] == "swift":  # the real path: whittle-mlx-bench fails on a symlinked folder
        return [arm["bin"], os.path.realpath(arm["model"]), swift_job_file(arm, n, d)]
    job = {"model": arm["model"], "kind": "gen", "P": max(d, 1), "N": n, "reps": 1}
    return [arm["bin"], str(MLX_BENCH), "--child", json.dumps(job)]


def swift_job_file(arm, n, d=0):
    """whittle-mlx-bench's job file, written once per arm and depth: mlx_bench.py's swift job for P=max(d, 1) (its
    prompt generator and prefill step), so this arm decodes exactly as mlx_bench.py --runtime swift does."""
    jobs = arm.setdefault("jobs", {})
    if d not in jobs:
        import tempfile

        import numpy as np

        sys.path.insert(0, str(TOOLS / "mlx_bench"))
        import mlx_bench

        rng = np.random.default_rng(1)
        prompts = [rng.integers(1000, 100000, 64).tolist(), rng.integers(1000, 100000, max(d, 1)).tolist()]
        fd, jobs[d] = tempfile.mkstemp(prefix="decode_energy_swift_", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump({"N": n, "prompts": prompts, "prefill_step": mlx_bench.SWIFT_PREFILL}, f)
    return jobs[d]


def decode(arm, n, d=0):
    """Run the arm's decode once: (tok/s, the decode's end time, the engine's build) or raises RuntimeError."""
    env = dict(os.environ, **arm["extra"])
    p = subprocess.run(command(arm, n, d), capture_output=True, text=True, env=env)
    t1 = time.time()
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}: {(p.stderr or p.stdout)[-1500:]}")
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    if arm["kind"] == "whittle":
        return n / json.loads(last)["seconds"], t1 - END_GUARD_S, None
    if arm["kind"] == "llama":
        r = json.loads(p.stdout)[0]
        if r.get("n_gen") != n:
            raise RuntimeError(f"llama-bench decoded {r.get('n_gen')} tokens, not {n}")
        return r["avg_ts"], t1 - END_GUARD_S, f"{r.get('build_commit')} (build {r.get('build_number')})"
    r = json.loads(last)[0]
    if int(r["tokens"]) != n:
        raise RuntimeError(f"{'MLX Swift' if arm['kind'] == 'swift' else 'mlx-lm'} decoded {r['tokens']} tokens, not {n}")
    return r["tg_tps"], r["t_end"], None


def engine_info(arm):
    """What the arm runs, recorded once: the engine's revision or versions, and the model's bytes and sha256."""
    if arm["kind"] == "whittle":
        eng = f"whittle-engine {dbm.engine_rev(os.path.dirname(os.path.abspath(arm['bin'])))}"
    elif arm["kind"] == "llama":
        eng = "llama.cpp llama-bench (build from its first run)"
    elif arm["kind"] == "swift":
        sys.path.insert(0, str(TOOLS / "mlx_bench"))
        import mlx_bench

        eng = f"MLX Swift ({mlx_bench.swift_versions()}), whittle-mlx-bench, prefill in 512-token steps"
    else:
        v = subprocess.run([arm["bin"], "-c", "import mlx.core as mx, mlx_lm; print(mx.__version__, mlx_lm.__version__)"],
                           capture_output=True, text=True).stdout.split()
        eng = f"mlx {v[0]}, mlx-lm {v[1]}" if len(v) == 2 else "mlx-lm (versions unreadable)"
    m = Path(arm["model"])
    files = sorted(m.glob("*.safetensors")) if m.is_dir() else [m]
    log(f"{arm['name']}: sha256 of {len(files)} file(s) ...")
    mid, fmt = bench_csv.arm_label(arm["kind"], arm["model"])
    return {"engine": eng, "model_id": mid, "format": fmt, "model": {"path": str(m), "bytes": sum(f.stat().st_size for f in files),
                                     "sha256": {f.name: dbm.sha256(f) for f in files}}}


def mains_check():
    """None on mains with Low Power Mode off, else why not."""
    src = bs.power_source()
    if not src.startswith("AC Power"):
        return f"on battery ({src})"
    if dbm.low_power() is True:
        return "Low Power Mode is on"
    return None


def one(arm, power, n, d=0):
    """One arm's measurement: cool, idle window, the decode, and each basis over its window."""
    bs.cool()
    base = bs.idle(power)  # IDLE_S seconds, ending now
    t = time.time()
    iw = bs.basis_w(power.window(t - bs.IDLE_S, t), statistics.median)
    row = {"idle": base, "busy": base["w"] > bs.IDLE_MAX_W, "idle_w": iw}
    try:
        tps, end, build = decode(arm, n, d)
    except (RuntimeError, ValueError, KeyError, IndexError) as e:
        row["failed"] = str(e)[-1500:]
        return row
    w, sec = power.span(end - n / tps, end)
    med, mean, bat = bs.basis_w(w, statistics.median), bs.basis_w(w, weights=sec), bs.battery(w)
    row.update(tps=tps, window_s=n / tps, samples=len(w), build=build, battery_check=bat,
               display=bs.display_state(), w_median=med, w_mean=mean,
               gpu_mhz=statistics.median(x[4] for x in w) if w else None, gpu_temp_c=bs.gpu_temp(w),
               gpu_ram_w=bs.extra_w(w)["gpu_ram_w"])
    for k in bs.BASES:
        if med[k] is None:
            continue
        if k in ("system", "dc_in") and not bat[f"{k}_valid"]:
            row[f"{k}_not_valid"] = bat["why"]
            continue
        row[f"j_{k}"] = med[k] / tps
        row[f"j_{k}_mean"] = mean[k] / tps
        if iw[k] is not None:
            row[f"j_{k}_net"] = (med[k] - iw[k]) / tps
    return row


def summary(res):
    """Per arm, the median over its good rounds; then the first arm's energy saved against each other arm."""
    arms = list(res["arms"])
    med = {}
    for name in arms:
        ok = [r for r in res["rounds"].get(name, []) if "tps" in r and not r.get("busy")]
        if ok:
            med[name] = {"tps": statistics.median(r["tps"] for r in ok), "rounds": len(ok)}
            for k in bs.BASES:
                for key, to in ((f"j_{k}", k), (f"j_{k}_net", f"{k}_net")):
                    v = [r[key] for r in ok if key in r]
                    if len(v) == len(ok):  # every good round has it: a basis left out of any round is left out
                        med[name][to] = statistics.median(v)
    m = res["machine"]
    dep = [d for d in res.get("depths", [0]) if d]
    L = [f"# {res['n']:,}-token decode energy" + (f" at depth {', '.join(f'{d:,}' for d in dep)}" if dep else "")
         + f", {m['device']}", "",
         f"{m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB, macOS {m['os']}; {m['power']}; macmon "
         f"{m['macmon']}; display brightness {m['display'].get('brightness')}; {res['when']}; {res['n']} tokens, "
         f"{res['rounds_n']} rounds, order reversed every other round", "",
         "J per generated token, median over rounds of each round's median-power figure, total and net of the "
         "idle draw measured before the arm on the same basis. cpu_gpu is what powermetrics-based figures "
         "measure; cpu_gpu and with_dram are the headline bases. system is the Mac's own sensor and dc_in the "
         "power supply's input, neither is wall power; both are supporting data, only with the battery not "
         "charging and the charger straight into the Mac.", "", "Total:", "",
         "| Arm | tok/s | " + " | ".join(bs.BASES) + " |", "|---|---|" + "---|" * len(bs.BASES)]
    for name in arms:
        x = med.get(name)
        if not x:
            L.append(f"| {name} | no good round | " + " | " * (len(bs.BASES) - 1) + " |")
            continue
        L.append(f"| {name} | {x['tps']:.1f} | " + " | ".join(f"{x[k]:.4f}" if k in x else "-" for k in bs.BASES) + " |")
    L += ["", "Net of idle:", "", "| Arm | tok/s | " + " | ".join(bs.BASES) + " |", "|---|---|" + "---|" * len(bs.BASES)]
    for name in arms:
        x = med.get(name)
        if x:
            L.append(f"| {name} | {x['tps']:.1f} | "
                     + " | ".join(f"{x[k + '_net']:.4f}" if k + "_net" in x else "-" for k in bs.BASES) + " |")
    lead = {}  # each depth's first arm: the one the others are compared with at that depth
    for name in arms:
        lead.setdefault(res["arms"][name].get("depth", 0), name)
    for first in lead.values():
        others = [n for n in arms if n != first and res["arms"][n].get("depth", 0) == res["arms"][first].get("depth", 0)]
        if first not in med or not others:
            continue
        L += ["", f"Energy {first} saves against each arm (1 - its J/token over theirs):", "",
              "| Against | " + " | ".join(bs.BASES) + " |", "|---|" + "---|" * len(bs.BASES)]
        for name in others:
            if name in med:
                L.append(f"| {name} | " + " | ".join(
                    f"{1 - med[first][k] / med[name][k]:.0%}" if k in med[first] and k in med[name] else "-"
                    for k in bs.BASES) + " |")
    busy = [f"{n} round {i}" for n in arms for i, r in enumerate(res["rounds"].get(n, [])) if r.get("busy")]
    failed = [f"{n} round {i}: {r['failed'][-200:]}" for n in arms for i, r in enumerate(res["rounds"].get(n, []))
              if r.get("failed")]
    if busy:
        L += ["", "Left out, the Mac busy before the arm: " + ", ".join(busy)]
    if res.get("skipped"):
        L += ["", "Not run, too big for this Mac's GPU memory budget:"] + [f"- {n}: {w}" for n, w in res["skipped"].items()]
    if failed:
        L += ["", "Failed:"] + [f"- {f}" for f in failed]
    res["median"] = med
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--arm", action="append", required=True, help="NAME=KIND:BIN:MODEL[:ENV=VAL,...]")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--depth", default="0", help="context before the decode, in tokens; a comma list runs each "
                    "(e.g. 4096,16384,32768,65536); each arm at each depth is its own row, named NAME_d<depth>")
    ap.add_argument("--out", help="results folder (default results/decode_energy_<Mac>_<date>)")
    ap.add_argument("--smoke", action="store_true", help="64 tokens, one round, short idle: a check of the tool")
    a = ap.parse_args()
    arms = [parse_arm(s) for s in a.arm]
    if len({x["name"] for x in arms}) != len(arms):
        sys.exit("arm names must differ")
    if a.smoke:
        a.tokens, a.rounds, bs.IDLE_S = 64, 1, 3
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("needs an Apple-silicon Mac")
    if not bs.have_macmon():
        sys.exit("macmon not found: tools/mac_energy/setup.sh fetches the pinned one (or MACMON=<path>)")
    why = mains_check()
    if why and not a.smoke:
        sys.exit(f"{why}: plug in and turn Low Power Mode off")
    m = dbm.machine()
    budget = dbm.gpu_budget()
    m["gpu_budget_gb"] = budget / 2**30
    skipped = {}
    for x in list(arms):  # a model that doesn't fit the GPU's budget would page: its numbers would measure the SSD
        ok, need = dbm.fits(Path(x["model"]), budget)
        if not ok:
            skipped[x["name"]] = (f"doesn't fit: needs {need / 2**30:.1f} GB, the GPU may use "
                                  f"{budget / 2**30:.1f} GB")
            log(f"SKIP {x['name']}: {skipped[x['name']]}")
            arms.remove(x)
    if not arms:
        sys.exit("no arm fits this Mac's GPU memory budget")
    out = Path(a.out or f"results/decode_energy_{m['device'].replace(' ', '_')}_{time.strftime('%Y-%m-%d')}"
               + ("_smoke" if a.smoke else ""))
    os.makedirs(out, exist_ok=True)
    depths = [int(d) for d in a.depth.split(",")]
    info = {x["name"]: engine_info(x) for x in arms}
    groups = [[x if depths == [0] else {**x, "name": f"{x['name']}_d{d}", "base": x["name"], "jobs": x.setdefault("jobs", {})}
               for x in arms] for d in depths]  # one group of arms per depth; a depth's arms share the base's job files
    for d, g in zip(depths, groups):
        for x in g:
            x["depth"] = d
    flat = [x for g in groups for x in g]
    res = {"machine": m, "when": time.strftime("%Y-%m-%d %H:%M"), "n": a.tokens, "rounds_n": a.rounds, "smoke": a.smoke,
           "depths": depths, "arms": {x["name"]: {**x, **info[x.get("base", x["name"])]} for x in flat}, "rounds": {},
           "skipped": skipped}

    def save():
        (out / "decode_energy.json").write_text(json.dumps(res, indent=1))

    power = bs.POWER = bs.Power()
    time.sleep(2)
    try:
        for r in range(a.rounds):
            for arm in [x for g in groups for x in (g if r % 2 == 0 else g[::-1])]:
                why = mains_check()
                if why and not a.smoke:
                    res["stopped"] = f"before {arm['name']} round {r}: {why}"
                    log(f"STOP {res['stopped']}")
                    raise KeyboardInterrupt
                log(f"round {r} {arm['name']} ...")
                x = one(arm, power, a.tokens, arm["depth"])
                x.update(round=r, order="forward" if r % 2 == 0 else "reversed", when=time.strftime("%H:%M:%S"),
                         power=bs.power_source())
                if x.get("build"):  # llama-bench reports its build
                    res["arms"][arm["name"]]["engine"] = f"llama.cpp {x['build']}"
                res["rounds"].setdefault(arm["name"], []).append(x)
                save()
                if "failed" in x:
                    log(f"  FAILED: {x['failed'][-300:]}")
                else:
                    log(f"  {x['tps']:.1f} tok/s" + (" BUSY" if x["busy"] else "") + "; J/token " + ", ".join(
                        f"{k} {x['j_' + k]:.4f}" for k in bs.BASES if "j_" + k in x)
                        + "".join(f"; {k} left out: {x[k + '_not_valid']}" for k in ("system", "dc_in")
                                  if k + "_not_valid" in x))
    except KeyboardInterrupt:
        res.setdefault("stopped", "interrupted")
    finally:
        bs.close_power(power)
        for arm in arms:
            for f in arm.get("jobs", {}).values():
                os.unlink(f)
    s = summary(res)
    save()
    (out / "summary.md").write_text(s)
    print(s)
    bench_csv.write(out)
    log(f"wrote {out / 'decode_energy.json'}, summary.md and {out / 'csv'} (every number as a CSV row)")
    return 1 if res.get("stopped") else 0


if __name__ == "__main__":
    sys.exit(main())
