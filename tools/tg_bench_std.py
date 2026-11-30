#!/usr/bin/env python3
"""On-device LLM benchmark under the published standards, Whittle (tg_cli) on this machine,
one arm at a time, interleaved round by round.

What it measures (every figure is greedy, no sampling, random token prompts):

- llama.cpp's llama-bench: tg128 and pp512 in tok/s, mean of reps.
- MLPerf Client v2.0 LLM categories (ISL/OSL): TTFT (s) and TPS = tokens/s after the first
  token, for 128/256 content generation, 512/512 creative writing, 830/256 structured text,
  1856/128 code analysis, 3906/128 summarisation 4K, 7631/128 summarisation 8K (extended).
  MLPerf's own prompts (OpenOrca, GovReport) are not used; lengths only.
- Qualcomm AI Hub: prefill tok/s and the TTFT range, 128 tokens to a full 4096-token context.
- Long context: decode tok/s at depths 0, 4k, 16k, 32k, 64k (OSL 128 after a depth-D prefill).
- Energy: macmon's cpu_power + gpu_power + ane_power (IOReport), summed here rather than read from its
  all_power, which newer macmon (0.12) widens to the whole SoC; not DRAM (ram_power, recorded beside it),
  nor the display, the charger or the rest of the board. macmon's version is recorded. The wider bases
  (DRAM, DCS, the Mac's system power, the power supply's input) are recorded beside it; the system and DC-in
  ones only when the battery was not charging for the whole window and the window was 3 s or longer (see
  battery()), and only as supporting data: the charger straight into the Mac, no hub or dock. Each macmon sample
  is the mean power over the interval before its stamp, so a window's energy is each sample's power times the
  part of the window it covers (span(), energy_j()), not the mean of the samples stamped inside it times the
  window's length, which takes in up to an interval before the window and leaves out its end. The display is kept
  awake (caffeinate -dims, for as long as the sampler runs) and its brightness recorded. Measured
  during a sustained 1,024-token decode, as mWh per
  generated token, two ways: total (that power / tok/s) and net (minus an idle baseline). The idle
  baseline is taken per arm, right before its run, after the GPU has cooled, as the median over
  IDLE_S seconds; its spread is recorded, since background work on the Mac moves it. Total is
  the robust figure to compare; net isolates the inference itself. Power source and battery
  state are recorded with the machine.

Definitions match llama.cpp's llama-bench: TTFT = a P-token prompt through to the first token's logits
(llama-bench -p P -n 0; tg_cli --time prompt:P). TPS at depth D = N decode steps after a D-token
context (llama-bench -d D -n N -p 0; tg_cli --time decode:D:N), N / seconds.

Usage: tg_bench_std.py --arm NAME=KIND:BIN:MODEL[:ENV=VAL,...] ... [--rounds 3] [--out DIR]
  KIND is whittle (BIN = tg_cli). ENV sets environment variables (WHITTLE_KV=q8).
"""

import argparse
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

MLPERF = (("content_gen", 128, 256), ("creative", 512, 512), ("structured", 830, 256),
          ("code_analysis", 1856, 128), ("summ_4k", 3906, 128), ("summ_8k", 7631, 128))
DEPTHS = (0, 4096, 16384, 32768, 65536)
TTFT_P = (128, 512, 1024, 4096, 16384, 32768)
COOL_C = 50.0      # every measurement starts with the GPU below this (deg C), or after COOL_MAX_S
COOL_MAX_S = 600
COOL_WINDOW_S = 5  # the GPU's temperature is the highest over this many seconds: macmon leaves it out of some reads
NO_TEMP_S = 30     # no GPU temperature from macmon for this long: measure without waiting for one
IDLE_S = 15        # idle baseline window before each energy run (s)
IDLE_MAX_W = 2.0  # an idle baseline above this: something else is running
IDLE_TRIES, IDLE_WAIT_S = 3, 30  # a busy baseline is measured again, after a wait, this many times in all
POWER = None       # the macmon sampler, always on: thermal state and clocks of every measurement
NO_TEMP = False    # set once macmon has given no GPU temperature for NO_TEMP_S
META = []          # (label, seconds, mean GPU MHz, max GPU temp) per measurement
PEAK = {}          # tg_cli --time spec: the process's peak memory footprint (bytes, /usr/bin/time -l), latest run


def log(m):
    print(m, file=sys.stderr, flush=True)


def parse_arm(s):
    name, rest = s.split("=", 1)
    parts = rest.split(":")
    kind, binp, model = parts[0], parts[1], parts[2]
    extra = dict(kv.split("=", 1) for kv in parts[3].split(",")) if len(parts) > 3 and parts[3] else {}
    return {"name": name, "kind": kind, "bin": binp, "model": model, "extra": extra}


# ------------------------------------------------------------------ one measurement


def gpu_temp(samples):
    """The highest GPU temperature among the samples that have one, or None: macmon leaves
    gpu_temp_avg null on some reads (most of them on an M4 under macOS 15)."""
    return max((x[3] for x in samples if x[3] is not None), default=None)


def recent_gpu_temp(power):
    now = time.time()
    return gpu_temp(power.window(now - COOL_WINDOW_S, now))


def cool():
    """Wait for the GPU to cool below COOL_C: a fan-cooled laptop throttles under sustained load,
    and a fixed pause leaves whichever arm runs later (or hotter) at a lower clock. If macmon gives
    no GPU temperature for NO_TEMP_S, say so once and stop waiting for the rest of the run."""
    global NO_TEMP
    t0 = time.time()
    while POWER and not NO_TEMP and time.time() - t0 < COOL_MAX_S:
        t = recent_gpu_temp(POWER)
        if t is not None and t < COOL_C:
            break
        if time.time() - t0 >= NO_TEMP_S and gpu_temp(POWER.window(t0, time.time())) is None:
            NO_TEMP = True
            log(f"macmon gave no GPU temperature for {NO_TEMP_S} s: measuring without the cool-down")
            break
        time.sleep(2)


def measured(label, fn):
    cool()
    t0 = time.time()
    v = fn()
    t1 = time.time()
    if POWER:
        w = POWER.window(t0, t1)
        META.append({"label": label, "s": t1 - t0, "gpu_mhz": statistics.mean(x[4] for x in w) if w else None,
                     "gpu_temp_max": gpu_temp(w)})
    return v


def whittle(arm, spec, ctx):
    env = dict(os.environ, **arm["extra"])
    cmd = [arm["bin"], arm["model"], "--metal", "--time", spec, "--reps", "1", "--ctx", str(ctx)]
    timed = Path("/usr/bin/time").exists()  # the peak memory footprint: what the process uses beyond the mapped file
    PEAK.pop(spec, None)
    p = subprocess.run((["/usr/bin/time", "-l"] if timed else []) + cmd, capture_output=True, text=True, env=env)
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{p.stderr[-2000:]}")
    for line in p.stderr.splitlines()[::-1] if timed else ():
        if line.strip().endswith("peak memory footprint"):
            PEAK[spec] = int(line.split()[0])
            break
    return json.loads(p.stdout.strip().splitlines()[-1])["seconds"]


def ttft(arm, P):
    return measured(f"{arm['name']} ttft {P}", lambda: _ttft(arm, P))


def tps(arm, D, N):
    return measured(f"{arm['name']} tps d{D} n{N}", lambda: _tps(arm, D, N))


def _ttft(arm, P):
    return whittle(arm, f"prompt:{P}", P + 16)


def _tps(arm, D, N):
    """Decode tokens/s over N steps after a D-token context."""
    return N / whittle(arm, f"decode:{D}:{N}", D + N + 16)


# ------------------------------------------------------------------ energy


# the macmon binary: $MACMON, else the pinned copy tools/mac_energy/setup.sh fetches into $WHITTLE_HOME/bin,
# else macmon on PATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import whittle_paths  # noqa: E402

PINNED_MACMON = str(whittle_paths.home() / "bin" / "macmon")
MACMON = (os.environ.get("MACMON") or (PINNED_MACMON if os.access(PINNED_MACMON, os.X_OK) else None)
          or shutil.which("macmon") or "macmon")


def have_macmon():
    return os.access(MACMON, os.X_OK) or shutil.which(MACMON) is not None


def macmon_version():
    """macmon's version ("0.8.2"), or "" without it: what its power fields mean moved between versions."""
    try:
        out = subprocess.run([MACMON, "--version"], capture_output=True, text=True).stdout.split()
    except OSError:
        return ""
    return out[-1] if out else ""


class Power:
    """macmon pipe sampler (W): each sample (time, CPU + GPU + ANE, gpu_power, GPU temp, GPU MHz, cpu_power, DRAM,
    DCS, system, DC in, SoC, display, battery %, battery charging, battery plugged, gpu_ram_power); see S_* below.
    The chip's power is summed from macmon's parts, not read from its all_power: macmon 0.8 makes all_power
    CPU + GPU + ANE, 0.12 makes it (and chip_power) the whole SoC. DRAM is ram_power alone: gpu_ram_power is,
    per macmon 0.12's docs, GPU SRAM (deprecated there, and 0 W on M5 chips), so it is kept apart, not counted
    as DRAM. sys_power (the Mac's system power sensor) is in macmon 0.8 and 0.12; dcs_power (the memory
    controller and fabric, which scales with memory traffic), dc_in_power (the DC power coming in from the
    adapter), chip_power (the whole SoC), display_power and the battery fields are 0.12's, None on 0.8.

    A sample is the mean power over (the previous sample's time, its own time]: macmon reads IOReport's energy
    counters once an interval and reports the difference. Its time is macmon's own timestamp (0.12; written
    as it reports), else this process's clock as it reads the line (0.8); the read time is kept as S_READ.

    While it runs, caffeinate -dims holds the display, disk and system awake (the display sleeping mid-run
    would move the system power), and it ends with this process."""

    def __init__(self, interval_ms=200):
        self.interval_s = interval_ms / 1e3
        self.p = subprocess.Popen([MACMON, "pipe", "-i", str(interval_ms)], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True)
        self.caffeinate = (subprocess.Popen(["caffeinate", "-dims", "-w", str(os.getpid())])
                           if shutil.which("caffeinate") else None)
        self.samples = []
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            try:
                self.samples.append(sample(json.loads(line), time.time()))
            except (ValueError, KeyError, TypeError):
                pass

    def window(self, t0, t1):
        """The samples stamped in [t0, t1]: for clocks and temperatures. Energy and mean power over a window
        come from span()."""
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        return s

    def span(self, t0, t1, wait_s=2.0):
        """The samples that cover any of [t0, t1] and the seconds of it each covers (see overlaps()), after
        waiting up to wait_s for the sample that covers t1 to arrive."""
        end = time.time() + wait_s
        while time.time() < end and not (self.samples and self.samples[-1][0] >= t1):
            time.sleep(0.02)
        return overlaps(list(self.samples), t0, t1, self.interval_s)

    def close(self):
        self.p.terminate()
        if self.caffeinate:
            self.caffeinate.terminate()


DRAM_FIELDS = "ram_power"  # what the DRAM figures sum (recorded with the machine; bench_csv labels by it)
S_READ = 16  # the sample's read time (this process's clock), beside its time (macmon's timestamp when it has one)


def stamp(ts):
    """macmon 0.12's ISO 8601 timestamp ("2026-11-30T14:41:14.384381+00:00") as seconds since the epoch, or None."""
    if not isinstance(ts, str):
        return None
    ts = re.sub(r"(\.\d{6})\d+", r"\1", ts.replace("Z", "+00:00"))  # fromisoformat takes microseconds at most
    try:
        return datetime.datetime.fromisoformat(ts).timestamp()
    except ValueError:
        return None


def sample(d, t_read):
    """One macmon pipe line (parsed) as a sample tuple (see Power), stamped with macmon's timestamp when it has
    one, else t_read."""
    chip = d["cpu_power"] + d["gpu_power"] + d.get("ane_power", 0.0)
    t = stamp(d.get("timestamp"))
    return (t_read if t is None else t, chip, d["gpu_power"], d["temp"]["gpu_temp_avg"], d["gpu_freq_mhz"],
            d["cpu_power"], d.get("ram_power", 0.0), d.get("dcs_power"), d.get("sys_power"), d.get("dc_in_power"),
            d.get("chip_power"), d.get("display_power"), d.get("battery_percent"), d.get("battery_charging"),
            d.get("battery_plugged"), d.get("gpu_ram_power"), t_read)


def overlaps(samples, t0, t1, interval_s=0.2):
    """(samples, seconds): each sample that covers part of [t0, t1], and how many seconds of it. A sample covers
    (the previous sample's time, its own time]; the first, interval_s before its time. A sample lost between
    two (a line that did not parse) leaves its interval to the next. The seconds sum to the window's length
    when samples cover all of it."""
    out, w, prev = [], [], None
    for x in sorted(samples, key=lambda x: x[0]):
        start = x[0] - interval_s if prev is None else prev
        prev = x[0]
        dt = min(x[0], t1) - max(start, t0)
        if dt > 0:
            out.append(x)
            w.append(dt)
    return out, w


def weighted_mean(values, weights):
    """The mean of values weighted by weights, skipping None values; None when nothing is left."""
    vw = [(v, w) for v, w in zip(values, weights) if isinstance(v, (int, float))]
    tot = sum(w for _, w in vw)
    return sum(v * w for v, w in vw) / tot if tot > 0 else None


def energy_j(samples, seconds, t0, t1, idle_w=None):
    """Joules on each basis of BASES over [t0, t1] from span()'s samples and seconds: each sample's power times
    the seconds of the window it covers. "j_<basis>" each, "j_<basis>_net" less idle_w[basis] (W) times the
    window's length; system and DC in only where battery() says they are valid, else "<basis>_not_valid".
    "s" is the window's length and "covered_s" how much of it the samples cover (short of s when macmon fell
    behind; the J are then over the covered part only)."""
    bat = battery(samples)
    out = {"s": t1 - t0, "covered_s": sum(seconds), "samples": len(samples), "battery_check": bat}
    ok = {"system": bat["system_valid"], "dc_in": bat["dc_in_valid"]}
    for k, f in BASES.items():
        vw = [(v, w) for v, w in zip(map(f, samples), seconds) if isinstance(v, (int, float))]
        if not vw:
            continue
        if not ok.get(k, True):
            out[k + "_not_valid"] = bat["why"]
            continue
        out["j_" + k] = sum(v * w for v, w in vw)
        if (idle_w or {}).get(k) is not None:
            out["j_" + k + "_net"] = out["j_" + k] - idle_w[k] * (t1 - t0)
    return out
def close_power(power):
    """Stop the sampler without letting a failure there lose a run's results: callers save after this."""
    try:
        if power:
            power.close()
    except Exception as e:  # noqa: BLE001
        log(f"closing macmon failed ({type(e).__name__}: {e}); going on")


S_BATT_PCT, S_BATT_CHARGING, S_BATT_PLUGGED = 12, 13, 14
EXTRA = (("dcs_w", 7), ("sys_w", 8), ("dc_in_w", 9), ("soc_w", 10), ("display_w", 11), ("gpu_ram_w", 15))


def extra_w(samples, weights=None):
    """Mean DCS, system, DC-in, SoC, display and GPU SRAM power (W) over samples (weighted by weights, span()'s
    seconds, when given); None for a field macmon did not report (all but sys_w and gpu_ram_w on macmon 0.8)."""
    out = {}
    for k, i in EXTRA:
        v = [x[i] if len(x) > i else None for x in samples]
        out[k] = weighted_mean(v, weights or [1.0] * len(v))
    return out


def pmset_battery():
    """(percent, charging) from pmset -g batt; (None, None) without a battery. "charged" and "AC attached; not
    charging" are not charging; "charging" and "finishing charge" are."""
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()
    line = next((x for x in out if "InternalBattery" in x), "")
    if not line:
        return None, None
    f = [x.strip() for x in line.split("\t")[-1].split(";")]
    pct = int(f[0].rstrip("%")) if f and f[0].rstrip("%").isdigit() else None
    state = f[1] if len(f) > 1 else ""
    return pct, state in ("charging", "finishing charge")


# sys_power and dc_in_power come from the SMC, which lags the load: macmon 0.12.1 reports sys_power one sample after
# dc_in_power, and at a change of load sys_power sometimes equals CPU + GPU + ANE + DRAM + DCS exactly (a stale
# SMC reading, it seems). Over a 1,024-token decode (10-40 s) neither matters; over a window shorter than this,
# both bases are left out as not valid.
SMC_MIN_S = 3.0


def battery(samples):
    """Whether the system (sys_power) and power-supply-input (dc_in_power) bases are valid over samples: power that
    goes into charging the battery shows in the supply's input (and may in the system's), so both need the battery
    not charging for the whole window; the supply's input also needs the charger plugged in throughout, straight
    into the Mac (a USB-C hub or dock between them has given a bogus dc_in_power). From macmon 0.12's per-sample
    battery fields; with macmon 0.8, from pmset at the window's end. A Mac without a battery is valid unless the
    window is shorter than SMC_MIN_S (the SMC's lag). Both are supporting data only: the headline bases are
    CPU + GPU and CPU + GPU + ANE + DRAM."""
    if samples and samples[-1][0] - samples[0][0] < SMC_MIN_S - 0.25:  # samples every 200 ms
        return {"battery": None, "system_valid": False, "dc_in_valid": False,
                "why": f"a window under {SMC_MIN_S:.0f} s (sys_power and dc_in_power lag the load)"}
    b = [x for x in samples if len(x) > S_BATT_PLUGGED and x[S_BATT_CHARGING] is not None]
    if b:
        pct = [x[S_BATT_PCT] for x in b if isinstance(x[S_BATT_PCT], (int, float))]
        charging = any(x[S_BATT_CHARGING] for x in b)
        plugged = all(x[S_BATT_PLUGGED] for x in b if x[S_BATT_PLUGGED] is not None)
        src = "macmon, every sample"
    else:
        p, c = pmset_battery()
        if p is None:
            return {"battery": None, "system_valid": True, "dc_in_valid": True, "why": None}
        pct, charging, plugged, src = [p], c, power_source().startswith("AC Power"), "pmset, at the window's end"
    out = {"battery": {"percent_min": min(pct) if pct else None, "percent_max": max(pct) if pct else None,
                       "charging": charging, "plugged": plugged, "from": src},
           "system_valid": not charging, "dc_in_valid": not charging and plugged}
    out["why"] = ("the battery was charging" if charging else None) or (None if plugged else "the adapter was unplugged")
    return out


def display_state():
    """The built-in display's brightness (0-1, IODisplayParameters through ioreg), or None when not readable."""
    try:
        out = subprocess.run(["ioreg", "-r", "-c", "AppleARMBacklight", "-d", "1"], capture_output=True,
                             text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {"brightness": None}
    i = out.find('"brightness"={')
    if i < 0:
        return {"brightness": None}
    kv = dict(x.split("=") for x in out[i + 14:out.index("}", i)].replace('"', "").split(",") if "=" in x)
    try:
        return {"brightness": round(int(kv["value"]) / int(kv["max"]), 3)}
    except (KeyError, ValueError, ZeroDivisionError):
        return {"brightness": None}


# each basis, per sample (see Power's tuple): None where macmon gave no reading
BASES = {"cpu_gpu": lambda x: x[5] + x[2],  # cpu_power + gpu_power: what powermetrics-based figures measure
         "chip": lambda x: x[1],  # + ane_power
         "with_dram": lambda x: x[1] + x[6],  # + ram_power
         "with_dram_dcs": lambda x: None if x[7] is None else x[1] + x[6] + x[7],  # + dcs_power (macmon 0.12)
         "system": lambda x: x[8],  # sys_power: the Mac's system power sensor
         "dc_in": lambda x: x[9]}  # dc_in_power: the DC power from the adapter (macmon 0.12)


def basis_w(samples, stat=statistics.mean, weights=None):
    """W on each basis of BASES over samples, stat (mean or median) of each sample's own sum, or with weights
    (span()'s seconds) the mean weighted by them; None for a basis macmon did not report."""
    out = {}
    for k, f in BASES.items():
        if weights is not None:
            out[k] = weighted_mean(list(map(f, samples)), weights)
            continue
        v = [y for y in map(f, samples) if isinstance(y, (int, float))]
        out[k] = stat(v) if v else None
    return out


def wider_bases(samples, rate, idle=None, weights=None):
    """J/token (W / rate) over samples on the wider bases: with_dram_dcs, system and dc_in (see BASES), each total
    and, with the idle window's W in idle, net; system and dc_in only where battery() says they are valid, with
    "<basis>_not_valid" giving the reason otherwise. idle: {"with_dram_w", "dcs_w", "sys_w", "dc_in_w"}.
    weights: span()'s seconds, for the mean over a window."""
    bat = battery(samples)
    out = {"battery_check": bat}
    if not samples or not rate:
        return out
    w, idle = basis_w(samples, weights=weights), idle or {}
    iw = {"with_dram_dcs": None if idle.get("dcs_w") is None or idle.get("with_dram_w") is None
          else idle["with_dram_w"] + idle["dcs_w"], "system": idle.get("sys_w"), "dc_in": idle.get("dc_in_w")}
    for key, ok in (("with_dram_dcs", True), ("system", bat["system_valid"]), ("dc_in", bat["dc_in_valid"])):
        if w[key] is None:
            continue
        if not ok:
            out[key + "_not_valid"] = bat["why"]
            continue
        out["j_" + key] = w[key] / rate
        if iw[key] is not None:
            out["j_" + key + "_net"] = (w[key] - iw[key]) / rate
    return out


def top_processes(n=5):
    """The processes using the most CPU now, as "name 12.3%": what to close when the Mac is busy."""
    p = subprocess.run(["ps", "-Aco", "pcpu=,comm=", "-r"], capture_output=True, text=True)
    top = []
    for line in p.stdout.splitlines():
        f = line.split(None, 1)
        if len(f) == 2 and f[1].strip() not in ("ps", "macmon"):
            top.append(f"{f[1].strip()} {f[0]}%")
        if len(top) == n:
            break
    return top


def idle(power):
    """Idle baseline (W): median CPU + GPU + ANE power over IDLE_S seconds with nothing running, and its spread. A
    baseline above IDLE_MAX_W (a passing background task) is measured again after IDLE_WAIT_S, up to
    IDLE_TRIES windows in all; the last is returned, and the caller flags it if it is still busy. A busy
    baseline carries the processes using the most CPU, so the tester can see what to close."""
    for i in range(IDLE_TRIES):
        t = time.time()
        time.sleep(IDLE_S)
        w = sorted(x[1] for x in power.window(t, time.time()))
        if not w:
            return {"w": float("nan"), "min": None, "max": None, "samples": 0}
        win = power.window(t, time.time())
        ram = [x[6] for x in win]
        base = {"w": statistics.median(w), "min": w[0], "max": w[-1], "samples": len(w), "tries": i + 1,
                "ram_w": statistics.median(ram) if ram else None,  # DRAM idle, for the with-DRAM net figures
                "with_dram_w": statistics.mean(x[1] + x[6] for x in win),
                "bases_w": basis_w(win),  # each basis's idle W, for nets of energy_j
                **{"idle_" + k: v for k, v in extra_w(win).items()}}
        if base["w"] > IDLE_MAX_W:
            base["top"] = top_processes()
            log(f"busy: the most CPU now: {', '.join(base['top'])}")
        if base["w"] <= IDLE_MAX_W or i == IDLE_TRIES - 1:
            return base
        log(f"idle {base['w']:.2f} W, above {IDLE_MAX_W:.0f} W: something else is running; measuring again in "
            f"{IDLE_WAIT_S} s")
        time.sleep(IDLE_WAIT_S)


def power_source():
    """pmset's power source, battery line and energy mode, e.g. "AC Power; 100%; charged; Automatic"."""
    out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.splitlines()
    src = out[0].split("'")[1] if out and "'" in out[0] else "?"
    batt = out[1].split("\t")[-1].split(" present")[0] if len(out) > 1 else "?"
    mode = energy_mode()
    return f"{src}; {batt}" + (f"; {mode}" if mode else "")


def energy_mode():
    """System Settings > Battery's energy mode for the current power source: "Automatic", "Low Power Mode" or
    "High Power Mode". A Mac that offers High Power Mode (some with a Pro or Max chip) has pmset's three-way
    powermode (0, 1, 2); the others have lowpowermode alone. "" when pmset says
    neither. The mode sets the GPU's clock, so it moves both speed and energy per token."""
    keys = {}
    for line in subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout.splitlines():
        f = line.split()
        if len(f) == 2 and f[0] in ("powermode", "lowpowermode"):
            keys[f[0]] = f[1]
    if "powermode" in keys:
        return {"0": "Automatic", "1": "Low Power Mode", "2": "High Power Mode"}.get(keys["powermode"], "")
    if "lowpowermode" in keys:
        return "Low Power Mode" if keys["lowpowermode"] == "1" else "Automatic"
    return ""


def energy(arm, power, N=1024):
    """mWh per generated token over an N-token decode at depth 0 (sustained run), total and net of
    an idle baseline taken just before it."""
    cool()
    base = idle(power)
    idle_w = base["w"]
    rate = tps(arm, 0, N)
    t1 = time.time()
    # the decode is the last N/rate seconds of the run; the rest is model load and warm-up. Each sample weighs
    # the part of the decode it covers (span)
    dec, sec = power.span(t1 - N / rate, t1)
    bw = basis_w(dec, weights=sec)
    w = bw["chip"] if bw["chip"] is not None else float("nan")
    ram = float("nan") if bw["with_dram"] is None or bw["chip"] is None else bw["with_dram"] - bw["chip"]
    ex = extra_w(dec, sec)
    # the wider bases, in mWh like the rest of this record; system and DC in only with the battery not charging
    idle_x = {k[len("idle_"):]: v for k, v in base.items() if k.startswith("idle_")}
    wider = {}
    for k, v in wider_bases(dec, rate, {**idle_x, "with_dram_w": base.get("with_dram_w")}, sec).items():
        if k.startswith("j_"):  # J/token -> mWh/token, as the rest of this record
            wider["mwh_per_tok_" + k[2:]] = v / 3.6
        else:
            wider[k] = v
    return {"tps": rate, "all_w": w, "idle_w": idle_w, "idle": base, "net_w": w - idle_w, "ram_w": ram, **ex, **wider,
            "mwh_per_tok_with_dram": (w + ram) / rate / 3.6,
            "mwh_per_tok_total": w / rate / 3.6, "mwh_per_tok_net": (w - idle_w) / rate / 3.6,
            "mwh_per_tok": (w - idle_w) / rate / 3.6,  # = net; the key earlier result files use
            "power_source": power_source(), "display": display_state(),
            "gpu_w": weighted_mean([x[2] for x in dec], sec),
            "cpu_w": weighted_mean([x[5] for x in dec], sec),
            "gpu_mhz": weighted_mean([x[4] for x in dec], sec),
            "gpu_temp_c": gpu_temp(dec), "samples": len(dec)}


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="results/bench_std")
    ap.add_argument("--quick", action="store_true", help="one round, no 64k, no 16k/32k TTFT")
    ap.add_argument("--skip", default="", help="comma list of sections to skip: idle,basic,mlperf,qcom,depth,energy")
    a = ap.parse_args()
    arms = [parse_arm(s) for s in a.arm]
    skip = set(filter(None, a.skip.split(",")))
    rounds = 1 if a.quick else a.rounds
    depths = DEPTHS[:-1] if a.quick else DEPTHS
    ttft_p = TTFT_P[:4] if a.quick else TTFT_P
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"machine": {"chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
                       "mem_gb": int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30,
                       "os": platform.mac_ver()[0], "power": power_source(), "macmon": macmon_version(),
                       "dram_fields": DRAM_FIELDS, "display": display_state()},
           "arms": arms, "rounds": []}

    def save():
        res["meta"] = META
        (out / "bench_std.json").write_text(json.dumps(res, indent=1))

    global POWER
    power = POWER = Power()
    log(f"power: {res['machine']['power']}")

    for r in range(rounds):
        rr = {}
        res["rounds"].append(rr)
        for arm in (arms if r % 2 == 0 else arms[::-1]):  # alternate order each round
            n = arm["name"]
            x = rr.setdefault(n, {})

            def kept(label, fn):
                """fn(), or None with the failure recorded (a GPU out of memory at a long context, say), so
                one failed measurement doesn't stop the rest."""
                try:
                    return fn()
                except RuntimeError as e:
                    msg = str(e)
                    why = "GPU out of memory" if "OutOfMemory" in msg or "out of memory" in msg.lower() else \
                        (msg.strip().splitlines() or ["failed"])[-1][-300:]
                    x.setdefault("failed", {})[label] = why
                    log(f"[r{r}] {n}: {label}: {why}; going on")
                    return None

            if "idle" not in skip and r == 0:
                # the speed numbers need an idle Mac too: something else on the GPU or CPU slows them down
                cool()
                x["idle"] = idle(power)
                x["busy"] = x["idle"]["w"] > IDLE_MAX_W
                if x["busy"]:
                    log(f"[r{r}] {n}: idle {x['idle']['w']:.2f} W, above {IDLE_MAX_W:.0f} W: something else is "
                        f"running; measuring anyway, flagged BUSY")
            if "basic" not in skip:
                x["tg128"] = tps(arm, 0, 128)
                x["peak_bytes"] = {"0": PEAK.get("decode:0:128")}
                x["pp512"] = 512 / ttft(arm, 512)
                log(f"[r{r}] {n}: tg128 {x['tg128']:.1f}  pp512 {x['pp512']:.0f}")
            if "mlperf" not in skip:
                x["mlperf"] = {}
                for cat, isl, osl in MLPERF:
                    t = ttft(arm, isl)
                    v = tps(arm, isl, osl)
                    x["mlperf"][cat] = {"isl": isl, "osl": osl, "ttft_s": t, "tps": v}
                    log(f"[r{r}] {n}: {cat} {isl}/{osl}: ttft {t:.3f}s tps {v:.1f}")
                save()
            if "qcom" not in skip:
                x["ttft_s"] = {}
                for p in ttft_p:
                    s = kept(f"ttft {p}", lambda p=p: ttft(arm, p))
                    if s is not None:
                        x["ttft_s"][p] = s
                if 4096 in x["ttft_s"]:
                    x["prefill_4096"] = 4096 / x["ttft_s"][4096]
                log(f"[r{r}] {n}: ttft " + ", ".join(f"{p}:{s:.3f}s" for p, s in x["ttft_s"].items()))
                save()
            if "depth" not in skip:
                x["decode_at_depth"] = {}
                for d in depths:
                    v = kept(f"decode d{d}", lambda d=d: tps(arm, d, 128))
                    if v is None:
                        save()
                        continue
                    x["decode_at_depth"][d] = v
                    x.setdefault("peak_bytes", {})[str(d)] = PEAK.get(f"decode:{d}:128")
                    log(f"[r{r}] {n}: decode d{d} {x['decode_at_depth'][d]:.1f}")
                    save()
            if "energy" not in skip and r == 0:
                e = x["energy"] = energy(arm, power)
                temp = "no temperature" if e["gpu_temp_c"] is None else f"{e['gpu_temp_c']:.0f} C"
                log(f"[r{r}] {n}: energy {e['tps']:.1f} tok/s, {e['all_w']:.2f} W total, idle {e['idle_w']:.2f} W "
                    f"({e['idle']['min']:.2f}-{e['idle']['max']:.2f}), {e['mwh_per_tok_total'] * 3.6:.3f} J/tok total, "
                    f"{e['mwh_per_tok_net'] * 3.6:.3f} net; GPU {e['gpu_mhz']:.0f} MHz {temp}; "
                    f"{e['power_source']}")
            save()
    save()
    close_power(power)
    log(f"wrote {out / 'bench_std.json'}")


if __name__ == "__main__":
    main()
