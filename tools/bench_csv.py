#!/usr/bin/env python3
"""Turn a bench's results into CSV files, one per measure, with one row per number.

    python3 tools/bench_csv.py device_bench_<Mac>_<date>/    [--by "Your Name"]
    python3 tools/bench_csv.py ios_bench_<iPhone>_<date>/    [--by "Your Name"]
    python3 tools/bench_csv.py mlx_bench_<Mac>_<date>/       [--by "Your Name"]

tools/device_bench/tg_device_bench.py, ios/ios_bench.py and tools/mlx_bench/mlx_bench.py call this at the end of
a run; run it by hand to
redo the CSVs of an older results folder. It writes <folder>/csv/:

- throughput.csv  tok/s: decode (tg128, at a depth, served chat) and prefill (pp512)
- ttft.csv        time to first token, ms, by prompt length
- energy.csv      J per generated token (the results table's unit; its charts show tokens per joule)
- memory.csv      GB: the model file, which the GPU maps and reads in place, and the process's peak beyond it
- device.csv      the machine: one row with its spec, the engine, the model file and the parity result

Every row carries where it came from (`source`, with the device's spec in words), its date (`at`) and who
ran it (`by`), so rows from different people and machines can sit in one table. Rows with the same
device, setting and model as an earlier row are a newer reading of the same thing. Runs that were smoke
checks, or on battery (Mac), give no rows: their numbers are only a check. A results folder that several runs
added to keeps each measurement whose own run was on mains.
"""

import argparse
import getpass
import csv
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

MODEL_ID = "whittle-ternary-9b"
# A GGUF's model, from its general.name: the model column of its rows. Anything else needs its ID given.
GGUF_MODEL_IDS = ((r"^whittle\b", "whittle-ternary-9b"), (r"^qwen3\.?5-9b$", "qwen35-9b"),
                  (r"^ternary-bonsai-2-9b$", "bonsai2-ternary-9b"))
# general.file_type: llama.cpp's llama_ftype (whittle-llama.cpp adds WTG2_0 = 96, named WTG before 29 Nov 2026), and PrismML's fork's own numbers
GGUF_FTYPE = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
              26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
              37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3", 96: "WTG2_0",
              141: "PQ2_0", 143: "PTQ1_0"}


def gguf_meta(path):
    """A GGUF's general.name and general.file_type, read from its header ({} if it isn't a GGUF)."""
    want, out = ("general.name", "general.file_type"), {}
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return {}
        u32 = lambda: struct.unpack("<I", f.read(4))[0]  # noqa: E731
        u64 = lambda: struct.unpack("<Q", f.read(8))[0]  # noqa: E731
        u32(), u64()
        for _ in range(u64()):
            key = f.read(u64()).decode("utf-8", "replace")
            t = u32()
            if t == 8:
                v = f.read(u64()).decode("utf-8", "replace")
            elif t == 9:  # an array: skipped
                et, n = u32(), u64()
                for _ in range(n) if et == 8 else ():
                    f.seek(u64(), 1)
                if et != 8:
                    f.seek(size[et] * n, 1)
                v = None
            else:
                v = struct.unpack(fmt[t], f.read(size[t]))[0]
            if key in want:
                out[key.split(".")[1]] = v
                if len(out) == len(want):
                    break
    if "file_type" in out:
        out["quant"] = GGUF_FTYPE.get(out["file_type"], f"file type {out['file_type']}")
    return out


def gguf_model_id(name):
    """The model column for a GGUF's general.name, or None when it isn't a model we know."""
    for pat, mid in GGUF_MODEL_IDS:
        if re.search(pat, (name or "").strip(), re.I):
            return mid
    return None


def gguf_label(ll):
    """(model, quant) of a run's GGUF, from what the run recorded; a run from before it did is taken to be
    Whittle's GGUF, as those runs were."""
    quant = ll.get("quant")
    if not quant:  # older runs: the file name's quant, else Whittle's own type
        m = re.search(r"(?i)(?:^|[-_.])(BF16|F16|F32|Q\d_K_[SML]|Q\d_K|Q\d_\d|IQ\d_\w+|P?T?Q\d_\d|WTG2_0|WTG)(?=[-_.]|$)",
                      Path(ll.get("file", "")).stem)
        quant = m.group(1).upper() if m else "WTG2_0"
    quant = "WTG2_0" if quant == "WTG" else quant  # the type's name before 29 Nov 2026
    return ll.get("model_id") or (MODEL_ID if quant == "WTG2_0" else None), quant
COLS = {
    "throughput": "device,phase,setting,model,decoding,sampler,engine,basis,value,source,at,by",
    "ttft": "device,prompt,model,setting,engine,value,source,at,by",
    "energy": "device,setting,model,decoding,sampler,engine,basis,value,source,at,by",
    "memory": "device,context,model,part,engine,value,source,at,by",
    "device": "device,kind,chip,model_id,cpu_cores,gpu,gpu_cores,metal,mem_gb,gpu_budget_gb,os,os_build,"
              "power,low_power,engine,model_file,model_sha256,model_gb,parity,date,by",
}
DEPTH_NAME = {"0": "New chat", "4096": "4k", "16384": "16k", "32768": "32k", "65536": "64k"}
SERVED_SET = "served, 4 prompts x 3 samplers"
IDLE_MAX_W = 2.0  # as tg_device_bench.py: above this before an energy run, the Mac was busy


def drafts(k):
    return f"MTP {k} draft{'s' if k > 1 else ''}"


def cpu_cores(s):
    """system_profiler's "proc 10:4:6:0" (total, performance, efficiency) as "10 (4P + 6E)"."""
    if not s or not s.startswith("proc "):
        return s
    n = s[5:].split(":")
    return f"{n[0]} ({n[1]}P + {n[2]}E)" if len(n) >= 3 else n[0]


def default_by():
    """Who ran it: git config user.name, else the Mac account's full name, else the login name."""
    for cmd in (["git", "config", "user.name"], ["id", "-F"]):
        try:
            name = subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        except OSError:
            name = ""
        if name:
            return name
    return getpass.getuser()


def model_gb(res, folder):
    if res["model"].get("bytes"):
        return res["model"]["bytes"] / 1e9
    f = (res.get("files") or {}).get("whittle")
    if f:
        return f["gb"]
    for p in (folder / res["model"]["file"], Path.home() / "whittle-bench/models" / res["model"]["file"]):
        if p.exists():
            return p.stat().st_size / 1e9
    return None


# ------------------------------------------------------------------ Mac (tg_device_bench.py)


def chip_text(m):
    """What a Mac result's all_w is. The tools have summed macmon's cpu_power + gpu_power + ane_power since they
    began recording its version (machine.macmon); before that, all_w was macmon's all_power, which is CPU + GPU +
    ANE on macmon 0.8 and the whole SoC, DRAM included, on 0.12."""
    v = (m or {}).get("macmon")
    if v:
        return f"CPU + GPU + ANE (macmon {v} cpu_power + gpu_power + ane_power)"
    return "macmon all_power, version not recorded (CPU + GPU + ANE on macmon 0.8; the whole SoC on macmon 0.12)"


def dram_text(m):
    """DRAM as the run summed it: ram_power alone since the tools record machine.dram_fields; before, ram_power +
    gpu_ram_power (the latter GPU SRAM per macmon 0.12's docs, and 0 W on M5 chips)."""
    f = (m or {}).get("dram_fields")
    return f"DRAM ({f})" if f else "DRAM (ram_power + gpu_ram_power; the latter is GPU SRAM per macmon 0.12, 0 W on M5)"


def pw_lines(runs):
    """Every pmset power line a results folder's runs recorded, at their start and end."""
    return [x for r in runs for x in (r.get("power"), r.get("power_after"))]


def charging_seen(powers):
    """Whether any pmset power line ("AC Power; 100%; charged; Automatic") says the battery was charging."""
    return any(re.search(r"; (charging|finishing charge)(;|$)", p or "") for p in powers)


def wider_ok(x, powers):
    """A system or DC-in figure counts only with the battery not charging. Results that check it per window
    (battery_check, on the record or its reps) leave an invalid figure out themselves; for older ones, every
    pmset line of the runs must say it was not charging."""
    checked = "battery_check" in x or any("battery_check" in r for r in x.get("reps") or [])
    return checked or not charging_seen(powers)


def wider_text(m, basis, x=None):
    """The source text of a wider basis, by the run's macmon version, without claiming wall power."""
    v = (m or {}).get("macmon") or "0.12"
    b = ((x or {}).get("display") or (m or {}).get("display") or {}).get("brightness")
    disp = f"display on at {b:.0%} brightness" if b is not None else "display on, brightness not recorded"
    return {"dram_dcs": f"CPU + GPU + ANE + {dram_text(m)} + DCS (macmon {v} dcs_power: the memory controller and "
                        f"fabric)",
            "system": f"macmon {v} sys_power: the Mac's own system power sensor, {disp}, battery not charging; "
                      f"measured inside the Mac, so not wall power (the power adapter's losses are left out)",
            "dc_in": f"macmon {v} dc_in_power: the DC power the Mac draws from its power adapter, battery not "
                     f"charging, {disp}; not wall (AC) power: the adapter's own conversion losses are left out"}[basis]


def mac_rows(res, by, folder, model_id=MODEL_ID):
    m, eng, at = res["machine"], res["engine"], res["date"]
    dev = m["device"]
    spec = f"{m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB, macOS {m['os']}"
    pv = res.get("parity_verdict") or {}
    par = f"; parity {pv['result']}" if pv.get("result") else ""
    rows = {k: [] for k in COLS}
    # the power state shown: the latest run on mains, which the kept measurements come from
    power = next((r["power"] for r in reversed(res.get("runs") or []) if r["power"].startswith("AC Power")
                  and not r.get("smoke")), m["power"])
    where = f"on the {dev} ({spec}), on mains ({power})"

    def base():
        return {"device": dev, "model": model_id, "at": at, "by": by}

    # results from before the run log: the machine's power state at the start and the end
    runs = res.get("runs") or [{"power": m["power"], "power_after": res.get("power_after", "AC Power")}]

    def ok(r):
        return (r["power"].startswith("AC Power") and r.get("power_after", "AC Power").startswith("AC Power")
                and not r.get("smoke") and not r.get("low_power"))

    def clean_for(when):
        """A measurement counts if the run that made it was on mains and not a smoke check; one with no run
        time (served arms from before they recorded theirs) only if every run in the folder was."""
        mine = [r for r in runs if when and r.get("when") == when]
        return all(ok(r) for r in (mine or runs))

    used = set()
    b = res.get("bench") or {}
    if b.get("arms"):
        src0 = (f"tools/device_bench/tg_device_bench.py (tg_bench_std.py, whittle-engine {eng}) {where}, one round, "
                f"GPU below 50 C before every measurement; greedy, random-token prompts{par}")
        for name, (_fam, _p, _kind, suf, engine, ttft_set) in b["meta"].items():
            x = b["arms"].get(name)
            when = (b.get("when") or {}).get(name)
            if not x or not clean_for(when):
                continue
            used.add(when)
            # a busy Mac at the arm's start: its speed numbers are out, its energy run (own idle check) may stay
            busy = x.get("busy")
            src = f"{src0}: {name}" + (f" (run {b['when'][name]})" if (b.get("when") or {}).get(name) else "")
            df = (res.get("files") or {}).get("whittle_dense") if name == "whittle_dense" else None
            if df:  # the WTG1_0 file (dense): which one, and whether it decoded the model's tokens
                dp = (res.get("dense_parity") or {}).get("result")
                src += f", {df['file']} (sha256 {df.get('sha256', '')[:12]})" + (f", parity against the model {dp}" if dp else "")
            t = rows["throughput"] if not busy else []
            if "tg128" in x:
                t.append({**base(), "phase": "decode", "setting": "tg128" + suf, "decoding": "plain", "sampler": "",
                          "engine": engine, "basis": "", "value": x["tg128"], "source": src + ", tg128"})
            if "pp512" in x:
                t.append({**base(), "phase": "prefill", "setting": "pp512" + suf, "decoding": "", "sampler": "",
                          "engine": engine, "basis": "", "value": x["pp512"], "source": src + ", pp512"})
            for d, v in (x.get("decode_at_depth") or {}).items():
                t.append({**base(), "phase": "decode", "setting": DEPTH_NAME.get(str(d), str(d)) + suf, "decoding": "plain",
                          "sampler": "", "engine": engine, "basis": "", "value": v,
                          "source": src + f", decode tok/s over 128 steps at depth {d}"})
            for p, s in (x.get("ttft_s") or {}).items() if not busy else ():
                rows["ttft"].append({**base(), "prompt": p, "setting": ttft_set, "engine": engine, "value": s * 1000,
                                     "source": src + f", time to first token, {int(p):,}-token prompt"})
            en = x.get("energy")
            if en and en["idle_w"] <= IDLE_MAX_W:
                rows["energy"].append({**base(), "setting": "New chat, 1,024-token decode" + suf, "decoding": "plain",
                                       "sampler": "", "engine": engine, "basis": "", "value": en["mwh_per_tok_total"] * 3.6,
                                       "source": src + f", {chip_text(m)} {en['all_w']:.2f} W (DRAM, "
                                                       f"which macmon reports apart, not included"
                                                       + (f": {en['ram_w']:.2f} W more" if en.get("ram_w") is not None else "")
                                                       + f"; not wall power; no idle subtracted, idle {en['idle_w']:.2f} W) over "
                                                       f"{en['tps']:.1f} tok/s, GPU {en['gpu_mhz']:.0f} MHz"})
                if en.get("ram_w") is not None and en.get("mwh_per_tok_with_dram") is not None:  # the headline basis
                    rows["energy"].append({**base(), "setting": "New chat, 1,024-token decode" + suf + ", with DRAM",
                                           "decoding": "plain", "sampler": "", "engine": engine, "basis": "",
                                           "value": en["mwh_per_tok_with_dram"] * 3.6,
                                           "source": src + f", {chip_text(m)} {en['all_w']:.2f} W plus "
                                                           f"{dram_text(m)} {en['ram_w']:.2f} W; not wall "
                                                           f"power; no idle subtracted, idle {en['idle_w']:.2f} W) over "
                                                           f"{en['tps']:.1f} tok/s, GPU {en['gpu_mhz']:.0f} MHz"})
                for sfx, key, basis in ((", with DRAM and DCS", "mwh_per_tok_with_dram_dcs", "dram_dcs"),
                                        (", system power", "mwh_per_tok_system", "system"),
                                        (", power adapter DC input", "mwh_per_tok_dc_in", "dc_in")):
                    if en.get(key) is None or (basis != "dram_dcs" and not wider_ok(en, pw_lines(runs))):
                        continue
                    rows["energy"].append({**base(), "setting": "New chat, 1,024-token decode" + suf + sfx,
                                           "decoding": "plain", "sampler": "", "engine": engine, "basis": "",
                                           "value": en[key] * 3.6,
                                           "source": src + f", {wider_text(m, basis, en)}; no idle subtracted, "
                                                           f"over {en['tps']:.1f} tok/s"})
            if name == "whittle" and not busy:
                gb = model_gb(res, folder)
                peak = x.get("peak_bytes") or {}
                for ctx, d in (("New chat", "0"), ("4k", "4096")):
                    mb = {"device": dev, "context": ctx, "model": model_id, "engine": engine, "at": at, "by": by}
                    if gb:
                        rows["memory"].append({**mb, "part": "file", "value": gb,
                                               "source": f"{res['model']['file']}, {gb * 1e9:,.0f} bytes, mapped and read "
                                                         f"in place by the GPU, {where}"})
                    if peak.get(d):
                        rows["memory"].append({**mb, "part": "process", "value": peak[d] / 1e9,
                                               "source": f"{src}, tg_cli --time decode:{d}:128 (context {int(d) + 144:,} "
                                                         f"tokens), /usr/bin/time -l peak memory footprint {peak[d]:,} "
                                                         f"bytes: KV cache, DeltaNet state and buffers; the mapped "
                                                         f"file's pages are not counted"})
    for name, a in (res.get("served") or {}).items():
        if a.get("busy") or a.get("skipped") or not clean_for(a.get("when")):
            continue
        used.add(a.get("when"))
        k = a["mtp"]
        lk = a.get("lookup")  # [M, K] for a prompt-lookup arm (tg_device_bench.py --lookup)
        lk_text = (f"lookup {lk[0]}" + (f", drafts up to {lk[1]}" if lk[1] else "")) if lk else ""
        setting = SERVED_SET + (f", {drafts(k)}" if k else "") + ((" + " if k else ", ") + lk_text if lk else "")
        src = (f"tools/device_bench/tg_device_bench.py {where}: tg_server (OpenAI-compatible), streamed chat requests, "
               f"4 prompts x greedy/T 0.6/T 1.0, 512 output tokens with end of sequence ignored, decode = (tokens - 1) "
               f"over first to last token, mean of {len(a['runs'])}; {name}"
               + (f", {a['accepted']} drafts accepted" if k or lk else "")
               + (f" (prompt lookup's {a['lookup_accepted']})" if a.get("lookup_accepted") else "") + par)
        dec = "speculative" if k or lk else "plain"
        engine = a.get("engine") or (f"Whittle tg_server, Metal, whittle-engine {eng}" + (f", {drafts(k)}" if k else "")
                                     + (f", prompt {lk_text}" if lk else ""))
        rows["throughput"].append({**base(), "phase": "decode", "setting": setting, "decoding": dec, "sampler": "",
                                   "engine": engine, "basis": "", "value": a["tps"], "source": src})
        if "mwh_per_tok" in a:
            rows["energy"].append({**base(), "setting": setting, "decoding": dec, "sampler": "", "engine": engine,
                                   "basis": "", "value": a["mwh_per_tok"] * 3.6,
                                   "source": src + f"; {chip_text(m)} {a['all_w']:.2f} W over each reply's decode"})
    set_name = {"copy_heavy": "copy-heavy", "everyday": "everyday", "agentic": "coding-agent"}
    for name, a in (res.get("workloads") or {}).items():
        if a.get("busy") or a.get("skipped") or not clean_for(a.get("when")):
            continue
        used.add(a.get("when"))
        k, lk = a["mtp"], a.get("lookup")
        lk_text = (f"lookup {lk[0]}" + (f", drafts up to {lk[1]}" if lk[1] else "")) if lk else ""
        suffix = (f", {drafts(k)}" if k else "") + ((" + " if k else ", ") + lk_text if lk else "")
        dec = "speculative" if k or lk else "plain"
        runner, timings = a.get("timed_by") or ("tg_server", "the server's timings")  # tg_device_bench.py --backend
        for sname, x in (a.get("sets") or {}).items():
            src = (f"tools/device_bench/tg_device_bench.py {where}: {runner}, the {x['prompts']} {set_name[sname]} "
                   f"prompts of tools/device_bench/workloads.json, each through the chat template with thinking off, "
                   f"greedy, {x['tokens'] // max(x['prompts'], 1)} tokens with end of sequence ignored; the set's pooled "
                   f"tokens ({x['tokens']}) over its pooled decode seconds ({x['decode_s']:.2f} s, {timings}); "
                   f"{name}" + (f", {x['accepted']} of {x['drafts']} drafts accepted" if x["drafts"] else "") + par)
            rows["throughput"].append({**base(), "phase": "decode", "setting": f"our {set_name[sname]} prompts{suffix}",
                                       "decoding": dec, "sampler": "greedy", "engine": a["engine"], "basis": "",
                                       "value": x["tps"], "source": src})
    for name, a in (res.get("request") or {}).items():
        if a.get("busy") or a.get("skipped") or not clean_for(a.get("when")) or "j_cpu_gpu" not in a:
            continue
        used.add(a.get("when"))
        k = a["mtp"]
        dec = "speculative" if k else "plain"
        setting = f"{a['prompt_tokens']}-token prompt, {a['tokens']}-token decode" + (f", {drafts(k)}" if k else "")
        src = (f"tools/device_bench/tg_device_bench.py {where}: tg_server /v1/completions, a {a['prompt_tokens']}-token "
               f"prompt and {a['tokens']} generated tokens (end of sequence ignored, greedy), the model warm; energy over "
               f"the whole request from macmon, median of {len(a['reps'])} requests at {a['tps']:.1f} tok/s; {name}" + par)
        for basis, key, net, what in (("CPU and GPU only", "j_cpu_gpu", "j_cpu_gpu_net", "macmon cpu_power + gpu_power"),
                                      ("with DRAM", "j_dram", "j_dram_net", f"CPU + GPU + ANE + {dram_text(m)}"),
                                      ("with DRAM and DCS", "j_dram_dcs", "j_dram_dcs_net", wider_text(m, "dram_dcs")),
                                      ("system power", "j_system", "j_system_net", wider_text(m, "system")),
                                      ("power adapter DC input", "j_dc_in", "j_dc_in_net", wider_text(m, "dc_in"))):
            if key not in a or (key in ("j_system", "j_dc_in") and not wider_ok(a, pw_lines(runs))):
                continue
            rows["energy"].append({**base(), "setting": f"{setting}, {basis}", "decoding": dec,
                                   "sampler": "greedy", "engine": a["engine"], "basis": "",
                                   "value": a[key], "source": src + f"; {what}, no idle subtracted"
                                   + (f" (net of idle: {a[net]:.3f} J)" if net in a else "")})
    rows["device"].append({"device": dev, "kind": "mac", "chip": m["chip"], "model_id": m.get("model_id"),
                           "cpu_cores": cpu_cores(m.get("cpu_cores")), "gpu": m["chip"] + " GPU",
                           "gpu_cores": m.get("gpu_cores"), "metal": (m.get("metal") or "").replace("spdisplays_metal", "Metal "), "mem_gb": m.get("mem_gb"), "gpu_budget_gb": m.get("gpu_budget_gb"),
                           "os": m.get("os"), "os_build": m.get("os_build", ""), "power": power if used else m.get("power"),
                           "low_power": m.get("low_power", ""), "engine": f"whittle-engine {eng}", "model_file": res["model"]["file"],
                           "model_sha256": res["model"]["sha256"], "model_gb": model_gb(res, folder),
                           "parity": pv.get("result", ""), "date": at, "by": by})
    # High Power Mode in the setting, not only the source: a table keyed on device, setting and engine
    # keeps a High Power run's rows apart from the same Mac's Automatic ones (Low Power runs are left out)
    if "High Power Mode" in power:
        for k, rs in rows.items():
            for r in rs:
                if "setting" in r and k != "device":
                    r["setting"] += ", High Power Mode"
    return rows, bool(used)


# ------------------------------------------------------------------ iPhone (ios_bench.py)


def job_footprint(folder, label):
    """The app's footprint for a job, from its jobs/NNN_<label>.info.json (results folders from before the bench
    kept it), or None."""
    for p in sorted(Path(folder).glob(f"jobs/*_{label}.info.json"), reverse=True):
        if not re.fullmatch(rf"\d+_{label}\.info\.json", p.name):  # not llama_<label>
            continue
        try:
            fp = json.loads(p.read_text()).get("footprint")
        except (OSError, ValueError):
            continue
        if fp and fp.get("peak"):
            return fp
    return None


def ios_rows(res, by, folder, model_id=MODEL_ID, gguf_model_id=None):
    ph, eng, at = res["phone"], res["engine"], res["date"]
    dev = ph["device"] or "iPhone"
    gb = lambda v: v / 2**30  # noqa: E731
    spec = (f"{ph['gpu'].replace(' GPU', '')}, {ph['ram'] / 1e9:.0f} GB, iOS {ph['os']}, "
            f"GPU budget {gb(ph['gpu_budget']):.1f} GB")
    env = res.get("env") or {}
    envs = ";".join(f"{k}={v}" for k, v in env.items())
    suf = f", {envs}" if envs else ""
    engine = f"Whittle tg_cli in the WhittleBench app, Metal, whittle-engine {eng}" + (f", {envs}" if envs else ", f16 KV cache")
    engine_q8 = f"Whittle tg_cli in the WhittleBench app, Metal, whittle-engine {eng}, q8 KV cache (WHITTLE_KV=q8)"
    nominal = res.get("settle", "nominal") == "nominal"
    where = (f"ios/ios_bench.py (whittle-engine {eng}) on the {dev} ({spec}), WhittleBench app driven from the Mac, "
             + ("each timed job started at thermal state nominal" if nominal else f"--settle {res.get('settle')}"))
    pv = res.get("parity_verdict") or {}
    par = f"; parity {pv['result']}" if pv.get("result") else ""
    rows = {k: [] for k in COLS}

    def base():
        return {"device": dev, "model": model_id, "at": at, "by": by}

    def th(x):
        return f", thermal {' -> '.join(x['thermal'])}" if x.get("thermal") else ""

    b = res.get("bench") or {}
    t = rows["throughput"]
    if "tg128" in b:
        t.append({**base(), "phase": "decode", "setting": "tg128" + suf, "decoding": "plain", "sampler": "", "engine": engine,
                  "basis": "", "value": b["tg128"]["tps"], "source": f"{where}: tg_cli --time decode:0:128{th(b['tg128'])}{par}"})
    if "pp512" in b:
        t.append({**base(), "phase": "prefill", "setting": "pp512" + suf, "decoding": "", "sampler": "", "engine": engine,
                  "basis": "", "value": b["pp512"]["tps"], "source": f"{where}: tg_cli --time prompt:512{th(b['pp512'])}{par}"})
    for k in sorted((k for k in b if k.startswith("depth")), key=lambda k: (int(k[5:].split("_")[0]), k)):
        d = int(k[5:].split("_")[0])  # 4k; 16k and 32k with --full; "_q8" with the 8-bit KV cache
        q8 = b[k].get("kv") == "q8" and not envs
        t.append({**base(), "phase": "decode", "setting": DEPTH_NAME.get(str(d), str(d)) + (", 8-bit KV cache" if q8 else suf),
                  "decoding": "plain", "sampler": "", "engine": engine_q8 if q8 else engine, "basis": "",
                  "value": b[k]["tps"], "source": f"{where}: tg_cli --time decode:{d}:128" + (" (WHITTLE_KV=q8)" if q8 else "")
                  + f"{th(b[k])}{par}"})
    for k, x in b.items():
        if k.startswith("ttft"):
            p = int(k[4:])
            rows["ttft"].append({**base(), "prompt": p, "setting": envs, "engine": engine, "value": x["s"] * 1000,
                                 "source": f"{where}: tg_cli --time prompt:{p}{th(x)}{par}"})
    g = res.get("gen") or {}
    for key, a in g.items():
        k = int(key[3:])
        samplers = sorted({r["sampler"] for r in a["runs"]})
        prompts = sorted({r["prompt"] for r in a["runs"]})
        setting = (f"chat, {len(prompts)} prompts x {len(samplers)} sampler{'s' if len(samplers) > 1 else ''}"
                   + (f", {drafts(k)}" if k else "") + suf)
        dec = "speculative" if k else "plain"
        hot = sum(r["thermal"][0] != "nominal" for r in a["runs"])
        eng_g = engine_q8 if a.get("kv") == "q8" and not envs else engine  # gen runs with the default 8-bit cache
        t.append({**base(), "phase": "decode", "setting": setting, "decoding": dec,
                  "sampler": "greedy" if samplers == ["greedy"] else "", "engine": eng_g + (f", {drafts(k)}" if k else ""),
                  "basis": "", "value": a["tps_weighted"],
                  "source": f"{where}: tg_cli --chat, {', '.join(prompts)} x {'/'.join(samplers)}, up to 512 new tokens, "
                            f"tokens over decode seconds summed over {len(a['runs'])} runs"
                            + (f", {a['accepted']} drafts accepted" if k else "")
                            + (f", {hot} run(s) started above nominal" if hot else "") + par})
    set_name = {"copy_heavy": "copy-heavy", "everyday": "everyday", "agentic": "coding-agent"}
    for key, sets in (res.get("workloads") or {}).items():
        m = re.fullmatch(r"mtp(\d+)(?:\+lookup(\d+))?", key)  # mtpK, or mtpK+lookupM (ios_bench.py --workload-arms)
        k, look = int(m.group(1)), int(m.group(2) or 0)
        arm = ", ".join(x for x in (drafts(k) if k else "", f"prompt lookup {look}" if look else "") if x)
        for sname, x in sets.items():
            hot = sum(r["thermal"][0] != "nominal" for r in x["runs"])
            eng_w = (engine_q8 if x.get("kv") == "q8" and not envs else engine) + (f", {arm}" if arm else "")
            t.append({**base(), "phase": "decode", "setting": f"our {set_name[sname]} prompts" + (f", {arm}" if arm else "")
                      + suf, "decoding": "speculative" if arm else "plain", "sampler": "greedy", "engine": eng_w, "basis": "",
                      "value": x["tps"],
                      "source": f"{where}: tg_cli --chat --no-think --ignore-eos, the {x['prompts']} {set_name[sname]} prompts "
                                f"of tools/device_bench/workloads.json, greedy, {x['tokens'] // max(x['prompts'], 1)} tokens "
                                f"each, the arms ({', '.join(res['workloads'])}) rotated prompt by prompt; the set's pooled tokens ({x['tokens']}) over "
                                f"its pooled decode seconds ({x['decode_s']:.2f} s)"
                                + (f", {x['accepted']} of {x['drafts']} drafts accepted" if x["drafts"] else "")
                                + (f", {hot} run(s) started above nominal" if hot else "") + par})
    dn = res.get("dense") or {}
    if dn.get("bench"):  # the WTG1_0 file (dense, 5 trits a byte): the same measures, ", dense trits" in the setting
        db_, dsuf = dn["bench"], ", dense trits" + suf
        deng = engine + ", WTG1_0 file (dense)"
        dsrc = (f"{where}: {dn['file']} (sha256 {dn['sha256'][:12]}) as Documents/dense.whittlebin, parity against the "
                f"model {dn['parity']['result']}")
        for key, phase, setting, how, n in (("tg128", "decode", "tg128", "decode:0:128", None),
                                            ("pp512", "prefill", "pp512", "prompt:512", None),
                                            ("depth4096", "decode", "4k", "decode:4096:128", None)):
            x = db_.get(key)
            if x:
                t.append({**base(), "phase": phase, "setting": setting + dsuf, "decoding": "plain" if phase == "decode" else "",
                          "sampler": "", "engine": deng, "basis": "", "value": x["tps"],
                          "source": f"{dsrc}; tg_cli --time {how}{th(x)}"})
        for k, x in db_.items():
            if k.startswith("ttft"):
                rows["ttft"].append({**base(), "prompt": int(k[4:]), "setting": "dense trits" + suf, "engine": deng,
                                     "value": x["s"] * 1000, "source": f"{dsrc}; tg_cli --time prompt:{k[4:]}{th(x)}"})
        for key, a in (dn.get("gen") or {}).items():
            k = int(key[3:])
            samplers = sorted({r["sampler"] for r in a["runs"]})
            t.append({**base(), "phase": "decode", "setting": f"chat, {len({r['prompt'] for r in a['runs']})} prompts x "
                      f"{len(samplers)} sampler{'s' if len(samplers) > 1 else ''}" + (f", {drafts(k)}" if k else "") + dsuf,
                      "decoding": "speculative" if k else "plain", "sampler": "greedy" if samplers == ["greedy"] else "",
                      "engine": (engine_q8 if a.get("kv") == "q8" and not envs else engine) + ", WTG1_0 file (dense)"
                      + (f", {drafts(k)}" if k else ""), "basis": "", "value": a["tps_weighted"],
                      "source": f"{dsrc}; tg_cli --chat, tokens over decode seconds summed over {len(a['runs'])} runs"
                                + (f", {a['accepted']} drafts accepted" if k else "")})
    end = (res.get("energy") or {}).get("dense")
    if end and "J_per_token" in end:  # an energy-only run has no dense bench block, so name the file from what is known
        e = res["energy"]
        dn = dn or {"file": "the WTG1_0 file (Documents/dense.whittlebin)", "sha256": "unrecorded"}
        rows["energy"].append({**base(), "setting": f"New chat, {e['tokens']:,}-token decode, dense trits" + suf,
                               "decoding": "plain", "sampler": "", "engine": engine + ", WTG1_0 file (dense)", "basis": "",
                               "value": end["J_per_token"],
                               "source": f"{where}: {dn['file']} (sha256 {dn['sha256'][:12]}); {e['method']}, {e['covers']}, "
                                         f"battery {e['battery_wh']} Wh, unplugged; {end['W']:.2f} W over "
                                         f"{end['tps']:.1f} tok/s, display at {end['brightness']:.0f}% brightness{th(end)}"})
    en = (res.get("energy") or {}).get("whittle")
    if en and "J_per_token" in en:  # joules need the battery's capacity (--battery-wh); summary.md has the battery %
        e = res["energy"]
        rows["energy"].append({**base(), "setting": f"New chat, {e['tokens']:,}-token decode" + suf, "decoding": "plain",
                               "sampler": "", "engine": engine, "basis": "", "value": en["J_per_token"],
                               "source": f"{where}: {e['method']}, {e['covers']}, battery {e['battery_wh']} Wh, unplugged; "
                                         f"{en['W']:.2f} W over {en['tps']:.1f} tok/s, display at "
                                         f"{en['brightness']:.0f}% brightness{th(en)}"})
    size = model_gb(res, folder)
    measured = any(rows[k] for k in ("throughput", "ttft", "energy"))  # a smoke check (parity only) measures nothing
    for ctx, k, how in (("New chat", "tg128", "decode:0:128"), ("4k", "depth4096", "decode:4096:128")) if size and measured else ():
        rows["memory"].append({"device": dev, "context": ctx, "model": model_id, "part": "file", "engine": engine,
                               "value": size, "at": at, "by": by,
                               "source": f"{res['model']['file']}, {size * 1e9:,.0f} bytes, mapped and read in place by "
                                         f"the GPU, on the {dev} ({spec})"})
        fp = ((res.get("bench") or {}).get(k) or {}).get("footprint") or job_footprint(folder, k)
        if fp:
            rows["memory"].append({"device": dev, "context": ctx, "model": model_id, "part": "process", "engine": engine,
                                   "value": fp["peak"] / 1e9, "at": at, "by": by,
                                   "source": f"tg_cli --time {how} in the WhittleBench app, task_info "
                                             f"ledger_phys_footprint_peak {fp['peak']:,} bytes (KV cache, DeltaNet state "
                                             f"and buffers; the mapped file's pages are not counted), on the {dev} ({spec})"})
    ll = res.get("llama") or {}
    lb = ll.get("bench") or {}
    if lb:
        # The GGUF on whittle-llama.cpp, from the same app. Its own model and quant: Whittle's GGUF says llama.cpp in
        # the setting, as on the Mac; another model's says its quant, unless it is the 16-bit baseline.
        lmodel, quant = gguf_label(ll)
        lmodel = gguf_model_id or lmodel
        if not lmodel:
            sys.exit(f"{ll['file']} ({ll.get('name') or 'no general.name'}): which model is it? Pass --gguf-model-id")
        lsuf = ", llama.cpp" if quant == "WTG2_0" else ("" if quant == "BF16" else f", {quant}")
        leng = (f"{ll.get('fork_name', 'whittle-llama.cpp')} {ll.get('fork', '?')} (llama-bench linked into the WhittleBench app), {quant} GGUF, Metal, "
                "flash attention, f16 KV cache")
        lsrc = (f"{where}: {ll['file']} (sha256 {ll['sha256'][:12]}) through llama-bench -ngl 99 -fa 1 -r 1 in the same app")
        lbase = {**base(), "model": lmodel, "engine": leng}
        for k, setting, phase, how in (("tg128", "tg128", "decode", "-p 0 -n 128"), ("pp512", "pp512", "prefill", "-p 512 -n 0"),
                                       ("depth4096", "4k", "decode", "-p 0 -n 128 -d 4096")):
            if k in lb:
                t.append({**lbase, "phase": phase, "setting": setting + lsuf + suf,
                          "decoding": "plain" if phase == "decode" else "", "sampler": "", "basis": "", "value": lb[k]["tps"],
                          "source": f"{lsrc}, {how}{th(lb[k])}"})
        for k, x in lb.items():
            if k.startswith("ttft"):
                p_ = int(k[4:])
                rows["ttft"].append({**lbase, "prompt": p_, "setting": lsuf[2:] + suf, "value": x["s"] * 1000,
                                     "source": f"{lsrc}, -p {p_} -n 0{th(x)}"})
        for k, ctx, how in (("tg128", "New chat", "-p 0 -n 128"), ("depth4096", "4k", "-p 0 -n 128 -d 4096")):
            fp = (lb.get(k) or {}).get("footprint")
            if not fp:
                continue
            m_ = {"device": dev, "context": ctx + lsuf + suf, "model": lmodel, "engine": leng, "at": at, "by": by}
            rows["memory"].append({**m_, "part": "file", "value": ll["bytes"] / 1e9,
                                   "source": f"{ll['file']}, {ll['bytes']:,} bytes, mapped and read in place by the GPU, "
                                             f"on the {dev} ({spec})"})
            rows["memory"].append({**m_, "part": "process", "value": fp["peak"] / 1e9,
                                   "source": f"llama-bench {how} in the WhittleBench app, task_info "
                                             f"ledger_phys_footprint_peak {fp['peak']:,} bytes, on the {dev} ({spec})"})
    el = (res.get("energy") or {}).get("llama")
    if lb and el and "J_per_token" in el:
        e = res["energy"]
        rows["energy"].append({**base(), "model": lmodel, "engine": leng, "setting": f"New chat, {e['tokens']:,}-token decode" + lsuf + suf,
                               "decoding": "plain", "sampler": "", "basis": "", "value": el["J_per_token"],
                               "source": f"{lsrc}, -p 0 -n {e['tokens']}: {e['method']}, {e['covers']}, battery "
                                         f"{e['battery_wh']} Wh, unplugged; {el['W']:.2f} W over {el['tps']:.1f} tok/s, "
                                         f"display at {el['brightness']:.0f}% brightness{th(el)}"})
    batt = ph.get("battery") or {}
    rows["device"].append({"device": dev, "kind": "iphone", "chip": ph["gpu"].replace(" GPU", ""), "model_id": ph.get("product"),
                           "cpu_cores": "", "gpu": ph.get("gpu"), "gpu_cores": "", "metal": "apple10" if ph.get("apple10") else
                           ("apple9" if ph.get("apple9") else ""), "mem_gb": round(ph["ram"] / 1e9, 1), "gpu_budget_gb": gb(ph["gpu_budget"]),
                           "os": ph.get("os"), "os_build": ph.get("os_build"),
                           "power": f"{batt.get('state')}; {100 * batt.get('level', 0):.0f}%" if batt else "",
                           "low_power": ph.get("lowpower"), "engine": f"whittle-engine {eng}",
                           "model_file": res["model"]["file"], "model_sha256": res["model"]["sha256"], "model_gb": size,
                           "parity": pv.get("result", ""), "date": at, "by": by})
    return rows, any(rows[k] for k in ("throughput", "ttft", "energy"))  # with llama.cpp's


# ------------------------------------------------------------------ MLX (tools/mlx_bench/mlx_bench.py)

MLX_ARMS = {"whittle": (", MLX", "with Whittle's MLX kernels (decode GEMV and activation coder)"),
            "stock": (", MLX stock", "on stock MLX operations only (WHITTLE_MLX_STOCK=1)")}


def mlx_rows(res, by, folder, model_id=MODEL_ID):
    m, eng, at = res["machine"], res["engine"], res["date"]
    dev = m["device"]
    spec = f"{m['chip']}, {m['gpu_cores']}-core GPU, {m['mem_gb']:.0f} GB, macOS {m['os']}"
    where = f"on the {dev} ({spec}), on mains ({m['power']})"
    pv = res.get("parity_verdict") or {}
    par = f"; parity {pv['result']}" if pv.get("result") else ""
    runs = res.get("runs") or []
    clean = bool(runs) and all(r["power"].startswith("AC Power") and r.get("power_after", "").startswith("AC Power")
                               and not r.get("smoke") and not r.get("low_power") for r in runs)
    rows = {k: [] for k in COLS}
    mod = res["model"]
    for arm, b in (res.get("bench") or {}).items() if clean else ():
        if b.get("busy"):
            continue
        swift = res.get("runtime") == "swift"
        suf, what = MLX_ARMS[arm]
        if model_id != MODEL_ID:  # another model's own MLX release: stock mlx-lm is simply MLX for it, and the
            # setting names its precision, so one model's 4-bit and bf16 packs stay apart
            prec = mod.get("precision")
            suf, what = ", MLX" + (f" {prec}" if prec else ""), "as published, on stock " + (
                "mlx-swift-lm" if swift else "mlx-lm")
        if swift:  # MLX Swift: ", MLX Swift", ", MLX Swift stock", ", MLX Swift 2-bit"
            suf = ", MLX Swift" + suf[len(", MLX"):]
        engine = f"{res['mlx']}, {mod['file']} {what}, bf16 KV cache"
        loop = ("MLX Swift (mlx_swift/ whittle-mlx-bench, mlx-lm stream_generate's loop, 512-token prefill steps)"
                if swift else "mlx-lm stream_generate")
        src = (f"tools/mlx_bench/mlx_bench.py (whittle-engine {eng}) {where}: {loop} in a fresh process "
               f"per measurement after a warm-up, greedy, random-token prompts, end of sequence suppressed, GPU below "
               f"50 C before each{par}")
        base = {"device": dev, "model": model_id, "at": at, "by": by, "engine": engine}
        t = rows["throughput"]

        def reps(x):
            return f"median of {x['reps']}" if x["reps"] > 1 else "one run"

        # each measurement only if it landed: a run stopped part way keeps what it measured
        if "tg128" in b:
            x = b["tg128"]
            t.append({**base, "phase": "decode", "setting": "tg128" + suf, "decoding": "plain", "sampler": "", "basis": "",
                      "value": x["tps"], "source": f"{src}: 1-token prompt, 128-token decode, {reps(x)}"})
        if "pp512" in b:
            x = b["pp512"]
            t.append({**base, "phase": "prefill", "setting": "pp512" + suf, "decoding": "", "sampler": "", "basis": "",
                      "value": x["tps"], "source": f"{src}: a 512-token prompt's prefill rate (mlx-lm prompt_tps), {reps(x)}"})
        for d, x in (b.get("depth") or {}).items():
            t.append({**base, "phase": "decode", "setting": DEPTH_NAME.get(str(d), str(d)) + suf, "decoding": "plain",
                      "sampler": "", "basis": "", "value": x["tps"],
                      "source": f"{src}: a {int(d):,}-token prompt, then a 128-token decode, {reps(x)}"})
        for P, x in (b.get("ttft") or {}).items():
            rows["ttft"].append({**base, "prompt": P, "setting": suf[2:], "value": x["s"] * 1000,
                                 "source": f"{src}: a {int(P):,}-token prompt through to the first token, {reps(x)}"})
        en = b.get("energy")
        if en and not en["busy"]:
            rows["energy"].append({**base, "setting": "New chat, 1,024-token decode" + suf, "decoding": "plain",
                                   "sampler": "", "basis": "", "value": en["j_per_tok"],
                                   "source": f"{src}: 1-token prompt, 1,024-token decode, {chip_text(m)} "
                                             f"{en['all_w']:.2f} W (without DRAM; not wall power; no idle "
                                             f"subtracted, idle {en['idle_w']:.2f} W) over {en['tps']:.1f} tok/s, "
                                             f"GPU {en['gpu_mhz']:.0f} MHz"})
            if en.get("j_per_tok_with_dram") is not None:  # the headline basis: memory traffic is where weights cost
                rows["energy"].append({**base, "setting": "New chat, 1,024-token decode" + suf + ", with DRAM",
                                       "decoding": "plain", "sampler": "", "basis": "", "value": en["j_per_tok_with_dram"],
                                       "source": f"{src}: 1-token prompt, 1,024-token decode, {chip_text(m)} "
                                                 f"{en['all_w']:.2f} W plus {dram_text(m)} "
                                                 f"{en['ram_w']:.2f} W (not wall power; no idle subtracted, idle "
                                                 f"{en['idle_w']:.2f} W) over {en['tps']:.1f} tok/s, GPU {en['gpu_mhz']:.0f} MHz"})
            for sfx, key, basis in ((", with DRAM and DCS", "j_per_tok_with_dram_dcs", "dram_dcs"),
                                    (", system power", "j_per_tok_system", "system"),
                                    (", power adapter DC input", "j_per_tok_dc_in", "dc_in")):
                if en.get(key) is None or (basis != "dram_dcs" and not wider_ok(en, pw_lines(runs))):
                    continue
                rows["energy"].append({**base, "setting": "New chat, 1,024-token decode" + suf + sfx,
                                       "decoding": "plain", "sampler": "", "basis": "", "value": en[key],
                                       "source": f"{src}: 1-token prompt, 1,024-token decode, {wider_text(m, basis, en)}; "
                                                 f"no idle subtracted, over {en['tps']:.1f} tok/s"})
        mem = [("New chat", b["tg128"], "1-token prompt, 128-token decode")] if "tg128" in b else []
        if (b.get("depth") or {}).get(4096) or (b.get("depth") or {}).get("4096"):
            mem.append(("4k", (b["depth"].get(4096) or b["depth"].get("4096")), "4,096-token prompt, 128-token decode"))
        for ctx, x, how in mem:
            mb = {"device": dev, "context": ctx + suf, "model": model_id, "engine": engine, "at": at, "by": by}
            rows["memory"].append({**mb, "part": "file", "value": mod["bytes"] / 1e9,
                                   "source": f"{mod['file']}/*.safetensors, {mod['bytes']:,} bytes loaded by "
                                             f"{'mlx-swift-lm' if swift else 'mlx-lm'}"
                                             + (f" (the files hold {mod['file_bytes']:,}: the vision tower is not loaded)"
                                                if mod.get("file_bytes", mod["bytes"]) != mod["bytes"] else "")
                                             + f", {where}"})
            if x.get("peak_bytes"):
                # beyond the weights, as the engine's and llama.cpp's process rows are beyond the mapped file:
                # mlx-lm loads the weights into the footprint, so the file row already counts them
                rows["memory"].append({**mb, "part": "process", "value": (x["peak_bytes"] - mod["bytes"]) / 1e9,
                                       "source": f"{how}, /usr/bin/time -l peak memory footprint {x['peak_bytes']:,} "
                                                 f"bytes less the {mod['bytes']:,} bytes of loaded weights "
                                                 f"(KV cache, DeltaNet state and buffers), {where}"})
    rows["device"].append({"device": dev, "kind": "mac", "chip": m["chip"], "model_id": m.get("model_id"),
                           "cpu_cores": cpu_cores(m.get("cpu_cores")), "gpu": m["chip"] + " GPU",
                           "gpu_cores": m.get("gpu_cores"), "metal": (m.get("metal") or "").replace("spdisplays_metal", "Metal "),
                           "mem_gb": m.get("mem_gb"), "gpu_budget_gb": m.get("gpu_budget_gb"), "os": m.get("os"),
                           "os_build": m.get("os_build", ""), "power": m.get("power"), "low_power": m.get("low_power", ""),
                           "engine": f"whittle-engine {eng} tools/mlx_bench, {res['mlx']}", "model_file": mod["file"],
                           "model_sha256": mod["sha256"], "model_gb": mod["bytes"] / 1e9, "parity": pv.get("result", ""),
                           "date": at, "by": by})
    return rows, clean


# ------------------------------------------------------------------ write


def load(path):
    """A results file, with the adapter-input keys of the first wider-basis runs ("wall") under their name now."""
    def fix(o):
        if isinstance(o, dict):
            return {k.replace("_wall", "_dc_in") if k.startswith(("j_", "mwh_")) else k: fix(v) for k, v in o.items()}
        return [fix(v) for v in o] if isinstance(o, list) else o
    return fix(json.loads(path.read_text()))


def write(folder, by=None, model_id=MODEL_ID, gguf_model_id=None):
    """The CSVs of the results in folder, into folder/csv. Returns that path, or None for a run that gives no rows."""
    folder = Path(folder)
    by = by if by is not None else default_by()
    if (folder / "device_bench.json").exists():
        res = load(folder / "device_bench.json")
        rows, clean = mac_rows(res, by, folder, model_id)
    elif (folder / "ios_bench.json").exists():
        res = json.loads((folder / "ios_bench.json").read_text())
        rows, clean = ios_rows(res, by, folder, model_id, gguf_model_id)
    elif (folder / "mlx_bench.json").exists():
        res = load(folder / "mlx_bench.json")
        rows, clean = mlx_rows(res, by, folder, res.get("model_id") or model_id)
    else:
        sys.exit(f"{folder}: no device_bench.json, ios_bench.json or mlx_bench.json")
    d = folder / "csv"
    d.mkdir(exist_ok=True)
    for name, rs in rows.items():
        p = d / f"{name}.csv"
        if not rs:
            p.unlink(missing_ok=True)
            continue
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, COLS[name].split(","))
            w.writeheader()
            w.writerows(rs)
    n = sum(len(r) for k, r in rows.items() if k != "device")
    print(f"{d}: {n} rows, by {by!r} (--by to change)"
          + ("" if clean else " (a parity or smoke check, on battery, in Low Power Mode or with the Mac busy: the device only, no measurements)"),
          file=sys.stderr)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="a device_bench_*, ios_bench_* or mlx_bench_* results folder")
    ap.add_argument("--by", help="who ran it (default: git config user.name, else the Mac account's full name)")
    ap.add_argument("--model-id", default=MODEL_ID, help=f"the model column (default {MODEL_ID})")
    ap.add_argument("--gguf-model-id", help="an iPhone run's llama.cpp rows: the GGUF's model column (default: what the "
                                            "run recorded from the GGUF's general.name)")
    a = ap.parse_args()
    write(a.folder, a.by, a.model_id, a.gguf_model_id)


if __name__ == "__main__":
    main()
