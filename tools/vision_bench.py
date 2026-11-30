#!/usr/bin/env python3
"""Vision, like for like across runtimes: one image and a short question, through tg_server, llama-server (with
--mmproj) or mlx-vlm, for Whittle and any other Qwen3.5-family vision model.

Per image size (448, 672 and 896 px square: 196, 441 and 784 image tokens at Qwen3.5's 32 px a token; 896^2 is
the served maximum, 802,816 px): one warm-up, then REPS requests of one token back to back, each with a fresh
image (a new seed, so no runtime can reuse a cached encoding), every request built (the image read and
encoded) before the first is sent. Kept per request: the wall time to the answer's first token (time to first
token, the median as Bonsai's), the runtime's prompt_n (image tokens and text: the proof that every runtime
tokenises the image alike) and the tower's encode time where the server logs one (tg_server's "encoded in",
llama.cpp's "slice encoded in" when its log shows it). Energy is per size, over the REPS requests as one
window, from the first request's start to the last one's end: macmon's power on every basis tg_bench_std
records (CPU + GPU, + ANE, + DRAM, + DCS, the Mac's system power, the adapter's DC input; the last two only with
the battery not charging), each sample times the part of the window it covers (tg_bench_std.energy_j), divided
by REPS: joules per request, gross and net of the idle baseline. A single request (0.1 to 3 s) is too short to
measure alone: macmon's 200 ms samples each cover the interval before their stamp, so one sample either side
moves it by up to 0.2 s of power; over the window those edges are a few per cent at most. macmon's samples over
the run are kept in NAME.power.json. The same question without an image is the control: an image's cost is its
time to first token less the control's. Then decode after an 896 px
image (3 x 128 tokens, greedy, thinking off) and the server process's peak footprint (mapped model files are
not counted) or MLX's peak memory.

Requests carry no system prompt (tg_server adds its own and its tools' otherwise), thinking off, greedy, no prompt
cache, so every runtime prefills the same tokens.

  tools/vision_bench.py --name NAME [--out DIR] [--quick] server -- CMD...   (--port is appended to CMD)
  tools/vision_bench.py --name NAME [--out DIR] [--quick] mlx MODEL_DIR       (mlx-vlm, in process)

The mlx mode takes any folder mlx-vlm loads, whittle-9b-mlx with its vision tower among them.

e.g.
  tools/vision_bench.py --name whittle server -- ./tg_server whittle-9b-WTG2_0.whittlebin --vision whittle-9b-vision.whittlebin --ctx 32768
  tools/vision_bench.py --name whittle_wtg server -- llama-server -m whittle-9b-WTG2_0.gguf \\
      --mmproj mmproj-whittle-9b-bf16.gguf -ngl 99 -fa on -c 8192 -np 1 --no-webui --jinja

Needs numpy and Pillow (and mlx-vlm for the mlx mode), and macmon for energy. Writes OUT/NAME.json (and
NAME.log, the server's output; img/, the images), and OUT/csv/ for every run in OUT (tools/bench_csv.py; --model-id
names the model column): vision_ttft.csv, and vision_energy.csv with CPU + GPU + ANE and with DRAM, net of idle in
each row's source. Its energy has no DCS, system or power-supply basis (only those two are recorded). --quick: one size, two requests, no cool-down: a check
that a runtime answers, not a measurement.
"""
import argparse
import base64
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_bench_std as bs  # noqa: E402
import whittle_paths  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--name", required=True)
ap.add_argument("--out", default=str(whittle_paths.home() / "results" / "vision"))
ap.add_argument("--quick", action="store_true")
ap.add_argument("--port", type=int, default=8124)
ap.add_argument("--model-id", default="whittle-ternary-9b",
                help="the CSVs' model column (bonsai2-ternary-9b for Ternary Bonsai 2, qwen35-9b for Qwen3.5-9B)")
ap.add_argument("mode", choices=("server", "mlx"))
ap.add_argument("rest", nargs=argparse.REMAINDER)
args = ap.parse_args()
rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
name, mode = args.name, args.mode

O = Path(args.out); O.mkdir(parents=True, exist_ok=True)
IMG = O / "img"; IMG.mkdir(exist_ok=True)
SIZES = (448,) if args.quick else (448, 672, 896)
REPS = 2 if args.quick else 5
if args.quick:
    bs.COOL_MAX_S = 0; bs.IDLE_S = 2
SAMPLE_FIELDS = ("t", "chip", "gpu", "gpu_temp", "gpu_mhz", "cpu", "dram", "dcs", "system", "dc_in", "soc", "display",
                 "battery_pct", "battery_charging", "battery_plugged", "gpu_sram", "t_read")  # bs.Power's sample
Q = "Describe this image in one sentence."
Q_LONG = "Describe this image in detail, in at least 300 words."  # decode after an image: long enough for 128 tokens


def image(size, seed):
    """A photo-like image (smooth colour fields and fine texture), the same for a (size, seed) on any Mac, JPEG q90."""
    p = IMG / f"{size}_{seed}.jpg"
    if not p.exists():
        rng = np.random.default_rng(seed * 1000 + size)
        low = rng.random((8, 8, 3)) * 255
        base = np.array(Image.fromarray(low.astype(np.uint8)).resize((size, size), Image.BICUBIC), dtype=np.float32)
        base += rng.normal(0, 12, (size, size, 3))
        Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(p, quality=90)
    return p


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "device_bench"))
import bench_csv  # noqa: E402  (write: the CSVs)
import tg_device_bench as dbm  # noqa: E402  (machine)

power = bs.POWER = bs.Power()
res = {"name": name, "mode": mode, "cmd": rest, "sizes": SIZES, "reps": REPS, "question": Q, "question_long": Q_LONG,
       "model_id": args.model_id, "machine": dbm.machine(), "date": time.strftime("%Y-%m-%d"), "quick": args.quick,
       "power": [bs.power_source()]}
seed = iter(range(1, 10000))

if mode == "server":
    URL = f"http://127.0.0.1:{args.port}"
    logp = O / f"{name}.log"; logf = open(logp, "w")
    srv = subprocess.Popen([*rest, "--port", str(args.port)], stdout=logf, stderr=subprocess.STDOUT)

    def post(body):
        req = urllib.request.Request(URL + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read())

    def prepare(img, n):
        content = [{"type": "text", "text": Q if n == 1 else Q_LONG}]
        if img is not None:
            uri = "data:image/jpeg;base64," + base64.b64encode(img.read_bytes()).decode()
            content.insert(0, {"type": "image_url", "image_url": {"url": uri}})
        body = {"model": "m", "messages": [{"role": "user", "content": content}], "max_tokens": n,
                "temperature": 0.0, "top_k": 1, "stream": False, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False}, "system_prompt": "", "no_tools_system": ""}
        if n > 1:
            body["ignore_eos"] = True
        return json.dumps(body).encode()

    def send(body):
        mark = logp.stat().st_size
        t0 = time.time(); r = post(body); t1 = time.time()
        tm = r.get("timings", {})
        return {"wall_ms": (t1 - t0) * 1e3, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
                "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"), "t0": t0, "t1": t1,
                "mark": mark}

    def finish(runs):
        """Each request's encode time from the server's log, read after the batch (no pause between requests)."""
        time.sleep(0.1); logf.flush()
        log = logp.read_bytes()
        for i, x in enumerate(runs):
            end = runs[i + 1]["mark"] if i + 1 < len(runs) else len(log)
            new = log[x.pop("mark"):end].decode(errors="replace")
            enc = [float(v) for v in re.findall(r"slice encoded in (\d+(?:\.\d+)?) ms", new)]
            enc += [float(v) for v in re.findall(r"encoded in (\d+(?:\.\d+)?) ms, read", new)]
            x["encode_ms"] = sum(enc) if enc else None

    def footprint():
        try:
            out = subprocess.run(["footprint", "-p", str(srv.pid)], capture_output=True, text=True, timeout=30).stdout
            m = re.search(r"phys_footprint_peak:\s*([\d.]+)\s*([KMG])B", out) or \
                re.search(r"Footprint:\s*([\d.]+)\s*([KMG])B", out)
            if m:
                return float(m.group(1)) * {"K": 1 / 1e6, "M": 1 / 1e3, "G": 1}[m.group(2)]
        except (OSError, subprocess.SubprocessError):
            pass
        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(srv.pid)], capture_output=True, text=True).stdout.strip()
        return int(rss) / 1e6 if rss else None
else:
    import mlx.core as mx
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    model, proc = load(rest[0]); cfg = model.config

    def prepare(img, n):
        prompt = apply_chat_template(proc, cfg, Q if n == 1 else Q_LONG, num_images=0 if img is None else 1,
                                     enable_thinking=False)
        return prompt, n, ({"image": [str(img)]} if img is not None else {})

    def send(job):
        prompt, n, kw = job
        mx.clear_cache()
        t0 = time.time(); first = last = None
        for r in stream_generate(model, proc, prompt, max_tokens=n, temperature=0.0, **kw):
            first = first or time.time()
            last = r
        t1 = time.time()
        return {"wall_ms": (first - t0) * 1e3 if n == 1 else (t1 - t0) * 1e3, "prompt_n": last.prompt_tokens,
                "prompt_tps": last.prompt_tps, "predicted_n": last.generation_tokens,
                "predicted_ms": last.generation_tokens / last.generation_tps * 1e3 if last.generation_tps else None,
                "encode_ms": None, "peak_gb": last.peak_memory, "t0": t0, "t1": t1}

    def footprint():
        return float(mx.get_peak_memory()) / 1e9 if hasattr(mx, "get_peak_memory") else None

    def finish(runs):
        pass


def ask_all(imgs, n):
    """The requests back to back, every one built before the first is sent, so their window holds requests alone."""
    runs = [send(job) for job in [prepare(img, n) for img in imgs]]
    finish(runs)
    return runs


def ask(img, n):
    return ask_all([img], n)[0]


def batch_energy(runs, idle):
    """Joules per request over the batch's window (the first request's start to the last one's end) on every
    basis of tg_bench_std's BASES, gross ("j_<basis>") and net of the idle baseline ("j_<basis>_net"): the
    window's energy (each macmon sample times the part of the window it covers) divided by the requests."""
    t0, t1 = runs[0]["t0"], runs[-1]["t1"]
    e = bs.energy_j(*power.span(t0, t1), t0, t1, idle.get("bases_w"))
    out = {k: v for k, v in e.items() if not k.startswith("j_")}
    out["requests"] = len(runs)
    out["j_per_request"] = {k[2:]: v / len(runs) for k, v in e.items() if k.startswith("j_")}
    return out


try:
    if mode == "server":
        for _ in range(600):
            try:
                urllib.request.urlopen(URL + "/health", timeout=2); break
            except OSError:
                time.sleep(1)
    bs.cool(); base = bs.idle(power); res["idle"] = base
    ask(image(448, 0), 1)  # warm-up: the tower and the model loaded, kernels compiled
    ctl = [ask(None, 1) for _ in range(REPS)]
    res["text_only"] = {"runs": ctl, "median_wall_ms": statistics.median(x["wall_ms"] for x in ctl)}
    res["by_size"] = {}
    for sz in SIZES:
        bs.cool(); ask(image(sz, next(seed)), 1)
        runs = ask_all([image(sz, next(seed)) for _ in range(REPS)], 1)
        en = batch_energy(runs, base)
        j = en["j_per_request"]
        enc = [x["encode_ms"] for x in runs if x["encode_ms"] is not None]
        res["by_size"][sz] = {
            "runs": runs, "prompt_n": [x["prompt_n"] for x in runs],
            "median_ttft_ms": statistics.median(x["wall_ms"] for x in runs),
            "sd_ttft_ms": statistics.stdev(x["wall_ms"] for x in runs),
            "image_cost_ms": statistics.median(x["wall_ms"] for x in runs) - res["text_only"]["median_wall_ms"],
            "median_encode_ms": statistics.median(enc) if enc else None,
            "energy": en,
            # J per request over the batch (see batch_energy): CPU + GPU + ANE, and with DRAM, gross and net
            "gross_j": j.get("chip"), "net_j": j.get("chip_net"),
            "gross_j_with_dram": j.get("with_dram"), "net_j_with_dram": j.get("with_dram_net")}
        b = res["by_size"][sz]
        print(name, sz, "ttft", round(b["median_ttft_ms"], 1), "ms, image cost", round(b["image_cost_ms"], 1),
              "ms, encode", b["median_encode_ms"], "prompt_n", b["prompt_n"][0], "J/request",
              {k: round(v, 2) for k, v in j.items() if not k.endswith("_net")},
              f"over {en['s']:.2f} s ({en['covered_s']:.2f} s covered, {en['samples']} samples)", flush=True)
    bs.cool()
    dec = [ask(image(896, next(seed)), 128) for _ in range(3)]
    tps = [x["predicted_n"] / x["predicted_ms"] * 1e3 for x in dec if x.get("predicted_ms")]
    res["decode_after_896"] = {"runs": dec, "median_tps": statistics.median(tps) if tps else None}
    res["peak_gb"] = footprint()
    print(name, "decode after an image", res["decode_after_896"]["median_tps"], "peak GB", res["peak_gb"], flush=True)
finally:
    if mode == "server":
        srv.terminate(); srv.wait()
    res["power"].append(bs.power_source())
    (O / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
    bs.close_power(power)
    # macmon's samples, for checking any window again: each the power over the interval before its time
    (O / f"{name}.power.json").write_text(json.dumps({"interval_s": power.interval_s, "fields": SAMPLE_FIELDS,
                                                      "samples": list(power.samples)}, default=str))
    try:  # every run in OUT as CSV rows: vision_ttft.csv, vision_energy.csv
        bench_csv.write(O)
    except Exception as e:  # noqa: BLE001  (the run's JSON is saved; bench_csv.py OUT redoes the CSVs)
        print(f"bench_csv: {type(e).__name__}: {e}", file=sys.stderr)
print("VISION_DONE", name)
