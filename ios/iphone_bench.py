#!/usr/bin/env python3
"""Measure Whittle on a tester's iPhone in one command (after ios/iphone_setup.sh).

    python3 ios/iphone_bench.py --model ~/whittle-bench/models/whittle-9b-WTG2_0.whittlebin
    python3 ios/iphone_bench.py --model ... --smoke                 # parity only, ~5 min, battery fine
    python3 ios/iphone_bench.py --model ... --battery-wh 16.56      # the battery's capacity, for joules a token

It finds the one iPhone plugged in (or on the same Wi-Fi once paired), builds and installs the
WhittleBench app with your Apple developer team, copies the model(s) to the phone if they are not
there already, then runs, every timed job from iOS's nominal thermal state:
  1. parity: Whittle's output on this phone against the reference Mac's, bit for bit
  2. Whittle's own bench (decode, prefill, time to first token; decode at 4k, 16k and 32k with the
     16-bit KV cache and the 8-bit one, the default) and chat prompts with MTP 0/1/2
  3. the per-stage decode profile, and with a vision model in ~/whittle-bench/models: the app's
     memory against iOS's limit with the vision tower, at 8k and 32k context
  4. with the WTG1_0 file (dense; whittle-9b-WTG1_0.whittlebin) beside the model: its output against the model's
     token for token, then the same bench and chat prompts on it (--no-dense skips it)
  5. with whittle-llama.cpp set up (iphone_setup.sh --with-llama-cpp) and a GGUF of the model in
     ~/whittle-bench/models: the same bench's measures on llama.cpp, from the same app
  6. energy a token (whole phone, Instruments; the WTG1_0 file's too), both ways: when the rest is done it asks you to unplug the
     phone and press Enter. Battery percent per 1,000 tokens always; joules too with the battery's capacity
     (--battery-wh; known for the iPhone 17 Pro). --no-energy skips it. A run without energy says so in
     summary.md; measure it on its own later, into the same folder, with the phone unplugged:
       python3 ios/iphone_bench.py --energy-only --out iphone_bench_<phone>_<date>
Everything lands in iphone_bench_<phone>_<date>/ in this repo (or --out); send that folder back.

It drives ios/ios_bench.py, which has every option for doing these steps by hand.
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Battery capacity in Wh by product, from regulatory filings: joules need it; without it, energy is battery percent.
BATTERY_WH = {"iPhone18,1": 16.56}  # iPhone 17 Pro

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = Path(os.environ.get("WHITTLE_BENCH_DIR", Path.home() / "whittle-bench"))


# Release files by their format's name, then by the name they had before the formats were named (the same files).
MODEL_NAMES = ("whittle-9b-WTG2_0.whittlebin", "whittle-9b.whittlebin")
DENSE_NAMES = ("whittle-9b-WTG1_0.whittlebin", "whittle-9b-dense.whittlebin")
GGUF_NAMES = ("whittle-9b-WTG2_0.gguf", "whittle-9b-WTG.gguf")


def default_file(names, pattern):
    """The first of ~/whittle-bench/models/<names> that is there, else the first file matching pattern that is not a
    WTG1_0 (dense), vision, Qwen or Bonsai file; None if neither."""
    for name in names:
        if (ROOT / "models" / name).exists():
            return ROOT / "models" / name
    skip = ("-dense", "wtg1_0", "vision", "mmproj", "qwen", "bonsai")
    return next((p for p in sorted((ROOT / "models").glob(pattern)) if not any(k in p.name.lower() for k in skip)), None)


def team_id():
    t = os.environ.get("WHITTLE_DEVELOPMENT_TEAM")
    if t:
        return t
    pem = subprocess.run(["security", "find-certificate", "-a", "-c", "Apple Development", "-p"],
                         capture_output=True, text=True).stdout
    for block in pem.split("-----END CERTIFICATE-----"):
        if "BEGIN CERTIFICATE" not in block:
            continue
        subj = subprocess.run(["openssl", "x509", "-noout", "-subject"], input=block + "-----END CERTIFICATE-----\n",
                              capture_output=True, text=True).stdout
        for part in subj.replace("/", ",").split(","):
            k, _, v = part.strip().partition("=")
            if k.strip() == "OU" and len(v.strip()) == 10:
                return v.strip()
    sys.exit("No Apple developer team found. Run ios/iphone_setup.sh first (it explains how to sign in to Xcode).")


def remote_size(ib, dev, name):
    """Size in bytes of Documents/<name> in the app's container, or None."""
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        p = ib.devicectl("device", "info", "files", "--device", dev, "--domain-type", "appDataContainer",
                         "--domain-identifier", ib.BUNDLE, "--subdirectory", "Documents", "--quiet",
                         "--json-output", f.name, check=False)
        if p.returncode:
            return None
        stack = [json.load(open(f.name))]
    while stack:  # devicectl nests file entries; find ours wherever it is
        o = stack.pop()
        if isinstance(o, dict):
            if (o.get("name") == name or o.get("relativePath") == name) and "metadata" in o:
                return o["metadata"].get("size")
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    return None


def file_sha(path):
    """sha256 of a local file, cached by size and mtime (2.5 GB takes a few seconds)."""
    st = path.stat()
    cache = Path(tempfile.gettempdir()) / f"whittle-sha-{st.st_size}-{int(st.st_mtime)}-{path.name}"
    if cache.exists():
        return cache.read_text()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    cache.write_text(h.hexdigest())
    return h.hexdigest()


def on_phone(ib, dev, local, name):
    """Whether Documents/<name> on the phone is this file: the same size, and the checksum the last
    copy left beside it matches (two model files can be the same size, e.g. a renamed header)."""
    if remote_size(ib, dev, name) != local.stat().st_size:
        return False
    with tempfile.TemporaryDirectory() as t:
        got = Path(t) / "sum"
        return ib.pull(dev, f"Documents/{name}.sha256", got) and got.exists() and got.read_text().strip() == file_sha(local)


def has_energy(out):
    p = out / "ios_bench.json"
    return p.exists() and bool(json.loads(p.read_text()).get("energy"))


def skipped(ib, out, why):
    """Say why energy was not measured, on the console and in the folder: ios_bench.json's energy_skipped, and
    summary.md's energy section, which then says how to measure it on its own."""
    print(f"\n== energy: NOT MEASURED ({why}). It is part of the results we need: run "
          f"`python3 ios/iphone_bench.py --energy-only --out {out}` with the phone unplugged.", flush=True)
    p = out / "ios_bench.json"
    if not p.exists():
        return
    res = json.loads(p.read_text())
    if res.get("energy"):  # measured before, into this folder: keep it
        return
    res["energy_skipped"] = why
    p.write_text(json.dumps(res, indent=1))
    (out / "summary.md").write_text(ib.summary(res))


def step(title, args, env):
    print(f"\n== {title}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / "ios_bench.py"), *args], env=env)
    if r.returncode:
        print(f"   ({title} ended with exit code {r.returncode}; the folder keeps whatever it measured)", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(default_file(MODEL_NAMES, "*.whittlebin") or ROOT / "models" / MODEL_NAMES[0]))
    ap.add_argument("--smoke", action="store_true", help="parity only (about 5 min; battery is fine)")
    ap.add_argument("--battery-wh", type=float, help="the phone's battery capacity in Wh, for joules a token (default: "
                                                     "known for the iPhone 17 Pro; otherwise battery percent only)")
    ap.add_argument("--no-energy", action="store_true", help="skip the energy step (it needs the phone unplugged)")
    ap.add_argument("--energy-only", action="store_true",
                    help="only the energy step, the phone unplugged, added to an earlier run's folder (--out)")
    ap.add_argument("--out", help="the result folder (default iphone_bench_<phone>_<date>/; an existing one is added to)")
    ap.add_argument("--skip-build", action="store_true", help="the app is already installed from this tree")
    ap.add_argument("--device", help="devicectl identifier, when more than one iPhone is connected")
    ap.add_argument("--by", help="your name, for the CSVs' by column (default: git config user.name)")
    ap.add_argument("--llama-cpp", default=str(ROOT / "whittle-llama.cpp"),
                    help="the whittle-llama.cpp checkout iphone_setup.sh --with-llama-cpp built for iOS")
    ap.add_argument("--gguf", default=str(default_file(GGUF_NAMES, "*WTG*.gguf") or ""),
                    help="the model as a GGUF, for the llama.cpp step (default: the one in ~/whittle-bench/models)")
    ap.add_argument("--gguf-model-id", help="the GGUF's model column in the CSVs, when it isn't Whittle, Qwen3.5-9B or "
                                            "Ternary Bonsai 2 9B (those are read from the file)")
    ap.add_argument("--no-llama", action="store_true", help="skip llama.cpp even if it is set up")
    ap.add_argument("--quick", action="store_true", help="decode at 4k only, not 16k and 32k (saves about 10 minutes)")
    ap.add_argument("--vision", default=str(next(iter(sorted(ROOT.glob("models/*vision*.whittlebin"))), "")),
                    help="the vision model, for the memory step (default: the one in ~/whittle-bench/models, if any)")
    ap.add_argument("--no-vision", action="store_true", help="skip the memory step even with a vision model")
    ap.add_argument("--no-dense", action="store_true", help="skip the WTG1_0 file (dense) even if it is beside the model")
    ap.add_argument("--workloads", action="store_true", help="also the copy-heavy and everyday prompt sets with MTP 0 / 1 / 2 "
                                                             "(about 45 minutes more)")
    a = ap.parse_args()

    model = Path(a.model).expanduser()
    if not model.exists():
        sys.exit(f"{model} not found: put the Whittle model from the team there, or pass --model")
    team = team_id()
    env = dict(os.environ, WHITTLE_DEVELOPMENT_TEAM=team, WHITTLE_BUNDLE_ID=f"com.whittle.bench.{team.lower()}")
    os.environ.update(env)
    sys.path[:0] = [str(HERE), str(REPO / "tools/device_bench")]
    import ios_bench as ib  # after WHITTLE_BUNDLE_ID is set: it reads it at import

    subprocess.Popen(["caffeinate", "-is", "-w", str(os.getpid())])  # keep the Mac awake while this runs
    dev = a.device or ib.find_iphone()
    info = ib.device_info(dev)
    print(f"{info['device']} ({info['product']}), iOS {info['os']}; team {team}; app {env['WHITTLE_BUNDLE_ID']}")

    llama_ios = Path(a.llama_cpp).expanduser() / "build-ios-metal"
    gguf = Path(a.gguf).expanduser() if a.gguf else None
    use_llama = not a.no_llama and not a.smoke and llama_ios.exists() and gguf is not None and gguf.exists()
    if not a.no_llama and llama_ios.exists() and not use_llama and not a.smoke:
        print(f"   whittle-llama.cpp is built but there is no GGUF ({a.gguf or 'none in ' + str(ROOT / 'models')}): "
              "skipping llama.cpp")
    if not a.skip_build:
        print("\n== building and installing the WhittleBench app (a few minutes the first time)", flush=True)
        try:
            ib.build(dev, str(llama_ios) if use_llama else None)
        except SystemExit as e:
            sys.exit(f"{e}\nIf it says the device is not ready: enable Developer Mode on the iPhone (Settings > Privacy & "
                     "Security > Developer Mode), restart it, then run this again.")
    dense = next((model.parent / n for n in DENSE_NAMES if (model.parent / n).exists()), None)
    dense = dense if dense and dense != model and not a.no_dense and not a.smoke else None
    vision = Path(a.vision).expanduser() if a.vision and not a.no_vision and not a.smoke else None
    vision = vision if vision and vision.exists() else None
    for local, name in ([(model, "model.whittlebin")] + ([(gguf, ib.LLAMA_GGUF)] if use_llama else [])
                        + ([(vision, "vision/vision.whittlebin")] if vision else [])
                        + ([(dense, "dense.whittlebin")] if dense else [])):
        if on_phone(ib, dev, local, name):
            print(f"   {local.name} is already on the phone")
            continue
        print(f"\n== copying {local.name} ({local.stat().st_size / 1e9:.1f} GB) to the phone (a few minutes)", flush=True)
        ib.push(dev, local, f"Documents/{name}")
        with tempfile.TemporaryDirectory() as t:  # what is on the phone now, for the next run's check
            (Path(t) / "sum").write_text(file_sha(local))
            ib.push(dev, Path(t) / "sum", f"Documents/{name}.sha256")

    out = Path(a.out).expanduser().resolve() if a.out else \
        REPO / f"iphone_bench_{(info['device'] or 'iPhone').replace(' ', '_')}_{datetime.date.today()}"
    if a.energy_only and a.no_energy:
        sys.exit("--energy-only and --no-energy ask for opposite things")
    common = ["--model", str(model), "--device", dev, "--out", str(out)] + (["--by", a.by] if a.by else [])
    print(f"\nResults go to {out}. Keep the phone unlocked, still, and away from heat; "
          "don't use it until this finishes.", flush=True)
    if not a.energy_only:
        if step("parity (bit for bit against the reference Mac)", [*common, "--only", "parity"], env) and a.smoke:
            sys.exit(1)
    g = (["--gguf", str(gguf)] + (["--gguf-model-id", a.gguf_model_id] if a.gguf_model_id else [])) if use_llama else []
    if not a.smoke and not a.energy_only:
        step("Whittle's bench", [*common, "--only", "bench", *([] if a.quick else ["--full"])], env)
        step("chat prompts with MTP 0 / 1 / 2", [*common, "--only", "gen", "--greedy-only"], env)
        step("per-stage decode profile", [*common, "--only", "profile", "--short"], env)
        if dense:
            step(f"the WTG1_0 file ({dense.name}): parity against the model, bench and chat prompts",
                 [*common, "--only", "dense", "--dense", str(dense), "--greedy-only"], env)
        if a.workloads:
            step("copy-heavy and everyday prompt sets with MTP 0 / 1 / 2", [*common, "--only", "workloads"], env)
        if vision:
            step("app memory with the vision tower (8k and 32k context)", [*common, "--only", "memory", "--vision", str(vision)], env)
        if use_llama:
            step(f"{gguf.name} on llama.cpp (llama-bench from {llama_ios.parent})", [*common, "--only", "llama", *g], env)
    if not a.smoke:
        wh = a.battery_wh or BATTERY_WH.get(info.get("product") or "")
        if not wh:
            print(f"   no battery capacity known for the {info['device']} ({info['product']}): energy comes out as battery "
                  "percent only; pass --battery-wh WH (its regulatory filing) for joules a token", flush=True)
        if a.no_energy:
            skipped(ib, out, "the run was started with --no-energy")
        elif not sys.stdin.isatty():
            skipped(ib, out, "the run had no terminal, so no one could be asked to unplug the phone")
        else:
            print("\n== energy a token: UNPLUG THE PHONE NOW (leave it unlocked, the app open, on the same Wi-Fi as "
                  "the Mac), then press Enter. Type s and Enter to skip.", flush=True)
            try:
                answer = input().strip().lower()
            except EOFError:  # the terminal closed before anyone answered
                answer = None
            if answer is None:
                skipped(ib, out, "no one answered the prompt to unplug the phone")
            elif answer == "s":
                skipped(ib, out, "it was skipped at the prompt to unplug the phone")
            else:
                code = step("energy a token (the phone unplugged)",
                            [*common, "--only", "energy", *(["--battery-wh", str(wh)] if wh else []), *g,
                             *(["--dense", str(dense)] if dense else [])], env)
                if code and not has_energy(out):
                    skipped(ib, out, f"the energy step failed (exit code {code}; most often the phone was still on "
                                     "its charger, as iOS then reports no battery drain)")
                print("   You can plug the phone back in.")
    print(f"\nDone. Send back the whole folder: {out}\n  ({out / 'summary.md'} is the readable result; "
          f"{out / 'csv'} has every number as a CSV row, and the phone's spec in device.csv)")


if __name__ == "__main__":
    main()
