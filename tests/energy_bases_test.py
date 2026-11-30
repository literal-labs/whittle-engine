#!/usr/bin/env python3
"""The Mac energy tools' sampler and bases (tools/tg_bench_std.py), without macmon or a model: run before pushing
a change to them.

  python3 tests/energy_bases_test.py

Checks that Power has its methods (a helper once landed between window() and close() and took close() out of
the class, which lost a run's results), that each basis sums the right macmon fields, that the system and DC-in
bases are refused while the battery charges or the adapter is unplugged, that bench_csv reads the first
wider-basis runs' "wall" keys, and that a window's energy weighs each macmon sample by the part of the window it
covers (the interval before its stamp): a known power step integrates exactly, on every basis, for windows that
start and end inside a sample, and for one shorter than a sample. Stdlib only; exits non-zero on the first
failure.
"""
import datetime
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import bench_csv  # noqa: E402
import tg_bench_std as bs  # noqa: E402

for m in ("window", "close"):
    assert callable(getattr(bs.Power, m, None)), f"Power.{m} missing"
bs.close_power(None)  # closing nothing is fine
bs.close_power(object())  # nor does a broken sampler raise


def sample(t, charging=False, plugged=True, dcs=0.5, dc_in=30.0):
    # (time, chip, gpu, temp, MHz, cpu, DRAM, DCS, system, DC in, SoC, display, battery %, charging, plugged, gpu_ram)
    return (t, 10.0, 8.0, 45.0, 1500, 1.5, 4.0, dcs, 25.0, dc_in, 15.0, None, 100, charging, plugged, 0.0)


s = [sample(t) for t in range(5)]
w = bs.basis_w(s)
assert w == {"cpu_gpu": 9.5, "chip": 10.0, "with_dram": 14.0, "with_dram_dcs": 14.5, "system": 25.0, "dc_in": 30.0}, w
j = bs.wider_bases(s, 10.0, {"with_dram_w": 1.0, "dcs_w": 0.1, "sys_w": 5.0, "dc_in_w": 6.0})
assert abs(j["j_with_dram_dcs"] - 1.45) < 1e-9 and abs(j["j_with_dram_dcs_net"] - 1.34) < 1e-9, j
assert abs(j["j_system"] - 2.5) < 1e-9 and abs(j["j_dc_in_net"] - 2.4) < 1e-9, j

j = bs.wider_bases(s[:4] + [sample(4, charging=True)], 10.0)
assert "j_system" not in j and "j_dc_in" not in j and j["system_not_valid"] == "the battery was charging", j
assert "j_with_dram_dcs" in j, j
j = bs.wider_bases(s[:4] + [sample(4, plugged=False)], 10.0)
assert "j_system" in j and "j_dc_in" not in j and j["dc_in_not_valid"], j

old = [x[:7] + (None, 25.0, None, None) for x in s]  # macmon 0.8: no DCS, DC in, SoC or battery fields
w = bs.basis_w(old)
assert w["with_dram_dcs"] is None and w["dc_in"] is None and w["system"] == 25.0, w
assert bs.extra_w(old)["display_w"] is None

with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "r.json"
    p.write_text(json.dumps({"request": {"a": {"j_wall": 1.0, "j_wall_net": 0.5, "reps": [{"j_wall": 1.0}]}}}))
    r = bench_csv.load(p)["request"]["a"]
    assert r == {"j_dc_in": 1.0, "j_dc_in_net": 0.5, "reps": [{"j_dc_in": 1.0}]}, r
assert bench_csv.charging_seen(["AC Power; 87%; charging; Automatic"])
assert not bench_csv.charging_seen(["AC Power; 100%; charged; Automatic", "AC Power; 80%; AC attached; not charging"])

# ---- overlap-weighted energy: a power step at T0 + 1.0 s, macmon samples every 0.2 s stamped at their ends
for m in ("span",):
    assert callable(getattr(bs.Power, m, None)), f"Power.{m} missing"
T0 = 1_000.0
LOW = dict(cpu_power=2.0, gpu_power=8.0, ane_power=0.5, ram_power=1.0, dcs_power=0.5, sys_power=20.0, dc_in_power=25.0)


def macmon(t, k=1.0, charging=False, ts=True):
    """A macmon 0.12 pipe line (parsed) for the interval ending at T0 + t, every power LOW's times k."""
    d = {f: v * k for f, v in LOW.items()}
    d.update(temp={"gpu_temp_avg": 40.0}, gpu_freq_mhz=1500, battery_percent=100, battery_charging=charging,
             battery_plugged=True)
    if ts:
        d["timestamp"] = datetime.datetime.fromtimestamp(T0 + t, datetime.timezone.utc).isoformat()
    return d


ticks = [round(0.2 * i, 1) for i in range(1, 16)]  # 0.2 .. 3.0
step = [bs.sample(macmon(t, 1.0 if t <= 1.0 else 3.0), T0 + t + 0.003) for t in ticks]  # read 3 ms after stamping
assert abs(step[0][0] - (T0 + 0.2)) < 1e-6 and abs(step[0][bs.S_READ] - (T0 + 0.203)) < 1e-9, step[0]  # macmon's time
assert bs.sample(macmon(0.2, ts=False), 42.0)[0] == 42.0  # macmon 0.8, no timestamp: the read time
want_w = {"cpu_gpu": 10.0, "chip": 10.5, "with_dram": 11.5, "with_dram_dcs": 12.0, "system": 20.0, "dc_in": 25.0}


def check(t0, t1, low_s, high_s, idle=None):
    s, sec = bs.overlaps(step, T0 + t0, T0 + t1, 0.2)
    assert abs(sum(sec) - (t1 - t0)) < 1e-9, (t0, t1, sec)  # the samples cover the whole window, no more
    e = bs.energy_j(s, sec, T0 + t0, T0 + t1, idle)
    for k, w in want_w.items():
        j = w * low_s + 3 * w * high_s
        if k in ("system", "dc_in") and t1 - t0 < bs.SMC_MIN_S:  # the SMC lags: too short to count
            assert "j_" + k not in e and k + "_not_valid" in e, (t0, t1, k, e)
            continue
        assert abs(e["j_" + k] - j) < 1e-9, (t0, t1, k, e["j_" + k], j)
        if idle:
            assert abs(e["j_" + k + "_net"] - (j - idle[k] * (t1 - t0))) < 1e-9, (k, e)
        assert abs(bs.basis_w(s, weights=sec)[k] * (t1 - t0) - j) < 1e-9, k  # the weighted mean W x s agrees
    return e


check(0.9, 1.5, 0.1, 0.5)      # across the step, edges on sample boundaries' insides: 10 W x 0.1 s + 30 W x 0.5 s
check(0.95, 1.33, 0.05, 0.33)  # edges inside samples
check(1.05, 1.15, 0.0, 0.1)    # shorter than a sample, stamped inside no sample: 0.1 s of the one that covers it
check(0.0, 3.0, 1.0, 2.0, {k: 1.0 for k in want_w})  # the first sample covers the interval before it; nets
# the old window, the mean of the samples stamped inside times the length, takes 0.2 s before 0.95 and drops 0.07 s
old = [x for x in step if T0 + 0.95 <= x[0] <= T0 + 1.33]
assert abs(sum(x[5] + x[2] for x in old) / len(old) * 0.38 - (10 * 0.05 + 30 * 0.33)) > 1.0
# a charging sample refuses system and DC in only when it covers part of the window (windows of 3 s or more)
long = step + [bs.sample(macmon(t, 3.0), T0 + t) for t in (3.2, 3.4, 3.6, 3.8, 4.0)]
chg = long[:-2] + [bs.sample(macmon(3.8, 3.0, charging=True), T0 + 3.8)] + long[-1:]
e = bs.energy_j(*bs.overlaps(chg, T0 + 0.2, T0 + 3.4, 0.2), T0 + 0.2, T0 + 3.4)
assert "j_system" in e and "j_dc_in" in e, e
e = bs.energy_j(*bs.overlaps(chg, T0 + 0.4, T0 + 3.8, 0.2), T0 + 0.4, T0 + 3.8)
assert "j_system" not in e and "charging" in e["system_not_valid"] and "j_chip" in e, e
print("energy bases: ok")
