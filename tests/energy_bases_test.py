#!/usr/bin/env python3
"""The Mac energy tools' sampler and bases (tools/tg_bench_std.py), without macmon or a model: run before pushing
a change to them.

  python3 tests/energy_bases_test.py

Checks that Power has its methods (a helper once landed between window() and close() and took close() out of
the class, which lost a run's results), that each basis sums the right macmon fields, that the system and DC-in
bases are refused while the battery charges or the adapter is unplugged, and that bench_csv reads the first
wider-basis runs' "wall" keys. Stdlib only; exits non-zero on the first failure.
"""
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
print("energy bases: ok")
