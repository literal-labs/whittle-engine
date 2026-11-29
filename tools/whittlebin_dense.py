"""Repack a .whittlebin from WTG2_0 to WTG1_0: its ternary linears from (P, N) bit masks to dense trits, losslessly.

Each linear's `<name>.pn` (uint32 (P, N) pairs, one pair per 32 inputs, 2 bits a weight) becomes
`<name>.trits`: base 3, five trits a byte, 26 bytes for each group of 128 inputs (1.625 bits a
weight). Byte j of a group holds trits 5j..5j+4, least significant first; digit 0 is 0, 1 is +1,
2 is -1, and the group's last two trit slots are zero. Levels, row scales and every other tensor
are copied unchanged. The ternary embedding (`token_embd.pn`) stays as masks.

Every repacked group is unpacked again and compared with its masks before it is written. The header
records the layout as `config.trit_pack = "base3x5"` and `version = 2`.

    python tools/whittlebin_dense.py whittle-9b-WTG2_0.whittlebin whittle-9b-WTG1_0.whittlebin
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"WHITLBIN"
ALIGN = 64
GROUP = 128
GROUP_BYTES = 26
KEEP_AS_MASKS = {"token_embd.pn"}
CHUNK = 4096  # rows repacked at a time
_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)


def read(path: Path):
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            sys.exit(f"{path}: not a whittlebin")
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    return hdr, mm


def to_trits(pn: np.ndarray, rows: int, k: int) -> np.ndarray:
    """(P, N) mask bytes [rows, k/4] -> dense trits [rows, k/128*26]."""
    w = pn.view(np.uint32).reshape(rows, k // 32, 2)
    bits = np.arange(32, dtype=np.uint32)
    p = ((w[..., 0:1] >> bits) & 1).reshape(rows, k).astype(np.uint8)
    n = ((w[..., 1:2] >> bits) & 1).reshape(rows, k).astype(np.uint8)
    if np.any(p & n):
        sys.exit("a weight is both +1 and -1")
    d = (p + 2 * n).reshape(rows, k // GROUP, GROUP)
    d = np.concatenate([d, np.zeros((rows, k // GROUP, 2), np.uint8)], axis=2)
    d = d.reshape(rows, k // GROUP, GROUP_BYTES, 5).astype(np.uint16)
    out = (d * _POW3).sum(-1).astype(np.uint8)
    # Check: unpack again.
    back = np.empty_like(d)
    v = out.astype(np.uint16)
    for i in range(5):
        back[..., i] = v % 3
        v //= 3
    if not np.array_equal(back, d):
        sys.exit("dense trits do not unpack to the masks")
    return out.reshape(rows, (k // GROUP) * GROUP_BYTES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    a = ap.parse_args()
    hdr, mm = read(a.src)
    if hdr["config"].get("trit_pack"):
        sys.exit(f"{a.src} is already {hdr['config']['trit_pack']}")
    out = []  # (entry, payload: ndarray)
    saved = 0
    for t in hdr["tensors"]:
        raw = mm[t["offset"] : t["offset"] + t["nbytes"]]
        if t["name"].endswith(".pn") and t["name"] not in KEEP_AS_MASKS:
            rows = t["shape"][0]
            k = t["nbytes"] // rows * 4
            if k % GROUP:
                sys.exit(f"{t['name']}: {k} inputs is not a multiple of {GROUP}")
            src = np.asarray(raw).reshape(rows, -1)
            arr = np.concatenate(
                [to_trits(np.ascontiguousarray(src[r : r + CHUNK]), min(CHUNK, rows - r), k)
                 for r in range(0, rows, CHUNK)]
            )
            name = t["name"][: -len(".pn")] + ".trits"
            saved += t["nbytes"] - arr.nbytes
            out.append(({"name": name, "dtype": "u8", "shape": list(arr.shape)}, arr))
        else:
            out.append(({k: v for k, v in t.items() if k not in ("offset", "nbytes")}, raw))
    config = dict(hdr["config"], trit_pack="base3x5")
    hlen, hb, offs = 0, b"", []
    for _ in range(4):
        end = (16 + hlen + ALIGN - 1) // ALIGN * ALIGN
        table, offs = [], []
        for e, arr in out:
            end = (end + ALIGN - 1) // ALIGN * ALIGN
            offs.append(end)
            table.append(dict(e, offset=end, nbytes=int(arr.nbytes)))
            end += int(arr.nbytes)
        hb = json.dumps(dict(hdr, version=2, config=config, tensors=table)).encode()
        if len(hb) == hlen:
            break
        hlen = len(hb)
    tmp = a.dst.with_suffix(".part")
    with open(tmp, "wb") as f:
        f.write(MAGIC + struct.pack("<Q", len(hb)) + hb)
        for (_, arr), off in zip(out, offs):
            f.seek(off)
            f.write(np.asarray(arr).tobytes())
    tmp.rename(a.dst)
    print(f"{a.dst}: {end / 1e9:.3f} GB ({saved / 1e9:.3f} GB saved)")


if __name__ == "__main__":
    main()
