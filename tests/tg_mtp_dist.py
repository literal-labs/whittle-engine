#!/usr/bin/env python3
"""Sampled MTP is exact in distribution: compare the token distributions at the first few generated
positions of N draws with MTP against N draws without, beside a plain-against-plain null of the
same size ("A sampled path is exact in distribution").

Usage: tg_mtp_dist.py <tg_cli> <model.whittlebin> <n_draws> <mtp_k> <positions> -- <tg_cli args...>
Each arm is one tg_cli --draws run; the null uses a disjoint seed range.
"""
import collections
import json
import math
import subprocess
import sys


def run(cli, model, n, k, seed0, extra):
    out = subprocess.run([cli, model, "--metal", "--draws", str(n), "--seed0", str(seed0), "--mtp", str(k)] + extra,
                         capture_output=True, text=True, check=True)
    print(out.stderr.strip().splitlines()[-1], file=sys.stderr)
    return [json.loads(line) for line in out.stdout.splitlines() if line.startswith("[")]


def chi2_p(a, b):
    """Two-sample chi-square homogeneity test over the union of categories (pooling rare ones)."""
    ca, cb = collections.Counter(a), collections.Counter(b)
    na, nb = len(a), len(b)
    cats = sorted(set(ca) | set(cb), key=lambda c: -(ca[c] + cb[c]))
    # pool categories with expected count < 5 into one
    rows, pool_a, pool_b = [], 0, 0
    for c in cats:
        tot = ca[c] + cb[c]
        if tot * min(na, nb) / (na + nb) < 5:
            pool_a += ca[c]; pool_b += cb[c]
        else:
            rows.append((ca[c], cb[c]))
    if pool_a + pool_b:
        rows.append((pool_a, pool_b))
    if len(rows) < 2:
        return 0.0, 0, 1.0
    stat = 0.0
    for x, y in rows:
        t = x + y
        ea, eb = t * na / (na + nb), t * nb / (na + nb)
        stat += (x - ea) ** 2 / ea + (y - eb) ** 2 / eb
    df = len(rows) - 1
    # survival function of chi-square via regularized gamma (series)
    def gammainc_upper(s, x):
        if x <= 0:
            return 1.0
        # use continued fraction for large x, series for small
        if x < s + 1:
            term = 1.0 / s; tot = term; n = 1
            while True:
                term *= x / (s + n); tot += term; n += 1
                if term < tot * 1e-12: break
            return 1.0 - tot * math.exp(-x + s * math.log(x) - math.lgamma(s))
        b = x + 1 - s; c = 1e300; d = 1 / b; h = d
        for i in range(1, 10000):
            an = -i * (i - s); b += 2
            d = an * d + b; d = 1 / d if d else 1e300
            c = b + an / c
            de = d * c; h *= de
            if abs(de - 1) < 1e-12: break
        return h * math.exp(-x + s * math.log(x) - math.lgamma(s))
    return stat, df, gammainc_upper(df / 2, stat / 2)


def tv(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    return 0.5 * sum(abs(ca[c] / len(a) - cb[c] / len(b)) for c in set(ca) | set(cb))


def main():
    cli, model, n, k, positions = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    extra = sys.argv[sys.argv.index("--") + 1:]
    plain = run(cli, model, n, 0, 1, extra)
    mtp = run(cli, model, n, k, 1, extra)
    null = run(cli, model, n, 0, 1_000_000, extra)
    print(f"{n} draws per arm, MTP k={k}; per position: TV(plain, mtp) vs TV(plain, null); chi-square p")
    worst = 1.0
    for p in range(positions):
        a = [d[p] for d in plain if len(d) > p]
        b = [d[p] for d in mtp if len(d) > p]
        c = [d[p] for d in null if len(d) > p]
        _, df, pm = chi2_p(a, b)
        _, _, pn = chi2_p(a, c)
        worst = min(worst, pm)
        print(f"  pos {p}: distinct {len(set(a) | set(b))}, TV mtp {tv(a, b):.3f} null {tv(a, c):.3f}, "
              f"p mtp {pm:.3f} (df {df}), p null {pn:.3f}")
    # whole-sequence prefix identity (sanity): MTP with the same seed is not expected to match tokens
    print(f"min p over positions (MTP vs plain): {worst:.3f}")


if __name__ == "__main__":
    main()
