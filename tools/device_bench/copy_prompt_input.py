import csv
import statistics


def parse_rows(path, delimiter=","):
    rows = []
    with open(path, newline="") as f:
        for rec in csv.DictReader(f, delimiter=delimiter):
            rows.append({k.strip(): v.strip() for k, v in rec.items()})
    return rows


def numeric(rows, column):
    out = []
    for r in rows:
        try:
            out.append(float(r[column]))
        except (KeyError, ValueError):
            continue
    return out


def summarise(rows, column):
    xs = numeric(rows, column)
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "mean": statistics.fmean(xs),
        "median": statistics.median(xs),
        "min": min(xs),
        "max": max(xs),
        "stdev": statistics.pstdev(xs),
    }


def group_by(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(r.get(key, ""), []).append(r)
    return groups


def report(path, key, column):
    rows = parse_rows(path)
    lines = []
    for name, members in sorted(group_by(rows, key).items()):
        s = summarise(members, column)
        if s["n"] == 0:
            lines.append(f"{name}: no numeric values")
            continue
        lines.append(
            f"{name}: n={s['n']} mean={s['mean']:.3f} median={s['median']:.3f} "
            f"min={s['min']:.3f} max={s['max']:.3f} stdev={s['stdev']:.3f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    print(report(sys.argv[1], sys.argv[2], sys.argv[3]))
