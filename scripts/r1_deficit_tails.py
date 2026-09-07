"""What the mean deficit hides: the tail of the per-query loss on every certified cell.

The certificate bounds a MEAN. A reviewer's standard objection is that a mean inside the margin
can sit on top of a handful of queries the compression destroyed, and that a deployment feels
those, not the average. The objection is answerable from data already shipped: the per-query
export written by r1_cert_tests.py under BENCH_CERT_EXPORT holds the paired nDCG@10 for every
query of every battery cell, in the order the test consumed them.

For each cell this reports the mean deficit (which must reproduce the battery's, and is asserted
to), the 95th percentile of the per-query deficit, the worst single query, and the share of
queries the compression moved at all. The interesting statistic is the LAST one: if most queries
are untouched and the mean is carried by a few, the tail objection has teeth; if the deficit is
spread thin, it does not.

Writes runs/r1_cert/deficit_tails.json. No new measurement, no GPU.
"""
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

PQ = Path("runs/r1_cert/per_query")
BATTERY = Path("runs/r1_cert/noninferiority.json")
OUT = Path("runs/r1_cert/deficit_tails.json")

# Cells the prose may quote: the headline certificate, the Apache operating points, and the
# manipulation. Everything else is still computed and written; these are only printed loudly.
HEADLINE = ["ce-19k/bin", "ts8-19k/ss8", "ts8-19k/eq2", "wide19k/eq2", "wide19k/eq3",
            "c4b-19k/bin", "nr-19k/bin", "d128-19k/bin", "cs-19k/bin"]


def percentile(xs, q):
    """Linear-interpolated percentile on a sorted copy; q in [0, 100]."""
    if not xs:
        return None
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def read_cell(path):
    """Per-query deficits d_q = full - compressed, positive when compression hurt."""
    with gzip.open(path, "rt") as fh:
        rows = list(csv.DictReader(fh))
    return [float(r["ndcg10_full"]) - float(r["ndcg10_compressed"]) for r in rows]


def main():
    batt = {k: v for k, v in json.load(open(BATTERY)).items() if not k.startswith("_")}
    out = {}
    mismatches = []
    for path in sorted(PQ.glob("*.csv.gz")):
        cell = path.name[: -len(".csv.gz")].replace("__", "/")
        d = read_cell(path)
        if not d:
            continue
        m = mean(d)
        rec = batt.get(cell)
        if rec is not None:
            # The export must reproduce the battery's own mean, or the two artifacts describe
            # different runs and nothing below can be quoted. Report, do not silently continue.
            if abs(m - rec["mean_deficit"]) > 1e-6 or len(d) != rec["n"]:
                mismatches.append((cell, m, rec["mean_deficit"], len(d), rec["n"]))
        moved = [x for x in d if abs(x) > 1e-9]
        hurt = [x for x in d if x > 1e-9]
        out[cell] = {
            "n": len(d), "mean": m,
            "p95": percentile(d, 95), "p99": percentile(d, 99), "max": max(d),
            "share_moved": len(moved) / len(d), "share_hurt": len(hurt) / len(d),
            "mean_over_hurt": mean(hurt) if hurt else 0.0,
            "certified": (rec or {}).get("p"),
        }

    OUT.write_text(json.dumps(out, indent=1))
    if mismatches:
        print("!! export does not reproduce the battery on these cells:")
        for c, a, b, na, nb in mismatches:
            print(f"   {c}: export mean {a:.6f} n={na} vs battery {b:.6f} n={nb}")
    else:
        print(f"all {len(out)} exported cells reproduce the battery's mean and n\n")

    print(f"{'cell':22s} {'n':>6s} {'mean':>9s} {'p95':>9s} {'max':>7s} "
          f"{'moved':>7s} {'hurt':>7s} {'mean|hurt':>10s}")
    for cell in HEADLINE:
        r = out.get(cell)
        if r is None:
            print(f"{cell:22s}  -- not exported --")
            continue
        print(f"{cell:22s} {r['n']:6d} {r['mean']:9.4f} {r['p95']:9.4f} {r['max']:7.3f} "
              f"{r['share_moved']:6.1%} {r['share_hurt']:6.1%} {r['mean_over_hurt']:10.4f}")

    # The population statement the prose can make: over every CERTIFIED cell, how large the
    # 95th percentile gets.
    cert = [(c, r) for c, r in out.items() if r["certified"] is not None and r["certified"] < 0.05 / len(batt)]
    cert.sort(key=lambda kv: -kv[1]["p95"])
    print(f"\n{len(cert)} corrected certificates with an export; worst five by p95:")
    for c, r in cert[:5]:
        print(f"   {c:22s} p95={r['p95']:.4f}  mean={r['mean']:.4f}  max={r['max']:.3f}")
    print(f"   p95 <= {max(r['p95'] for _, r in cert):.4f} on all {len(cert)}; "
          f"median p95 {sorted(r['p95'] for _, r in cert)[len(cert) // 2]:.4f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
