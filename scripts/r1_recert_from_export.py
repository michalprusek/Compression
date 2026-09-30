"""Rebuild the certification battery from the per-query exports shipped with the artifact.

runs/r1_cert/per_query/<cell>__<method>.csv.gz holds, per battery cell, the paired per-query
nDCG@10 of the uncompressed and the compressed index (written by scripts/r1_cert_tests.py under
BENCH_CERT_EXPORT). This script re-runs the same one-sided sign-flip non-inferiority test
(bench.mvcomp.knee via r1_cert_tests.noninferiority; margin 0.01, seed 0) on those files and
compares every p and deficit with runs/r1_cert/noninferiority.json, so a reader without the
run directories can check the battery rather than trust it.

    BENCH_CERT_NPERM=100000 python scripts/r1_recert_from_export.py          # exact rebuild
    BENCH_CERT_NPERM=10000  python scripts/r1_recert_from_export.py --quick  # ~10 min sanity pass
"""
import csv, glob, gzip, json, os, sys
from pathlib import Path

sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from r1_cert_tests import noninferiority  # noqa: E402


def main() -> None:
    quick = "--quick" in sys.argv
    shipped = json.loads(Path("runs/r1_cert/noninferiority.json").read_text())
    files = sorted(glob.glob("runs/r1_cert/per_query/*.csv.gz"))
    if not files:
        raise SystemExit("no exports under runs/r1_cert/per_query/")
    n_perm = int(os.environ.get("BENCH_CERT_NPERM", 10_000))
    mism, n = [], 0
    for f in files:
        cell = Path(f).name[:-len(".csv.gz")].replace("__", "/")
        full, meth = {}, {}
        with gzip.open(f, "rt") as fh:
            for r in csv.DictReader(fh):
                full[r["query_uid"]] = float(r["ndcg10_full"]); meth[r["query_uid"]] = float(r["ndcg10_compressed"])
        rec = noninferiority(full, meth, n_perm=n_perm)
        ref = shipped.get(cell)
        n += 1
        if ref is None:
            mism.append((cell, "not in shipped battery")); continue
        d_ok = abs(rec["mean_deficit"] - ref["mean_deficit"]) < 1e-6
        # The export rounds each score to 6 decimals; at 10^5 flips that moves at most one
        # flip whose statistic ties the observed mean to within ~1e-7 (7 of 322 cells, all at
        # p > 0.2). So the exact rebuild allows one flip, i.e. 1 / (n_perm + 1) in p.
        tol = 1.0 / (n_perm + 1) + 1e-12
        p_ok = (abs(rec["p"] - ref["p"]) <= tol) if not quick else (abs(rec["p"] - ref["p"]) < 0.01 or (rec["p"] <= 2e-4 and ref["p"] <= 2e-4))
        if not (d_ok and p_ok):
            mism.append((cell, f"deficit {rec['mean_deficit']:+.5f} vs {ref['mean_deficit']:+.5f}, p {rec['p']:.2e} vs {ref['p']:.2e}"))
    print(f"{n} cells rebuilt at n_perm={n_perm}; {len(mism)} mismatch(es)"
          + (" (quick mode: p compared to 0.01)" if quick else ""))
    for c, why in mism[:20]:
        print("  ", c, why)
    if mism and not quick:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
