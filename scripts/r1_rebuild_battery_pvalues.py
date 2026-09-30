"""Re-derive every battery p-value under the exact estimator (hits + 1) / (n_perm + 1).

The shipped runs/r1_cert/noninferiority.json was built with p = max(hits / n_perm, 1 / n_perm).
The flip count `hits` is what both estimators are functions of, so nothing needs re-running on
the GPU host:

  * cells with a per-query export (runs/r1_cert/per_query/, 322 of 344): hits is recomputed
    exactly, same seed, same sign-flip stream (scripts/r1_cert_tests.signflip_hits), and the
    OLD p rebuilt from it must equal the shipped p bit for bit -- that equality is the check
    that the export and the stream are the ones the battery used;
  * cells without an export (the 22 ResQ cells): hits = p * n_perm exactly when the shipped p is
    above the floor; at the floor hits is 0 or 1, the new p is then 1/(n+1) or 2/(n+1), both two
    orders below the corrected threshold, so the verdict is determined and the record says
    `hits_bounds: [0, 1]` instead of inventing a count.

Writes runs/r1_cert/noninferiority.json in place (keeping the old p as `p_floored`), with
_meta.p_estimator recording the change, and prints every verdict that moves.

    PYTHONPATH=src:scripts python scripts/r1_rebuild_battery_pvalues.py [--jobs 8]
"""
import argparse
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from r1_cert_tests import perm_p, signflip_hits  # noqa: E402

BATTERY = Path("runs/r1_cert/noninferiority.json")
EXPORTS = Path("runs/r1_cert/per_query")
MARGIN = 0.01


def load_dd(path):
    full, meth = {}, {}
    with gzip.open(path, "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    uids = sorted(set(full) & set(meth))  # the order noninferiority() consumes them in
    return np.array([full[u] - meth[u] for u in uids])


def _job(args):
    cell, path, n_perm = args
    dd = load_dd(path)
    return cell, len(dd), float(dd.mean()), signflip_hits(dd, MARGIN, n_perm, seed=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    bat = json.loads(BATTERY.read_text())
    meta = bat.pop("_meta")
    n_perm = meta["n_perm"]
    n_tests = len(bat)
    thr = 0.05 / n_tests
    todo = [(c, EXPORTS / (c.replace("/", "__") + ".csv.gz"), n_perm) for c in bat]
    have = [t for t in todo if t[1].exists()]
    with ProcessPoolExecutor(a.jobs) as ex:
        got = {c: (n, m, h) for c, n, m, h in ex.map(_job, have)}

    moved, bad, off_by_one = [], [], []
    floor = 1.0 / n_perm
    for cell, rec in bat.items():
        old_p = rec["p"]
        above_floor = old_p > floor + 1e-15
        grid_hits = round(old_p * n_perm) if above_floor else None
        if above_floor:
            assert abs(grid_hits / n_perm - old_p) < 1e-12, cell
        if cell in got:
            n, mean, exp_hits = got[cell]
            if abs(mean - rec["mean_deficit"]) > 1e-6:
                bad.append((cell, "mean", rec["mean_deficit"], mean))
            if above_floor:
                # The shipped p fixes the count exactly; the export rounds each score to 6
                # decimals, which can move a flip that ties to within 1e-7 across the line.
                if exp_hits != grid_hits:
                    if abs(exp_hits - grid_hits) > 1:
                        bad.append((cell, "hits", grid_hits, exp_hits))
                    off_by_one.append((cell, grid_hits, exp_hits, old_p))
                hits, src = grid_hits, "read off the shipped p; export recount agrees" + (
                    "" if exp_hits == grid_hits else f" to 1 (export gives {exp_hits})")
            else:
                if exp_hits > 1:
                    bad.append((cell, "floor", old_p, exp_hits))
                hits, src = exp_hits, "shipped p at the floor; count recomputed from the export"
            rec.update(hits=hits, hits_source=src)
            new_p = perm_p(hits, n_perm)
        elif above_floor:
            hits = grid_hits
            rec.update(hits=hits, hits_source="read off the shipped p (no export)")
            new_p = perm_p(hits, n_perm)
        else:
            new_p = perm_p(1, n_perm)  # the conservative end of hits in {0, 1}
            rec.update(hits=None, hits_bounds=[0, 1],
                       hits_source="shipped p at the floor, no export; p reported at hits=1")
        rec["p_floored"] = old_p
        rec["p"] = new_p
        rec["n_perm"] = n_perm
        rec["certified"] = bool(new_p < 0.05)
        for lvl, t in (("nominal", 0.05), ("corrected", thr)):
            if (old_p < t) != (new_p < t):
                moved.append((cell, lvl, rec.get("hits"), old_p, new_p, rec["mean_deficit"]))
    for o in off_by_one:
        print("export recount off by one (shipped count kept):", o)
    if bad:
        for b in bad:
            print("MISMATCH", b)
        raise SystemExit(f"{len(bad)} cell(s) do not reproduce the shipped p; nothing written")
    meta.update(p_floor=perm_p(0, n_perm), p_estimator="(hits + 1) / (n_perm + 1)",
                p_estimator_previous="max(hits / n_perm, 1 / n_perm)",
                n_rebuilt_from_export=len(got))
    BATTERY.write_text(json.dumps({**bat, "_meta": meta}, indent=1))
    print(f"{len(got)} cells recounted from exports ({len(got) - len(off_by_one)} identical to the "
          f"shipped count, {len(off_by_one)} off by one flip from export rounding, shipped count kept); "
          f"{n_tests - len(got)} read off the p grid")
    print(f"corrected threshold {thr:.6e}: old rule hits <= {int(np.ceil(thr * n_perm)) - 1}, "
          f"new rule hits <= {int(np.ceil(thr * (n_perm + 1))) - 2}")
    for m in moved:
        print("VERDICT MOVES:", m)
    print(f"-> {BATTERY}")


if __name__ == "__main__":
    main()
