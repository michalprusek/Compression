"""Stamp a certification battery with the permutation count it was actually built at.

r1_cert_tests now records `_meta.n_perm`, but a battery built before that change carries no
such record, and the paper's 10^5 claim then rests on nobody having forgotten an environment
variable. Rerunning purely to write metadata costs hours, so instead: read the count OUT of the
battery.

LEGACY FORMAT ONLY. Batteries built before 2026-09-30 used p = max(hits / n_perm, 1 / n_perm), so
every p in such a file is an integer multiple of 1/n_perm and the count is recoverable from the
grid. Current batteries use (hits + 1) / (n_perm + 1) and record `hits` and `n_perm` per test
(scripts/r1_cert_tests.perm_p); they carry _meta and this script leaves them alone.

WHAT THIS CANNOT SEE. If some tests ran at 10^4 and others at 10^5, the 10^4 p-values are still
multiples of 1e-5, so the mix passes. The check catches a floor that is not 1/integer and
p-values off the implied grid (a count that is not a divisor, a hand-edited file); it does not
certify that one count produced every test. Only the build recording its own count does that,
which is why r1_cert_tests now writes _meta and this script is for batteries built before it.

The stamp records that it was inferred, so a reader can tell a measured record from a
reconstructed one.

    PYTHONPATH=src:scripts python scripts/r1_stamp_battery.py runs/r1_cert/noninferiority.json
    PYTHONPATH=src:scripts python scripts/r1_stamp_battery.py <file> --expect 100000
"""

import argparse
import json
from fractions import Fraction
from pathlib import Path


def infer_n_perm(ps: list[float]) -> int:
    """The permutation count implied by a set of p-values, or raise if they imply none.

    The floor is the smallest p present; every other p must be an integer multiple of it, to
    within the rounding of a float that came from a division by n_perm.
    """
    if not ps:
        raise SystemExit("no p-values in the file")
    floor = min(ps)
    if floor <= 0:
        raise SystemExit(f"smallest p is {floor}; a permutation p-value is floored at 1/n_perm")
    n = round(1 / floor)
    off_grid = [p for p in ps if abs(p * n - round(p * n)) > 1e-6]
    if off_grid:
        raise SystemExit(
            f"p-values are not all multiples of the observed floor {floor:g} (n_perm={n:,}): "
            f"{len(off_grid)} off-grid, e.g. {sorted(off_grid)[:3]}. They did not come from a "
            "single permutation count, so this file cannot be stamped."
        )
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--expect", type=int, default=None,
                    help="fail unless the inferred count matches this")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    p = Path(a.path)
    d = json.loads(p.read_text())
    tests = {k: v for k, v in d.items() if not k.startswith("_")}
    ps = [v["p"] for v in tests.values() if "p" in v]
    n = infer_n_perm(ps)
    at_floor = sum(1 for x in ps if x == min(ps))
    print(f"{len(tests)} tests; observed p-floor {min(ps):g} ({at_floor} tests at it) "
          f"-> n_perm = {n:,}")
    print(f"  every p is a multiple of 1/{n:,}: {Fraction(1, n)}")

    if a.expect is not None and n != a.expect:
        raise SystemExit(f"inferred {n:,} but --expect {a.expect:,}")
    if d.get("_meta", {}).get("n_perm"):
        print(f"  already stamped with n_perm={d['_meta']['n_perm']:,}; leaving it alone")
        return 0
    if a.dry_run:
        print("  --dry-run: nothing written")
        return 0
    d["_meta"] = {"n_perm": n, "p_floor": 1.0 / n, "n_tests": len(tests),
                  "n_perm_source": "inferred from the p-value grid, not recorded at build time"}
    p.write_text(json.dumps(d, indent=1))
    print(f"  stamped {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
