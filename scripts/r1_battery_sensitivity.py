#!/usr/bin/env python3
"""Which corrected certificates would demote if the certification battery grew?

The paper corrects across the whole battery with Bonferroni, so the threshold is 0.05/N and
EVERY certificate depends on N. Adding an encoder therefore does not only add rows: it can
silently demote an existing corrected certificate to nominal-only, changing a superscript in
Table 2 on a row nobody touched. That is a footgun in a campaign that adds two encoders, and
it is much better known before the runs land than discovered while reading the new table.

The paper's own defence is that the p-values are bimodal -- most corrected tests sit at the
permutation floor, far below any plausible threshold -- so this script quantifies exactly how
much of that defence is real and names the exceptions.

    python scripts/r1_battery_sensitivity.py               # against a few plausible new sizes
    python scripts/r1_battery_sensitivity.py --new-n 187   # against a specific one
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CERT = Path("runs/r1_cert/noninferiority.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert", default=str(CERT))
    ap.add_argument("--new-n", type=int, nargs="*", default=[160, 180, 200, 220],
                    help="hypothetical battery sizes to test the current certificates against")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    d = json.loads(Path(args.cert).read_text())
    tests = {k: v for k, v in d.items() if isinstance(v, dict) and "p" in v}
    n = len(tests)
    if not n:
        print(f"no tests with a p-value in {args.cert}", file=sys.stderr)
        return 1
    thr = 0.05 / n
    corrected = sorted(((v["p"], k) for k, v in tests.items() if v["p"] < thr))
    print(f"battery {n} tests; Bonferroni 0.05/{n} = {thr:.3e}; "
          f"{len(corrected)} corrected certificates")

    # The bimodality the paper leans on, made explicit: how much headroom each corrected
    # certificate has, in multiples of the current threshold.
    floor = sum(1 for p, _ in corrected if p <= 1e-5)
    print(f"  at the 1e-5 permutation floor: {floor} of {len(corrected)} "
          f"({100*floor/len(corrected):.0f}%)")

    report = {"n_now": n, "threshold_now": thr, "n_corrected_now": len(corrected),
              "at_permutation_floor": floor, "scenarios": {}}
    for new_n in args.new_n:
        new_thr = 0.05 / new_n
        demote = [(p, k) for p, k in corrected if p >= new_thr]
        report["scenarios"][new_n] = {
            "threshold": new_thr,
            "n_corrected": len(corrected) - len(demote),
            "demotes": [{"test": k, "p": p} for p, k in demote],
        }
        print(f"\nbattery -> {new_n} (threshold {new_thr:.3e}): "
              f"{len(corrected)} -> {len(corrected) - len(demote)} corrected")
        for p, k in demote:
            print(f"    DEMOTES to nominal: {k}  p={p:.3e}")
        if not demote:
            print("    none demote")

    # The margin-sitter, whatever it is: the smallest-headroom corrected certificate is the one
    # to watch, and naming it costs nothing.
    if corrected:
        p, k = corrected[-1]
        print(f"\nsmallest headroom: {k} at p={p:.3e}, which demotes once the battery "
              f"exceeds {int(0.05/p)} tests")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=1))
        print(f"-> {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
