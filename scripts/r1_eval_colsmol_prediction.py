"""Score the pre-registered ColSmol prediction mechanically, from the battery.

Reads runs/r1_cert/PREREGISTRATION_colsmol.md only to echo the filed verdicts (it never edits
it) and runs/r1_cert/noninferiority.json for the cells the RULE fixed: cs-19k/{bin, eq3, eq2,
eq1, pool50, pcapq64m16, ss8, ss16, ss32} and slides-cs/{bin, eq3, pool50, pool33, pool25}.
Applies the RULE's definitions verbatim:

  NARROW  = 8x binarization does NOT certify on ViDoRe 19k, and EigQ-3 at 2.7x does;
  WIDE    = 8x binarization certifies under Bonferroni correction on ViDoRe 19k;
  ordering: deficit(eq3) < deficit(eq2) < deficit(eq1);
  slides  : the same regime as on ViDoRe (pooling and margin-sitters may lapse).

Writes runs/r1_cert/colsmol_prediction_eval.json.
"""
import json
import re
from pathlib import Path

BATTERY = Path("runs/r1_cert/noninferiority.json")
PRED = Path("runs/r1_cert/PREREGISTRATION_colsmol.md")


def main() -> None:
    j = json.loads(BATTERY.read_text())
    cells = {k: v for k, v in j.items() if k != "_meta"}
    thr = 0.05 / len(cells)
    filed = PRED.read_text()
    r1 = re.search(r"## R1, usable width: (\w+)", filed).group(1)
    r2 = re.search(r"## R2, mean-direction share: (\w+)", filed).group(1)
    primary = re.search(r"tested by R2: \*\*(\w+)\*\*", filed).group(1)

    def cell(name):
        c = cells.get(name)
        return None if c is None else {"deficit": c["mean_deficit"], "p": c["p"],
                                       "certified": bool(c["certified"]),
                                       "corrected": bool(c["p"] <= thr)}

    v = {m: cell(f"cs-19k/{m}") for m in ("bin", "eq3", "eq2", "eq1", "pool50", "pcapq64m16",
                                          "ss8", "ss16", "ss32")}
    s = {m: cell(f"slides-cs/{m}") for m in ("bin", "eq3", "pool50", "pool33", "pool25")}
    vid_regime = ("WIDE" if v["bin"]["corrected"] else
                  "NARROW" if (not v["bin"]["certified"] and v["eq3"]["certified"]) else "NEITHER")
    # Slides: the RULE's secondary prediction is the REGIME, read as the slides pre-registration
    # reads it for the other seven encoders (8x binarization corrected = wide, refused = narrow);
    # EigQ-3 and pooling are margin-sitters there and were allowed to lapse.
    sl_regime = ("WIDE" if s["bin"]["corrected"] else
                 "NARROW" if not s["bin"]["certified"] else "NEITHER")
    ordering = v["eq3"]["deficit"] < v["eq2"]["deficit"] < v["eq1"]["deficit"]
    band_deficit_ok = (r1 == "BAND") and (0.005 <= v["bin"]["deficit"] <= 0.015)
    out = {"family_size": len(cells), "bonferroni_threshold": thr,
           "filed": {"R1": r1, "R2": r2, "primary": primary},
           "vidore_19k": v, "slides": s,
           "vidore_regime": vid_regime, "slides_regime": sl_regime,
           "primary_prediction_holds": vid_regime == primary,
           "R1_band_deficit_prediction_holds": band_deficit_ok if r1 == "BAND" else None,
           "ordering_eq3_lt_eq2_lt_eq1": ordering,
           "slides_regime_matches_vidore": sl_regime == vid_regime,
           "largest_corrected_ratio_vidore": max(
               [r for m, r in (("eq1", 8), ("bin", 8), ("eq2", 4), ("pcapq64m16", 7),
                               ("eq3", 2.7), ("pool50", 2)) if v[m] and v[m]["corrected"]],
               default=None)}
    Path("runs/r1_cert/colsmol_prediction_eval.json").write_text(json.dumps(out, indent=1))
    print(f"family {len(cells)} (threshold {thr:.2e}); filed R1={r1} R2={r2} primary={primary}")
    print(f"ViDoRe regime {vid_regime} -> primary prediction {'HOLDS' if out['primary_prediction_holds'] else 'FAILS'}; "
          f"R1 band deficit prediction {'holds' if band_deficit_ok else 'fails'}; ordering {'holds' if ordering else 'fails'}; "
          f"slides regime {sl_regime}")
    for k, c in {**{f"cs-19k/{m}": c for m, c in v.items()}, **{f"slides-cs/{m}": c for m, c in s.items()}}.items():
        if c:
            print(f"  {k:20s} deficit={c['deficit']:+.4f} p={c['p']:.2e} "
                  f"{'CORRECTED' if c['corrected'] else ('nominal' if c['certified'] else 'refused')}")


if __name__ == "__main__":
    main()
