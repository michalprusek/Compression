"""Score the pre-registered truncation-ladder predictions mechanically.

Reads runs/r1_cert/doseresp_<stem>.json for each ladder (written by scripts/r1_gen_doseresp.py
--model ...) and applies the three predictions of PREREGISTRATION_trunc_ladders.md verbatim:

  P1  the binarization deficit is non-decreasing as width shrinks, up to +-0.002 between
      adjacent rungs;
  P2  every rung below 59% usable width has a deficit below 0.01, every rung above 67% a
      deficit above 0.01 (the margin is crossed inside the band);
  P3  the 128 rung loses more than 0.01.

Writes runs/r1_cert/trunc_ladders_eval.json with, per checkpoint, the rungs, each prediction's
verdict and the rung(s) that falsify it. No threshold here is adjustable from the command line.
"""
import json
from pathlib import Path

BAND_LO, BAND_HI, MARGIN, TOL = 59.0, 67.0, 0.01, 0.002
LADDERS = {"nemoret-colembed-3b-v1": "doseresp_nemoret",
           "nemoret-colembed-1b-v1": "doseresp_nemoret1b",
           "nemotron-colembed-v2-4b": "doseresp_colembed4b",
           # ColEmbed's own ladder, re-scored by the same rule as a sanity anchor (it calibrated
           # the band, so P2 must hold on it by construction)
           "nemotron-colembed-v2-8b": "doseresp"}


def evaluate(rows):
    rows = sorted(rows, key=lambda r: -r["width"])            # native width first
    p1_bad = [(a["width"], b["width"]) for a, b in zip(rows, rows[1:])
              if b["deficit"] < a["deficit"] - TOL]
    p2_bad = [r["width"] for r in rows
              if (r["usable_width_pct"] < BAND_LO and r["deficit"] >= MARGIN)
              or (r["usable_width_pct"] > BAND_HI and r["deficit"] < MARGIN)]
    r128 = [r for r in rows if r["width"] == 128]
    p3 = bool(r128) and r128[0]["deficit"] > MARGIN
    # where the margin is crossed, in usable width, read off adjacent rungs
    crossing = None
    for a, b in zip(rows, rows[1:]):
        if a["deficit"] < MARGIN <= b["deficit"]:
            crossing = (a["usable_width_pct"], b["usable_width_pct"])
            break
    # Where the crossing bracket sits relative to the 59-67% band. "inside" needs BOTH bracketing
    # rungs inside the band; a bracket that spans an edge is named as such, because a crossing
    # between a rung at 48.8% and one at 59.5% happened mostly below the band, whatever P2 says
    # (P2 constrains only rungs outside the band, so it is silent on such a bracket).
    if crossing is None:
        rel = None
    elif BAND_LO <= crossing[0] and crossing[1] <= BAND_HI:
        rel = "inside"
    elif crossing[1] < BAND_LO:
        rel = "below"
    elif crossing[0] > BAND_HI:
        rel = "above"
    elif crossing[0] < BAND_LO:
        rel = "straddles the lower edge"
    else:
        rel = "straddles the upper edge"
    return {"rungs": [{k: r[k] for k in ("width", "usable_width_pct", "deficit", "ndcg_full",
                                          "ndcg_compressed")} for r in rows],
            "crossing_relative_to_band": rel,
            "P1_monotone": not p1_bad, "P1_violations": p1_bad,
            "P2_band": not p2_bad, "P2_violations": p2_bad,
            "P3_128_is_narrow": p3,
            "crossing_usable_width": crossing,
            "crossing_inside_band": (crossing is not None and
                                     crossing[0] <= BAND_HI and crossing[1] >= BAND_LO)}


def main() -> None:
    out = {}
    for model, stem in LADDERS.items():
        p = Path(f"runs/r1_cert/{stem}.json")
        if not p.exists():
            out[model] = {"error": f"{p} missing"}
            continue
        out[model] = evaluate(json.loads(p.read_text())["rows"])
    Path("runs/r1_cert/trunc_ladders_eval.json").write_text(json.dumps(out, indent=1))
    for model, r in out.items():
        if "error" in r:
            print(f"{model}: {r['error']}"); continue
        print(f"{model}: P1 {'holds' if r['P1_monotone'] else 'FAILS ' + str(r['P1_violations'])}; "
              f"P2 {'holds' if r['P2_band'] else 'FAILS at widths ' + str(r['P2_violations'])}; "
              f"P3 {'holds' if r['P3_128_is_narrow'] else 'FAILS'}; crossing {r['crossing_usable_width']} ({r['crossing_relative_to_band']})")
        for g in r["rungs"]:
            print(f"   d={g['width']:5d} usable={g['usable_width_pct']:5.1f}% "
                  f"full={g['ndcg_full']:.4f} bin={g['ndcg_compressed']:.4f} deficit={g['deficit']:+.4f}")


if __name__ == "__main__":
    main()
