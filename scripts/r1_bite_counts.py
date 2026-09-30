"""Recompute the convention-vs-certificate counts the paper quotes, from the ledger.

These six counts are the paper's headline statistic about its instrument ("the convention
accepts N of M and we refuse K"), and until now no committed code produced them: they were
taken by hand on a ledger that has since been rebuilt, and the selection was not recorded.
That is exactly the property a claim about reproducibility must not lack, so here it is.

THE SELECTION, and why each clause is there:
  * method != "full"            -- the reference index is not a compressed configuration.
  * not dense*/fde*             -- those are baselines from other families, not recipes we
                                   compress; counting them would inflate both sides.
  * deduplicated on (model, dataset, point, method, tag_suffix, SEED) -- the seed is part of
                                   the key because the paper counts EVALUATIONS, one per
                                   distractor draw, and reports the distinct-recipe count beside
                                   it so replicates are never passed off as configurations.
  * mean_diff non-empty         -- LOAD-BEARING. A row that was never tested carries empty
                                   mean_diff and mde, and its `sig_below_full` / `noninferior`
                                   columns then read False/False, which is indistinguishable
                                   from "the convention passed it and we refused it". Every
                                   one of the paper's claimed high-power refusals was such a
                                   row. Counting untested rows as refusals invents the very
                                   effect the paper is arguing for.

    python scripts/r1_bite_counts.py
"""
import csv
import re
from pathlib import Path

LEDGER = Path("runs/r1_frontier.csv")
DEEP_POINTS = {"500", "2000", "8000", "19000", "39600", "75000", "150000"}
HIGH_CELLS = {("vidore_v3", "all"), ("vidore_v3", "wide40k"),
              ("vidore_v3", "wide150k"), ("mmdocir", "all")}
MARGIN = 0.01


def truthy(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


# Model names that are not released encoders' recipes and must not be counted as
# configurations: prefix-truncation rungs (<model>-f<width>, the dose-response ladders of
# ColEmbed, NemoRet and 4b-v2) and full-precision substrate twins (<model>-fp16). Both were
# silently counted before 2026-09-04 (ColEmbed's six ladder rungs and five fp16-twin rows sat in
# the "high-power" population). The -d128 truncation control stays: it is a paper checkpoint.
# -pre joins them 2026-09-07: a checkpoint scored on its BACKBONE hidden states instead of
# its head's output is the converse manipulation, not a release anyone can deploy.
# Both spellings of a prefix-truncation rung. The ladder was built twice under two naming
# schemes, -f<width> and -t<width>, and configs/models/*-t2048.yaml is byte-identical to
# *-f2048.yaml apart from its name, so they are one construction. Matching only -f left four
# -t rungs counted as configurations on released encoders, which is precisely what the
# exclusion exists to prevent, and it inflated the high-power population by four.
# -int8 joins them 2026-09-30: the int8 re-encodings of the two fp16 MMDocIR caches (ColPali,
# prefix-128) are substrate twins of rows already counted; counting both would add their MMDocIR
# configurations twice. The battery itself carries the int8 result (noninferiority.json).
_NOT_A_RECIPE_MODEL = re.compile(r"-([ft]\d+|fp16|pre|int8)$")


def select(rows, keep):
    seen, out = set(), []
    for r in rows:
        if r["method"] == "full" or r["method"].startswith(("dense", "fde")):
            continue
        if _NOT_A_RECIPE_MODEL.search(r["model"]):
            continue
        if not keep(r):
            continue
        k = (r["model"], r["dataset"], r["point"], r["method"], r["tag_suffix"], r["seed"])
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out


def tally(name, sel):
    tested = [r for r in sel if (r["mean_diff"] or "").strip()]
    ns = [r for r in tested if not truthy(r["sig_below_full"])]
    refused = [r for r in ns if not truthy(r["noninferior"])]
    over = [r for r in refused if (num(r["mean_diff"]) or 0) > MARGIN]
    recipes = len({(r["model"], r["method"]) for r in tested})
    ref_recipes = len({(r["model"], r["method"]) for r in refused})
    over_recipes = len({(r["model"], r["method"]) for r in over})
    print(f"\n{name}")
    print(f"  configurations selected      {len(sel):5d}"
          f"   ({len(sel) - len(tested)} of them never tested, excluded below)")
    print(f"  tested configurations        {len(tested):5d}   over {recipes} distinct recipes")
    print(f"  convention finds no diff.    {len(ns):5d}   ({100*len(ns)/len(tested):.1f}%)")
    print(f"  of those, we refuse          {len(refused):5d}"
          f"   ({ref_recipes} distinct recipes)")
    print(f"  of those, deficit > margin   {len(over):5d}   ({over_recipes} distinct recipes)"
          "   (no extra data would rescue them)")
    if refused:
        worst = max(refused, key=lambda r: num(r["mean_diff"]) or 0)
        print(f"  worst loss waved through     {100*(num(worst['mean_diff']) or 0):.1f} nDCG points"
              f"   ({worst['model']}/{worst['method']} @ {worst['point']})")
    # The other direction, which Sec. 4 quotes and which used to be typed into the prose as
    # bare digits rather than macros: configurations the paired test calls significantly worse
    # and the equivalence test still certifies. Reported from the SAME selected population, so
    # it cannot drift from the four counts above the way a separate script would.
    worse = [r for r in tested if truthy(r["sig_below_full"])]
    rescued = [r for r in worse if truthy(r["noninferior"])]
    print(f"  paired test calls worse      {len(worse):5d}"
          f"   of which we certify {len(rescued)}")
    return len(tested), len(ns), len(refused), len(over), len(worse), len(rescued)


def margin_sensitivity(hp, deltas=(0.005, 0.01, 0.02)):
    """Certificate count at three margins, under the normal approximation the ledger stores.

    Certified iff mean_diff + 1.645/2.8016 * mde < delta, where mde is the 80%-power paired
    minimum detectable effect. Same population as the high-power tally, so the three counts and
    the tally are comparable -- they were not before: the shipped 23/48/81 came from a
    population that included FDE and untested rows.
    """
    out = []
    for d in deltas:
        n = 0
        for r in hp:
            md, mde = num(r["mean_diff"]), num(r["mde"])
            if md is not None and mde is not None and md + 1.645 / 2.8016 * mde < d:
                n += 1
        out.append((d, n))
    return out


def mde_range(rows):
    """The size sweep's minimum detectable effect, in nDCG points."""
    v = sorted(x for x in (num(r["mde"]) for r in rows) if x and x > 0)
    mid = v[len(v) // 2]
    return 100 * v[0], 100 * mid, 100 * v[-1]


def main():
    rows = list(csv.DictReader(LEDGER.open()))
    tally("SIZE SWEEP (vidore_v3, seven nested points)",
          select(rows, lambda r: r["dataset"] == "vidore_v3" and r["point"] in DEEP_POINTS))
    _, _, hi_ref, *_ = tally("HIGH-POWER SET (2,419-query ViDoRe at 19k/40k/150k, plus MMDocIR)",
                            select(rows, lambda r: (r["dataset"], r["point"]) in HIGH_CELLS))
    hp = [r for r in select(rows, lambda r: (r["dataset"], r["point"]) in HIGH_CELLS)
          if (r["mean_diff"] or "").strip()]
    print("\nMARGIN SENSITIVITY (same population, so it is comparable to the tally above)")
    for d, n in margin_sensitivity(hp):
        print(f"  delta = {d:<6} {n:4d} certificates")
    sweep = select(rows, lambda r: r["dataset"] == "vidore_v3" and r["point"] in DEEP_POINTS)
    lo, mid, hi = mde_range(sweep)
    print(f"\nSIZE-SWEEP MDE (nDCG points)   min {lo:.1f}   median {mid:.1f}   max {hi:.1f}")
    print("  Sec. 4 and Limitations both quote these; they used to say 1.3-3.1 and 'up to three")
    print("  points', which understated the sweep's worst cell threefold.")


if __name__ == "__main__":
    main()
