"""Recompute the convention-vs-certificate counts the paper quotes, from the ledger.

These six counts are the paper's headline statistic about its instrument ("the convention
accepts N of M and we refuse K"), and until now no committed code produced them: they were
taken by hand on a ledger that has since been rebuilt, and the selection was not recorded.
That is exactly the property a claim about reproducibility must not lack, so here it is.

THE SELECTION, and why each clause is there:
  * method != "full"            -- the reference index is not a compressed configuration.
  * not dense*/fde*             -- those are baselines from other families, not recipes we
                                   compress; counting them would inflate both sides.
  * deduplicated on (model, dataset, point, method, tag_suffix) -- the ledger carries repeated
                                   rows for some cells, and a duplicate is not new evidence.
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


def select(rows, keep):
    seen, out = set(), []
    for r in rows:
        if r["method"] == "full" or r["method"].startswith(("dense", "fde")):
            continue
        if not keep(r):
            continue
        k = (r["model"], r["dataset"], r["point"], r["method"], r["tag_suffix"])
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
    print(f"\n{name}")
    print(f"  configurations selected      {len(sel):5d}"
          f"   ({len(sel) - len(tested)} of them never tested, excluded below)")
    print(f"  tested configurations        {len(tested):5d}   over {recipes} distinct recipes")
    print(f"  convention finds no diff.    {len(ns):5d}   ({100*len(ns)/len(tested):.1f}%)")
    print(f"  of those, we refuse          {len(refused):5d}"
          f"   ({ref_recipes} distinct recipes)")
    print(f"  of those, deficit > margin   {len(over):5d}   (no extra data would rescue them)")
    if refused:
        worst = max(refused, key=lambda r: num(r["mean_diff"]) or 0)
        print(f"  worst loss waved through     {100*(num(worst['mean_diff']) or 0):.1f} nDCG points"
              f"   ({worst['model']}/{worst['method']} @ {worst['point']})")
    return len(tested), len(ns), len(refused), len(over)


def main():
    rows = list(csv.DictReader(LEDGER.open()))
    tally("SIZE SWEEP (vidore_v3, seven nested points)",
          select(rows, lambda r: r["dataset"] == "vidore_v3" and r["point"] in DEEP_POINTS))
    _, _, hi_ref, _ = tally("HIGH-POWER SET (2,419-query ViDoRe at 19k/40k/150k, plus MMDocIR)",
                            select(rows, lambda r: (r["dataset"], r["point"]) in HIGH_CELLS))
    print("\nThe high-power refusal count is the one the paper got wrong: it is "
          f"{hi_ref}, not 3.\nThe three it reported were rows with no test result at all.")


if __name__ == "__main__":
    main()
