"""Build the R1 scale-ladder manifest: a FIXED query set whose gold pages fit a budget,
plus nested, seeded, subset-stratified distractor samples at each ladder size.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_build_ladder.py \
        --dataset vidore_v3 --languages english --sizes 500 2000 8000 19000 \
        --seeds-per-size 3 3 1 1 --gold-budget 300
"""

import argparse
import json

import numpy as np


def build_ladder(corpus_df, qrels_df, query_uids_pool, sizes, seeds, gold_budget, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    order = list(query_uids_pool)
    rng.shuffle(order)
    golds_by_q = qrels_df.groupby("query_uid")["doc_id"].apply(set).to_dict()
    chosen, golds = [], set()
    for uid in order:
        g = golds_by_q.get(uid, set())
        if len(golds | g) > gold_budget:
            continue
        chosen.append(str(uid))
        golds |= g
    # Normalize to plain python str: doc_id/query_uid values round-tripped through
    # numpy (np.random.Generator.choice, pandas .to_numpy()) can come back as numpy
    # str_ scalars depending on the underlying dtype; json.dumps in main() below
    # requires plain str, and mixing types would make set/equality bookkeeping
    # across nested points fragile. Normalize once here and again whenever a new
    # doc_id enters `pages` below.
    golds = {str(d) for d in golds}
    non_gold = corpus_df[~corpus_df["doc_id"].isin(golds)]
    points = {}
    for si, size in enumerate(sorted(sizes)):
        n_seeds = seeds[si] if si < len(seeds) else 1
        # Every ladder point must build at least seed s0, otherwise a size whose
        # requested count is 0 (e.g. a seeds-per-size list shorter than sizes,
        # padded/aligned oddly) would leave points[str(size)] empty and break the
        # nesting invariant for later, larger sizes that extend "s0" of this one.
        n_seeds = max(n_seeds, 1)
        points[str(size)] = {}
        for s in range(n_seeds):
            need = size - len(golds)
            assert need >= 0, f"size {size} < gold count {len(golds)}"
            # nested: extend the previous (smaller) point for the same seed
            prev_sizes = [p for p in points if int(p) < size and f"s{s}" in points[p]]
            base = set(points[max(prev_sizes, key=int)][f"s{s}"]) - golds if prev_sizes else set()
            pool = non_gold[~non_gold["doc_id"].isin(base)]
            srng = np.random.default_rng(rng_seed * 10_007 + s * 101 + size)
            take = need - len(base)
            # stratified by subset, proportional to subset size in the pool
            picks = []
            for sub, grp in pool.groupby("subset"):
                k = round(take * len(grp) / len(pool))
                k = min(k, len(grp))
                picks += list(srng.choice(grp["doc_id"].to_numpy(), size=k, replace=False))
            while len(picks) < take:  # rounding remainder
                extra = pool[~pool["doc_id"].isin(picks)]["doc_id"].to_numpy()
                picks.append(srng.choice(extra))
            pages = (
                sorted(str(d) for d in golds)
                + sorted(str(d) for d in base)
                + sorted(str(d) for d in picks[:take])
            )
            points[str(size)][f"s{s}"] = pages
    return {"queries": chosen, "gold_pages": sorted(golds), "points": points}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--languages", default="english")
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--seeds-per-size", type=int, nargs="+", required=True)
    ap.add_argument("--gold-budget", type=int, default=300)
    a = ap.parse_args()

    from bench import paths
    from bench.schema import load_corpus, load_qrels, load_queries

    corpus = load_corpus(a.dataset)
    queries = load_queries(a.dataset, a.languages.split(","))
    qrels = load_qrels(a.dataset)
    qrels = qrels[qrels["query_uid"].isin(set(queries["query_uid"]))]
    lad = build_ladder(corpus, qrels, queries["query_uid"].tolist(),
                       a.sizes, a.seeds_per_size, a.gold_budget)
    out = paths.INDEX_DIR / a.dataset / "_r1_ladder.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lad))
    print(f"{len(lad['queries'])} queries, {len(lad['gold_pages'])} golds -> {out}")


if __name__ == "__main__":
    main()
