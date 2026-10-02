"""Clustered sign-flip sensitivity of every battery certificate.

The battery (runs/r1_cert/noninferiority.json, scripts/r1_cert_tests.py) flips one sign per
QUERY, which treats the queries as exchangeable units. Queries written about the same slide
deck or source document are not independent, so this script repeats each of the 344 tests with
one random sign per CLUSTER and reports which corrected certificates survive.

Test (identical to the battery except for the flip unit):
    d_q   = nDCG@10_full(q) - nDCG@10_compressed(q),  margin delta = 0.01
    S_c   = sum over the queries q of cluster c of (d_q - delta)
    T     = (1/n) sum_c S_c                      (= mean(d) - delta, the battery's statistic)
    T*    = (1/n) sum_c s_c S_c,  s_c = +-1 i.i.d. fair
    hits  = #{T* <= T},   p = (hits + 1) / (B + 1)      (one-sided, H0: E[d] >= delta)
    certified nominally if p < 0.05, under correction if p < 0.05 / 344.

Flips: B = 100,000 with numpy default_rng(seed 0) for every cell. A cell whose B = 1e5 estimate
is within Monte-Carlo error of the corrected threshold t = 0.05/344, i.e.
|hits/B - t| <= 3 sqrt(t (1 - t) / B), is re-run at B = 10,000,000 with an independent stream
(seed 20261001) and that p decides its verdict. This is the battery's own resolution rule
(PREREGISTRATION_mc_resolution.md) applied to the clustered counts; seeds are fixed, none is
re-picked. A cell still inside that window at B = 1e7 is flagged `unresolved`: its verdict is
the estimate's, but the flips cannot separate its p from the threshold.

Clusters (runs/r1_cert/cluster_maps/<corpus>.csv, built from each corpus's qrels and corpus
tables; columns query_uid, cluster, n_source_docs, source_docs, component):
    mmdocir            the query's source document (every query has exactly one): 313 clusters
    realmmrag_slides   the slide deck of the query's gold page (exactly one): 125 clusters
    vidore_v3          the source document of the query's relevant pages. 231 of the 2,419
                       queries have relevant pages in two or three documents; `cluster` is then
                       the document holding the highest relevance grade, ties broken by the
                       number of relevant pages and then by name: 174 clusters.
`component` is the stricter alternative for ViDoRe: documents linked by any shared query are
merged (connected components, 86 clusters), so no query straddles two clusters. It equals
`cluster` on the other two corpora. Both are reported; `cluster` is the headline, as in the
paper's wording "per slide deck or source document".

The i.i.d. columns are copied from noninferiority.json, not re-derived; `--verify-iid` re-runs
the battery's own B = 1e5 flip stream on the exports and asserts the stored hit counts.

    python scripts/r1_cert_bounds.py [--jobs 6] [--verify-iid]
Writes runs/r1_cert/bounds_clustered.json. CPU only, a few minutes.
"""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BATTERY = Path("runs/r1_cert/noninferiority.json")
EXPORTS = Path("runs/r1_cert/per_query")
MAPS = Path("runs/r1_cert/cluster_maps")
OUT = Path("runs/r1_cert/bounds_clustered.json")
MARGIN = 0.01
N_TESTS = 344
T_CORR = 0.05 / N_TESTS
B_LO, SEED_LO = 100_000, 0
B_HI, SEED_HI = 10_000_000, 20261001
SCHEMES = ("cluster", "component")
TOL_MEAN = 1e-6  # the per-query exports are written to six decimals


def corpus_of(run_dir):
    for c in ("mmdocir", "realmmrag_slides", "vidore_v3"):
        if f"_{c}_" in run_dir:
            return c
    raise ValueError(run_dir)


def load_map(corpus):
    with open(MAPS / f"{corpus}.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {s: {r["query_uid"]: r[s] for r in rows} for s in SCHEMES}


def load_export(cell):
    """(sorted query uids, d) -- the order the battery consumed them in."""
    full, meth = {}, {}
    with gzip.open(EXPORTS / f"{cell.replace('/', '__')}.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    uids = sorted(set(full) & set(meth))
    return uids, np.array([full[u] - meth[u] for u in uids])


def cluster_sums(uids, dd, qmap):
    missing = [u for u in uids if u not in qmap]
    assert not missing, f"{len(missing)} queries without a cluster, e.g. {missing[:3]}"
    names = sorted({qmap[u] for u in uids})
    idx = {c: i for i, c in enumerate(names)}
    s = np.zeros(len(names))
    np.add.at(s, [idx[qmap[u]] for u in uids], dd - MARGIN)
    return s


def clustered_hits(s, n, n_perm, seed, chunk=100_000):
    """#{(1/n) sum_c s_c S_c <= (1/n) sum_c S_c} over n_perm sign vectors, drawn in chunks."""
    obs = s.sum() / n
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_perm:
        c = min(chunk, n_perm - done)
        f = rng.choice(np.array([-1, 1], dtype=np.int8), size=(c, len(s)))
        hits += int(((f @ s) / n <= obs).sum())
        done += c
    return hits


def in_mc_window(hits, n_perm=B_LO, t=T_CORR):
    return abs(hits / n_perm - t) <= 3 * np.sqrt(t * (1 - t) / n_perm)


def _job(args):
    cell, corpus = args
    uids, dd = load_export(cell)
    maps = load_map(corpus)
    out = {"n": len(dd), "mean_deficit": float(dd.mean())}
    for scheme in SCHEMES:
        s = cluster_sums(uids, dd, maps[scheme])
        h_lo = clustered_hits(s, len(dd), B_LO, SEED_LO)
        rec = {"n_clusters": len(s), "hits_1e5": h_lo, "p_1e5": (h_lo + 1) / (B_LO + 1),
               "hits": h_lo, "n_perm": B_LO}
        if in_mc_window(h_lo):
            rec["hits"] = clustered_hits(s, len(dd), B_HI, SEED_HI)
            rec["n_perm"] = B_HI
        rec["p"] = (rec["hits"] + 1) / (rec["n_perm"] + 1)
        rec["certified"] = bool(rec["p"] < 0.05)
        rec["corrected"] = bool(rec["p"] < T_CORR)
        # Still inside the Monte-Carlo window at the final resolution: the verdict is the
        # estimate's, but 1e7 flips cannot separate this p from the threshold.
        rec["unresolved"] = bool(in_mc_window(rec["hits"], rec["n_perm"]))
        out[scheme] = rec
    return cell, out


def _verify_job(cell):
    import sys
    sys.path.insert(0, "scripts")
    from r1_cert_tests import signflip_hits
    _, dd = load_export(cell)
    return cell, len(dd), float(dd.mean()), signflip_hits(dd, MARGIN, B_LO, seed=0)


def summarise(cells, scheme):
    iid = {c for c, v in cells.items() if v["iid"]["corrected"]}
    clu = {c for c, v in cells.items() if v[scheme]["corrected"]}
    return {"n_corrected_iid": len(iid), "n_corrected_clustered": len(clu),
            "kept": sorted(iid & clu), "lost": sorted(iid - clu), "gained": sorted(clu - iid),
            "n_kept": len(iid & clu), "n_lost": len(iid - clu), "n_gained": len(clu - iid),
            "nominal_lost": sorted(c for c, v in cells.items()
                                   if v["iid"]["certified"] and not v[scheme]["certified"]),
            "nominal_gained": sorted(c for c, v in cells.items()
                                     if not v["iid"]["certified"] and v[scheme]["certified"]),
            "resolved_at_1e7": sorted(c for c, v in cells.items() if v[scheme]["n_perm"] == B_HI),
            "unresolved_at_1e7": sorted(c for c, v in cells.items() if v[scheme]["unresolved"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--verify-iid", action="store_true",
                    help="re-run the battery's i.i.d. flips at B=1e5 and assert the stored hits")
    a = ap.parse_args()
    bat = json.loads(BATTERY.read_text())
    bat.pop("_meta")
    assert len(bat) == N_TESTS, len(bat)

    if a.verify_iid:
        todo = [c for c, v in bat.items() if v["n_perm"] == B_LO]
        worst, exact = 0, 0
        with ProcessPoolExecutor(a.jobs) as ex:
            for cell, n, mean, hits in ex.map(_verify_job, todo):
                v = bat[cell]
                assert n == v["n"] and abs(mean - v["mean_deficit"]) < TOL_MEAN, cell
                # The exports carry six decimals, so a flip sitting exactly on the observed
                # mean can fall either side: counts agree to a few hits, verdicts exactly.
                worst = max(worst, abs(hits - v["hits"]))
                p = (hits + 1) / (B_LO + 1)
                assert (p < 0.05) == v["certified"] and (p < T_CORR) == v["corrected"], cell
                exact += hits == v["hits"]
        print(f"verify-iid: {len(todo)} cells re-run at B=1e5, {exact} with identical hit "
              f"counts, largest difference {worst} hits, every verdict identical "
              f"({N_TESTS - len(todo)} cells resolved at 1e7 not re-run)")

    jobs = [(c, corpus_of(v["run_dir"])) for c, v in bat.items()]
    cells = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for cell, rec in ex.map(_job, jobs):
            v = bat[cell]
            assert rec["n"] == v["n"] and abs(rec["mean_deficit"] - v["mean_deficit"]) < TOL_MEAN, cell
            cells[cell] = {"corpus": corpus_of(v["run_dir"]), "n": rec["n"],
                           "mean_deficit": rec["mean_deficit"],
                           "iid": {"hits": v["hits"], "n_perm": v["n_perm"], "p": v["p"],
                                   "certified": bool(v["certified"]),
                                   "corrected": bool(v["corrected"])},
                           "cluster": rec["cluster"], "component": rec["component"]}

    lo = (T_CORR - 3 * np.sqrt(T_CORR * (1 - T_CORR) / B_LO)) * B_LO
    hi = (T_CORR + 3 * np.sqrt(T_CORR * (1 - T_CORR) / B_LO)) * B_LO
    out = {"_meta": {
        "margin": MARGIN, "n_tests": N_TESTS, "threshold_corrected": T_CORR,
        "statistic": "mean over queries of (d - margin); one fair sign per cluster",
        "p_estimator": "(hits + 1) / (n_perm + 1)",
        "n_perm": B_LO, "seed": SEED_LO,
        "mc_resolution": {"rule": "hits/B in t +- 3 sqrt(t(1-t)/B) at B=1e5 -> re-run B=1e7",
                          "window_hits_1e5": [float(lo), float(hi)],
                          "n_perm": B_HI, "seed": SEED_HI},
        "schemes": {
            "cluster": "MMDocIR: source document (313); slides: deck of the gold page (125); "
                       "ViDoRe v3: source document of the relevant pages, for the 231 "
                       "multi-document queries the document with the highest grade, then most "
                       "relevant pages, then name (174). Headline scheme.",
            "component": "as `cluster`, but ViDoRe documents sharing any query are merged "
                         "(connected components, 86); identical on MMDocIR and slides."},
        "iid_source": "runs/r1_cert/noninferiority.json (copied, not re-derived)",
        "cluster_maps": "runs/r1_cert/cluster_maps/<corpus>.csv",
        "script": "scripts/r1_cert_bounds.py"},
        "summary": {s: summarise(cells, s) for s in SCHEMES},
        "cells": cells}
    OUT.write_text(json.dumps(out, indent=1) + "\n")

    for s in SCHEMES:
        sm = out["summary"][s]
        print(f"[{s}] corrected iid {sm['n_corrected_iid']} -> kept {sm['n_kept']}, "
              f"lost {sm['n_lost']}, gained {sm['n_gained']} "
              f"(clustered total {sm['n_corrected_clustered']}); "
              f"{len(sm['resolved_at_1e7'])} cells re-run at 1e7, of which within Monte-Carlo "
              f"error of the threshold even there: {sm['unresolved_at_1e7']}")
        for tag in ("lost", "gained"):
            for c in sm[tag]:
                v = cells[c]
                print(f"   {tag:6s} {c:38s} iid p={v['iid']['p']:.3g}  "
                      f"clustered p={v[s]['p']:.3g} (B={v[s]['n_perm']:.0e}, "
                      f"{v[s]['n_clusters']} clusters)  deficit={v['mean_deficit']:+.4f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
