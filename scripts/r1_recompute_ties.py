"""Re-evaluate the whole 344-test family with deterministic tie-breaking, then apply the
pre-registered Monte-Carlo resolution rule (runs/r1_cert/PREREGISTRATION_mc_resolution.md).

Step 1 (--step ties): every cell of battery_corpora() is re-scored from its run.parquet with
ties broken by doc_id (bench.eval.ties), tested at B = 1e5 with flip seed 0 exactly as before,
and its per-query export rewritten (all 344, the ResQ cells included for the first time). The
previous record is kept under "before_ties" so every moved number is traceable.

Step 2 (--step mc): every cell whose B = 1e5 hit count lies in [3, 26] -- within three
Monte-Carlo standard errors of 0.05/344 -- is re-run at B = 1e7 with seed 20261001, and that
p decides its corrected verdict. Nothing else selects cells.

    PYTHONPATH=src:scripts python scripts/r1_recompute_ties.py --step ties --jobs 24
    PYTHONPATH=src:scripts python scripts/r1_recompute_ties.py --step mc --jobs 24
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from r1_cert_tests import battery_corpora, noninferiority, per_query, perm_p, signflip_hits

CERT = Path("runs/r1_cert")
BATTERY = CERT / "noninferiority.json"
EXPORTS = CERT / "per_query"
MARGIN = 0.01
B0, B1, SEED1 = 100_000, 10_000_000, 20261001


def _family(args):
    cname, fp, mp, methods, wanted = args
    out = {}
    _, full = per_query(fp)
    for m in methods:
        key = f"{cname}/{m}"
        if key not in wanted:
            continue
        run_dir, meth = per_query(mp.format(m=m))
        rec = noninferiority(full, meth, margin=MARGIN, n_perm=B0, seed=0)
        rec["run_dir"] = Path(run_dir).name
        uids = sorted(set(full) & set(meth))
        rec["_export"] = [(u, full[u], meth[u]) for u in uids]
        rec["full_mean"] = float(np.mean([full[u] for u in uids]))
        rec["method_mean"] = float(np.mean([meth[u] for u in uids]))
        out[key] = rec
    return out


def step_ties(jobs):
    old = json.loads(BATTERY.read_text())
    meta = old.pop("_meta")
    wanted = set(old)
    spec = battery_corpora()
    tasks = []
    for cname, entry in spec.items():
        methods = entry[2] if len(entry) > 2 else None
        if methods is None:  # DEFAULT_METHODS families: take the methods the battery holds
            methods = sorted({k.split("/", 1)[1] for k in wanted if k.split("/", 1)[0] == cname})
        tasks.append((cname, entry[0], entry[1], methods, wanted))
    new = {}
    with Pool(jobs) as pool:
        for part in pool.imap_unordered(_family, tasks):
            new.update(part)
    missing = sorted(wanted - set(new))
    if missing:
        raise SystemExit(f"{len(missing)} battery cells not re-evaluated: {missing[:10]}")
    EXPORTS.mkdir(parents=True, exist_ok=True)
    thr = 0.05 / len(new)
    for key, rec in new.items():
        rows = rec.pop("_export")
        with gzip.open(EXPORTS / f"{key.replace('/', '__')}.csv.gz", "wt", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["query_uid", "ndcg10_full", "ndcg10_compressed"])
            for u, f, m in rows:
                w.writerow([u, f"{f:.6f}", f"{m:.6f}"])
        prev = old[key]
        rec["before_ties"] = {k: prev.get(k) for k in ("mean_deficit", "p", "hits", "certified")}
        rec["corrected"] = bool(rec["p"] < thr)
        for k in ("substrate", "fp16_previous"):
            if k in prev:
                rec[k] = prev[k]
    meta.update({"n_tests": len(new), "tie_break": "score desc, doc_id asc (bench.eval.ties)",
                 "n_exported": len(new), "rebuilt": "2026-10-01, scripts/r1_recompute_ties.py"})
    meta.pop("n_rebuilt_from_export", None)
    out = {k: new[k] for k in sorted(new)}
    out["_meta"] = meta
    BATTERY.write_text(json.dumps(out, indent=1))
    moved = [k for k in sorted(new) if new[k]["certified"] != (old[k].get("certified"))
             or new[k]["corrected"] != (old[k]["p"] < thr)]
    print(f"re-evaluated {len(new)} cells; verdicts moved: {moved}")


def _mc(args):
    key, path = args
    full, meth = {}, {}
    with gzip.open(path, "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    uids = sorted(set(full) & set(meth))
    dd = np.array([full[u] - meth[u] for u in uids])
    hits = signflip_hits(dd, MARGIN, B1, seed=SEED1, chunk=20_000)
    return key, hits


def step_mc(jobs):
    bat = json.loads(BATTERY.read_text())
    meta = bat.pop("_meta")
    n = len(bat)
    t = 0.05 / n
    half = 3 * math.sqrt(t * (1 - t) / B0)
    window = [k for k, r in bat.items() if abs(r["hits"] / B0 - t) <= half]
    print(f"window |hits/B - t| <= {half:.3e}: {len(window)} cells")
    with Pool(jobs) as pool:
        res = pool.map(_mc, [(k, EXPORTS / f"{k.replace('/', '__')}.csv.gz") for k in window])
    for key, hits in res:
        r = bat[key]
        p1 = perm_p(hits, B1)
        r["mc_resolution"] = {"hits": hits, "n_perm": B1, "seed": SEED1, "p": p1,
                              "p_1e5": r["p"], "corrected_1e5": r["p"] < t}
        r["p"], r["hits"], r["n_perm"] = p1, hits, B1
        r["corrected"] = bool(p1 < t)
        r["certified"] = bool(p1 < 0.05)
        print(f"{key:28s} 1e5 p={r['mc_resolution']['p_1e5']:.3e} -> 1e7 p={p1:.3e} "
              f"corrected={r['corrected']}")
    meta["mc_resolution"] = {"rule": "hits/B in t +- 3 sqrt(t(1-t)/B), B=1e5 -> re-run B=1e7",
                             "seed": SEED1, "cells": sorted(window),
                             "preregistration": "runs/r1_cert/PREREGISTRATION_mc_resolution.md"}
    out = dict(bat)
    out["_meta"] = meta
    BATTERY.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["ties", "mc"], required=True)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    step_ties(a.jobs) if a.step == "ties" else step_mc(a.jobs)
