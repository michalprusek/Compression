"""Run the two families fixed in runs/r1_cert/PREREGISTRATION_paired_and_pcabin.md.

Family P: nine paired differences in 8x-binarization deficit (projected / narrow side A minus
wide / head-less side B), two-sided sign flip, Holm over the nine.
Family C: ColEmbed PCA-k + binarization (pcacurve runs, k in {1641, 1024, 512}) against the
NATIVE int8 full index, non-inferiority at delta = 0.01, Bonferroni over the three.

Both are outside the 344-test battery. Per-query values for cells that already have an export
are read from it; the head-bypassed states and the pcacurve cells are scored from run.parquet
with the battery's tie-broken evaluator and exported to runs/r1_cert/per_query_paired_pcabin/.

    PYTHONPATH=src:scripts python scripts/r1_paired_pcabin.py --exports runs/r1_cert/per_query \
        --out runs/r1_cert
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from r1_cert_tests import noninferiority, per_query, perm_p

B, SEED, MARGIN = 100_000, 0, 0.01
PRE = "_vidore_v3_image_r1_all_s0_"
CE = "nemotron-colembed-v2-8b"
NATIVE_BYTES = 3_123_672  # ColEmbed int8 full, bytes/page (runs/r1_frontier.csv)

# (key, A label, B label, corpus, A source, B source). A source is an export name; a B source
# is an export name or ("runs", model) for a head-bypassed state scored from its run dirs.
PAIRS = [
    ("P1", "Tomoro-8B", "ColEmbed-8B", "vidore19k", "ts8-19k__bin", "ce-19k__bin"),
    ("P2", "Tomoro-8B", "ColEmbed-8B", "slides", "slides-ts8__bin", "slides-ce__bin"),
    ("P3", "Tomoro-4B", "ColEmbed-4b-v2", "vidore19k", "ts4-19k__bin", "c4b-19k__bin"),
    ("P4", "Tomoro-4B", "ColEmbed-4b-v2", "slides", "slides-ts4__bin", "slides-4b__bin"),
    ("P5", "ColEmbed-d128", "ColEmbed-8B", "vidore19k", "d128-19k__bin", "ce-19k__bin"),
    ("P6", "ColEmbed-d128", "ColEmbed-8B", "mmdocir", "d128-mmdocir__bin", "ce-mmdocir__bin"),
    ("P7", "ColModernVBERT", "ColModernVBERT-bypassed", "vidore19k", "cmvb-19k__bin",
     ("runs", "colmodernvbert-pre")),
    ("P8", "ColPali-v1.3", "ColPali-v1.3-bypassed", "vidore19k", "colpali19k__bin",
     ("runs", "colpali-v1.3-pre")),
    ("P9", "ColSmol-500M", "ColSmol-500M-bypassed", "vidore19k", "cs-19k__bin",
     ("runs", "colsmol-500m-pre")),
]
PCA_KS = (1641, 1024, 512)


def signflip_hits_two_sided(x, n_perm, seed=0, chunk=10_000):
    """Number of sign patterns f with |mean(f * |x|)| >= |mean(x)|.

    Same flip stream as r1_cert_tests.signflip_hits (np.random.default_rng(seed).choice over
    {-1, 1}, row chunks), so the two-sided count is drawn from the battery's own stream. The
    1e-12 slack counts patterns that reproduce the observed |mean| up to float rounding as hits,
    which is the conservative direction.
    """
    x = np.asarray(x, dtype=float)
    a, obs = np.abs(x), abs(x.mean()) - 1e-12
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_perm:
        c = min(chunk, n_perm - done)
        f = rng.choice(np.array([-1, 1], dtype=np.int8), size=(c, len(x)))
        hits += int((np.abs((f * a).mean(axis=1)) >= obs).sum())
        done += c
    return hits


def holm(ps):
    """Holm step-down adjusted p-values, in input order, monotone and capped at 1."""
    order = np.argsort(ps)
    m, adj, running = len(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def paired(da, db, n_perm=B, seed=SEED):
    """Two-sided paired test of mean(d_A - d_B) over shared query ids."""
    uids = sorted(set(da) & set(db))
    x = np.array([da[u] - db[u] for u in uids])
    se = x.std(ddof=1) / np.sqrt(len(x))
    hits = signflip_hits_two_sided(x, n_perm, seed=seed)
    return {"n": len(x), "mean_diff": float(x.mean()),
            "ci95": [float(x.mean() - 1.96 * se), float(x.mean() + 1.96 * se)],
            "frac_A_worse": float((x > 0).mean()), "frac_B_worse": float((x < 0).mean()),
            "frac_tied": float((x == 0).mean()), "hits": hits, "n_perm": n_perm,
            "p_two_sided": perm_p(hits, n_perm)}


def read_export(path):
    full, comp = {}, {}
    with gzip.open(path, "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            comp[r["query_uid"]] = float(r["ndcg10_compressed"])
    return full, comp


def write_export(path, full, comp):
    with gzip.open(path, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_uid", "ndcg10_full", "ndcg10_compressed"])
        for u in sorted(set(full) & set(comp)):
            w.writerow([u, f"{full[u]:.6f}", f"{comp[u]:.6f}"])


def deficits(full, comp):
    return {u: full[u] - comp[u] for u in set(full) & set(comp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", type=Path, default=Path("runs/r1_cert/per_query"))
    ap.add_argument("--out", type=Path, default=Path("runs/r1_cert"))
    a = ap.parse_args()
    # Not per_query/: r1_recert_from_export and r1_cert_robustness glob that directory as the
    # 344-test battery, and these cells are outside it.
    new = a.out / "per_query_paired_pcabin"
    new.mkdir(parents=True, exist_ok=True)

    # ---- Family P
    rows, sources = [], {}
    for key, la, lb, corpus, sa, sb in PAIRS:
        fa, ca = read_export(a.exports / f"{sa}.csv.gz")
        if isinstance(sb, tuple):
            model = sb[1]
            dfull, fb = per_query(f"*_{model}{PRE}full")
            dbin, cb = per_query(f"*_{model}{PRE}bin")
            name = f"{model}-19k__bin"
            write_export(new / f"{name}.csv.gz", fb, cb)
            sources[key] = {"A": sa, "B": name, "B_runs": [Path(dfull).name, Path(dbin).name]}
        else:
            fb, cb = read_export(a.exports / f"{sb}.csv.gz")
            sources[key] = {"A": sa, "B": sb}
        rec = paired(deficits(fa, ca), deficits(fb, cb))
        rec.update({"A": la, "B": lb, "corpus": corpus,
                    "deficit_A": float(np.mean(list(deficits(fa, ca).values()))),
                    "deficit_B": float(np.mean(list(deficits(fb, cb).values()))),
                    "sources": sources[key]})
        rows.append((key, rec))
        print(f"{key} {la:>15s} - {lb:<24s} {corpus:9s} diff {rec['mean_diff']:+.4f} "
              f"[{rec['ci95'][0]:+.4f},{rec['ci95'][1]:+.4f}] p={rec['p_two_sided']:.2e}")
    adj = holm([r["p_two_sided"] for _, r in rows])
    out_p = {"_meta": {"prereg": "runs/r1_cert/PREREGISTRATION_paired_and_pcabin.md",
                       "family": "P, 9 tests, two-sided, Holm alpha 0.05, outside the 344 battery",
                       "statistic": "mean over shared queries of d_A - d_B, d = full - bin (8x), "
                                    "A = projected/narrow, B = wide/head-less",
                       "n_perm": B, "seed": SEED, "ci": "normal approx, mean +- 1.96 SE",
                       "tie_break": "score desc, doc_id asc (bench.eval.ties)"}}
    for (key, rec), p_adj in zip(rows, adj):
        rec["p_holm"] = p_adj
        rec["differs"] = bool(p_adj < 0.05)
        rec["verdict"] = ("A loses more" if rec["differs"] and rec["mean_diff"] > 0 else
                          "B loses more" if rec["differs"] else "no detectable difference")
        out_p[key] = rec
    (a.out / "paired_differences.json").write_text(json.dumps(out_p, indent=1))

    # ---- Family C
    dnat, native = per_query(f"*_{CE}{PRE}full")
    exp_full, _ = read_export(a.exports / "ce-19k__bin.csv.gz")
    gap = max(abs(native[u] - exp_full[u]) for u in exp_full)
    assert set(native) == set(exp_full) and gap < 1e-6, f"native full drifted from export: {gap}"
    out_c = {"_meta": {"prereg": "runs/r1_cert/PREREGISTRATION_paired_and_pcabin.md",
                       "family": "C, 3 tests, one-sided non-inferiority delta 0.01, "
                                 "Bonferroni 0.05/3, outside the 344 battery",
                       "reference": Path(dnat).name, "reference_bytes_page": NATIVE_BYTES,
                       "reference_ndcg10": float(np.mean(list(native.values()))),
                       "export_check_max_abs_gap": gap, "n_perm": B, "seed": SEED,
                       "pca_fit": "vidore19000s0-colembed-k1641",
                       "caveat": "int8 reference not re-normalized; favours compression by up to "
                                 "~0.002 on ColEmbed (audit 2026-09-30 B)"}}
    for k in PCA_KS:
        d, comp = per_query(f"*_{CE}{PRE}bin-pca{k}_pcacurve")
        meta = json.loads((Path(d) / "meta.json").read_text())
        rec = noninferiority(native, comp, margin=MARGIN, n_perm=B, seed=SEED)
        bpp = float(meta["bytes_per_page"])
        rec.update({"run_dir": Path(d).name, "ndcg10": float(np.mean(list(comp.values()))),
                    "bytes_page": bpp, "kb_page": bpp / 1024, "ratio": NATIVE_BYTES / bpp,
                    "certified_corrected": bool(rec["p"] < 0.05 / len(PCA_KS))})
        write_export(new / f"ce-19k__bin-pca{k}-native.csv.gz", native, comp)
        out_c[f"bin-pca{k}"] = rec
        print(f"bin-pca{k}: {rec['kb_page']:.1f} KB/page {rec['ratio']:.1f}x nDCG {rec['ndcg10']:.4f} "
              f"deficit {rec['mean_deficit']:+.4f} p={rec['p']:.2e} cert={rec['certified_corrected']}")
    (a.out / "pcabin_certificates.json").write_text(json.dumps(out_c, indent=1))


if __name__ == "__main__":
    main()
