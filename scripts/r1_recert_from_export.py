"""Rebuild the certification battery from the per-query exports shipped with the artifact.

runs/r1_cert/per_query/<cell>__<method>.csv.gz holds, per battery cell, the paired per-query
nDCG@10 of the uncompressed and the compressed index. The files were written by
scripts/r1_recompute_ties.py from the run directories, AFTER the deterministic tie-break
(score desc, doc_id asc; bench.eval.ties), so nothing here re-ranks anything: this script
re-runs the one-sided sign-flip non-inferiority test (margin 0.01, p = (hits+1)/(B+1)) on
those files and compares every deficit, hit count and p with runs/r1_cert/noninferiority.json,
so a reader without the run directories can check the battery rather than trust it.

Two populations of cells, as recorded in the battery itself:

  * 328 cells: B = 1e5 flips, seed 0. Rebuilt and compared with the shipped p.
  * the cells listed under _meta.mc_resolution (16): their B = 1e5 hit count fell within three
    Monte-Carlo standard errors of the Bonferroni threshold, so the pre-registered rule
    (PREREGISTRATION_mc_resolution.md) re-ran them at B = 1e7 with seed 20261001, and that p
    is the one the battery and the paper carry. By default they are rebuilt at 1e5/seed 0 and
    compared with the recorded first-pass value mc_resolution.p_1e5; with --mc they are ALSO
    re-run at B = 1e7 with the recorded seed and compared with the shipped hits and p.

    BENCH_CERT_NPERM=100000 python scripts/r1_recert_from_export.py          # exact rebuild
    BENCH_CERT_NPERM=100000 python scripts/r1_recert_from_export.py --mc     # + the 1e7 cells
    BENCH_CERT_NPERM=10000  python scripts/r1_recert_from_export.py --quick  # sanity pass
    ... --only ce-mmdocir/bin,slides-4b/bin                                  # a subset
    ... --jobs 8                                                             # worker processes

Exit status 0 means every compared cell agrees; 1 means at least one does not (never in
--quick mode, which only prints). Runtimes are printed at the end; see the README.
"""
import csv, glob, gzip, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from r1_cert_tests import noninferiority, perm_p, signflip_hits  # noqa: E402

BATTERY = "runs/r1_cert/noninferiority.json"
EXPORTS = "runs/r1_cert/per_query"
MARGIN = 0.01


def _read(path):
    full, meth = {}, {}
    with gzip.open(path, "rt") as fh:
        for r in csv.DictReader(fh):
            full[r["query_uid"]] = float(r["ndcg10_full"])
            meth[r["query_uid"]] = float(r["ndcg10_compressed"])
    return full, meth


def _first_pass(args):
    path, n_perm = args
    full, meth = _read(path)
    return path, noninferiority(full, meth, margin=MARGIN, n_perm=n_perm, seed=0)


def _mc(args):
    import numpy as np
    path, n_perm, seed = args
    full, meth = _read(path)
    uids = sorted(set(full) & set(meth))
    dd = np.array([full[u] - meth[u] for u in uids])
    # chunk=20_000 as in r1_recompute_ties.py; the stream is row-order invariant, so the chunk
    # size does not change the count (tests/test_cert_spec.py), only the memory held.
    return path, signflip_hits(dd, MARGIN, n_perm, seed=seed, chunk=20_000)


def _arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def main() -> None:
    quick, do_mc = "--quick" in sys.argv, "--mc" in sys.argv
    jobs = int(_arg("--jobs", min(8, os.cpu_count() or 1)))
    only = _arg("--only")
    shipped = json.loads(Path(BATTERY).read_text())
    meta = shipped["_meta"]
    mcmeta = meta.get("mc_resolution", {})
    mc_cells, mc_seed = set(mcmeta.get("cells", [])), mcmeta.get("seed")
    files = sorted(glob.glob(f"{EXPORTS}/*.csv.gz"))
    if not files:
        raise SystemExit(f"no exports under {EXPORTS}/")
    cell_of = {f: Path(f).name[:-len(".csv.gz")].replace("__", "/") for f in files}
    if only:
        keep = set(only.split(","))
        files = [f for f in files if cell_of[f] in keep]
        if len(files) != len(keep):
            raise SystemExit(f"--only: no export for {sorted(keep - {cell_of[f] for f in files})}")
    else:
        absent = sorted(set(shipped) - {"_meta"} - set(cell_of.values()))
        if absent:
            raise SystemExit(f"{len(absent)} battery cells have no export: {absent[:10]}")
    n_perm = int(os.environ.get("BENCH_CERT_NPERM", 10_000))
    base_perm = int(meta.get("n_perm", 100_000))
    exact = (n_perm == base_perm) and not quick
    if not quick and not exact:
        raise SystemExit(f"the battery was built at BENCH_CERT_NPERM={base_perm}; an exact rebuild "
                         f"needs the same value (got {n_perm}). Use --quick for a coarse pass.")
    # The export rounds each score to 6 decimals, which can move a flip whose statistic ties the
    # observed mean to within ~1e-7. Measured on the current 344 exports at B = 1e5: no cell
    # moves by more than one flip. So the exact rebuild allows one flip per 1e5, i.e.
    # 1/(B+1) in p (and proportionally, B/1e5 flips, in the 1e7 re-runs).
    mism, n = [], 0
    t0 = time.time()
    with Pool(jobs) as pool:
        for f, rec in pool.imap(_first_pass, [(f, n_perm) for f in files]):
            cell, n = cell_of[f], n + 1
            ref = shipped.get(cell)
            if ref is None:
                mism.append((cell, "not in shipped battery")); continue
            # mc-resolved cells carry the 1e7 p; their first-pass value is kept in mc_resolution
            ref_p = ref["mc_resolution"]["p_1e5"] if cell in mc_cells else ref["p"]
            d_ok = abs(rec["mean_deficit"] - ref["mean_deficit"]) < 1e-6
            if quick:
                p_ok = abs(rec["p"] - ref_p) < 0.01 or (rec["p"] <= 5e-4 and ref_p <= 5e-4)
            else:
                p_ok = abs(rec["p"] - ref_p) <= 1.0 / (n_perm + 1) + 1e-12
            if not (d_ok and p_ok):
                mism.append((cell, f"deficit {rec['mean_deficit']:+.6f} vs {ref['mean_deficit']:+.6f}, "
                                   f"p {rec['p']:.3e} vs {ref_p:.3e} (B={n_perm}, seed 0)"))
        t1 = time.time()
        print(f"{n} cells rebuilt at B={n_perm}, seed 0, in {t1 - t0:.0f} s ({jobs} processes); "
              f"{sum(cell_of[f] in mc_cells for f in files)} of them are Monte-Carlo-rule cells, "
              f"compared with their recorded first-pass p_1e5"
              + (" (quick mode: p compared to 0.01)" if quick else ""))
        n_mc = 0
        if do_mc:
            todo = [f for f in files if cell_of[f] in mc_cells]
            for f, hits in pool.imap(_mc, [(f, shipped[cell_of[f]]["mc_resolution"]["n_perm"], mc_seed)
                                           for f in todo]):
                cell = cell_of[f]; ref = shipped[cell]["mc_resolution"]; n_mc += 1
                B = ref["n_perm"]; p = perm_p(hits, B)
                thr = 0.05 / meta["n_tests"]
                ok = abs(hits - ref["hits"]) <= B // base_perm and (p < thr) == (ref["p"] < thr)
                print(f"   {cell:36s} B={B:.0e} seed {mc_seed}: hits {hits} (shipped {ref['hits']}), "
                      f"p {p:.4e} (shipped {ref['p']:.4e}) {'ok' if ok else 'MISMATCH'}", flush=True)
                if not ok:
                    mism.append((cell, f"1e7 re-run: hits {hits} vs {ref['hits']}"))
            print(f"{n_mc} Monte-Carlo-rule cells re-run at their recorded B and seed in "
                  f"{time.time() - t1:.0f} s")
        elif mc_cells:
            print(f"(the {len(mc_cells)} cells of _meta.mc_resolution carry a B=1e7, seed {mc_seed} "
                  f"p in the battery; add --mc to re-run those as well)")
    print(f"{len(mism)} mismatch(es)")
    for c, why in mism[:40]:
        print("  ", c, why)
    if mism and not quick:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
