"""Is usable width a property of the checkpoint, or partly of how many tokens we measured it on?

Usable width is read from the eigenvalues of the UNCENTERED sample second moment of a
checkpoint's tokens, taken over 200 pages. How well those eigenvalues estimate the population
ones depends on tokens per dimension, and across this study's encoders that ratio varies by
more than thirty-fold:

    ColEmbed  4,096-d,   762 tokens/page -> 152k tokens,   37 per dimension
    ColNomic    128-d, 2,258 tokens/page -> 452k tokens, 3,528 per dimension
    NemoRet   3,072-d, 1,802 tokens/page -> 360k tokens,   117 per dimension

At small n/d the sample eigenvalues spread away from the population ones (Marcenko-Pastur):
the large ones grow, the small ones shrink. Both directions push the SAME way here -- energy
concentrates into fewer measured directions -- so an under-sampled wide encoder would read as
having LESS usable width than it has. That is the direction of the paper's headline contrast,
so the possibility has to be excluded rather than assumed away.

--isotropic-null measures exactly that bias, with no cache and no encoder: draw unit-norm
tokens uniformly on the sphere at a given (d, n), where the population spectrum is FLAT by
construction, and see what the descriptor reads. Note the ceiling is not 100%: k90 counts the
directions carrying 90% of the energy, so a flat spectrum of d-1 equal eigenvalues reads
ceil(0.9(d-1))/(d-1), about 90%. The shortfall BELOW that ceiling is the finite-sample bias.

The test costs no GPU and no new embeddings: read one checkpoint at several sample sizes and
several seeds and see whether the reading moves. A width that is stable in n is a property of
the checkpoint; one that drifts is partly a property of the measurement.

    PYTHONPATH=src:scripts python scripts/r1_width_stability.py \\
        --cache-dir data/index/vidore_v3/<model>/image/mv_pooled_all \\
        --label <model> --pages 100 200 400 800 --seeds 0 1 2

TWO THINGS ABOUT THE IMPLEMENTATION, both learned by getting them wrong first.

The second moment is accumulated page by page rather than by stacking every token into one
array: at 1,600 pages of a 4,096-dimensional encoder that array is 20 GB, and the accumulation
is exactly equal to it (both are sum_t x_t x_t^T divided by the token count).

And ONE pass covers every sample size. The obvious loop -- draw n pages, measure, repeat for
the next n -- re-reads the cache once per size per seed, and because the draws are spread over
the whole corpus each pass touches nearly every chunk file. On a 4,096-dimensional index whose
chunks are 400 MB that is ~600 GB of reads for one table, which is not a cost the answer is
worth and which starves anything else using the disk. Instead: walk a seeded page order once,
snapshot the descriptor whenever the running page count crosses a requested size. The moment
after n pages is the same matrix either way, so the numbers are identical -- only the reading
is nested rather than independent, which is if anything the sharper comparison, since
consecutive sizes then share their sample and differ only by the pages added.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def sweep_moments(cache, page_indices, checkpoints):
    """Walk `page_indices` once, yielding (n_pages, M, n_tokens) each time the running page
    count reaches one of `checkpoints`. M is sum_t x_t x_t^T so far.

    float64 because this is a sum of ~10^6 rank-one terms and the eigenvalue tail we read is
    small: in float32 the accumulation error reaches the eigenvalues that decide k90.
    """
    want = sorted(checkpoints)
    M = None
    n_pages = n_tok = 0
    for _, page in cache.iter_pages(page_indices, device="cpu"):
        X = np.asarray(page, dtype=np.float64)
        if M is None:
            M = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
        M += X.T @ X
        n_pages += 1
        n_tok += X.shape[0]
        if want and n_pages >= want[0]:
            yield want.pop(0), M, n_tok
    if M is None:
        raise SystemExit("no pages selected")


def width_from_moment(M: np.ndarray, n_tokens: int) -> dict:
    """The same descriptor r1_usable_width.py reports, from an accumulated moment."""
    d = M.shape[0]
    ev = np.clip(np.linalg.eigvalsh(M / n_tokens)[::-1], 0.0, None)
    no_top1 = ev[1:]
    k90 = int(np.searchsorted(np.cumsum(no_top1) / no_top1.sum(), 0.90) + 1)
    return {"d_nominal": d, "n_tokens": n_tokens, "k90_no_top1": k90,
            "usable_width_pct": round(100.0 * k90 / (d - 1), 1),
            "tokens_per_dim": round(n_tokens / d, 1)}


def flat_spectrum_ceiling(d: int) -> float:
    """What the descriptor reads on a PERFECTLY flat spectrum. Not 100%: k90 counts directions
    carrying 90% of the energy, so d-1 equal eigenvalues give ceil(0.9(d-1)) of them."""
    return 100.0 * int(np.ceil(0.9 * (d - 1))) / (d - 1)


def isotropic_null(specs, out_path) -> None:
    """The descriptor read on structureless data, at chosen (d, n). Any shortfall below the
    flat-spectrum ceiling is the estimator, not the checkpoint."""
    rng = np.random.default_rng(0)
    rows = []
    print(f"{'label':18s}{'d':>6s}{'tokens':>10s}{'tok/dim':>9s}{'reads':>9s}"
          f"{'ceiling':>9s}{'bias':>8s}")
    for spec in specs:
        label, d, n = spec.split(":")
        d, n = int(d), int(n)
        X = rng.normal(size=(n, d))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        rec = width_from_moment(X.T @ X, n)
        ceiling = flat_spectrum_ceiling(d)
        rec |= {"label": label, "flat_spectrum_ceiling_pct": round(ceiling, 2),
                "finite_sample_bias_pct": round(rec["usable_width_pct"] - ceiling, 2)}
        rows.append(rec)
        print(f"{label:18s}{d:6d}{n:10d}{rec['tokens_per_dim']:9.0f}"
              f"{rec['usable_width_pct']:8.1f}%{ceiling:8.1f}%"
              f"{rec['finite_sample_bias_pct']:+8.1f}", flush=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_recs = json.loads(out.read_text()) if out.exists() else {}
    all_recs["isotropic_null"] = rows
    out.write_text(json.dumps(all_recs, indent=1, sort_keys=True))
    print(f"-> {out}")
    if len(rows) > 1:
        worst, best = min(rows, key=lambda r: r["finite_sample_bias_pct"]), \
                      max(rows, key=lambda r: r["finite_sample_bias_pct"])
        print(f"\nDifferential bias between the extremes: "
              f"{abs(worst['finite_sample_bias_pct'] - best['finite_sample_bias_pct']):.1f} "
              f"points ({worst['label']} vs {best['label']}). Compare that against the gap the "
              "descriptor is asked to explain before treating it as an artefact.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # Not required: --isotropic-null measures the ESTIMATOR, which has no cache and no label.
    ap.add_argument("--cache-dir", action="append", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--pages", type=int, nargs="+", default=[100, 200, 400, 800, 1600])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/r1_cert/width_stability.json")
    ap.add_argument("--isotropic-null", nargs="+", metavar="LABEL:D:N", default=None,
                    help="measure the estimator's bias instead of a cache: for each "
                         "LABEL:D:N, draw N unit-norm isotropic tokens in D dimensions and "
                         "report what the descriptor reads against the flat-spectrum ceiling")
    a = ap.parse_args()

    if a.isotropic_null:
        isotropic_null(a.isotropic_null, a.out)
        return
    if not a.cache_dir or not a.label:
        raise SystemExit("--cache-dir and --label are required unless --isotropic-null is given")

    from bench.mvcomp.cache_index import CorpusCache

    cache = CorpusCache([Path(c) for c in a.cache_dir])
    rows = []
    print(f"{a.label}: {cache.n_pages} pages available")
    print(f"{'pages':>7s}{'seed':>6s}{'tokens':>10s}{'tok/dim':>9s}{'k90':>7s}{'usable':>9s}")
    sizes = [n for n in sorted(a.pages) if n <= cache.n_pages]
    for n in sorted(a.pages):
        if n > cache.n_pages:
            print(f"{n:>7d}  skipped: only {cache.n_pages} pages in the cache")
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        # iter_pages requires ascending indices and loads each chunk once, so the seeded draw
        # is of WHICH pages, sorted; the accumulation order within a pass does not affect a sum.
        idx = sorted(rng.choice(cache.n_pages, size=max(sizes), replace=False).tolist())
        for n_pages, M, n_tok in sweep_moments(cache, idx, sizes):
            rec = width_from_moment(M, n_tok) | {"label": a.label, "n_pages": n_pages,
                                                 "seed": seed}
            rows.append(rec)
            print(f"{n_pages:>7d}{seed:>6d}{rec['n_tokens']:>10d}{rec['tokens_per_dim']:>9.1f}"
                  f"{rec['k90_no_top1']:>7d}{rec['usable_width_pct']:>8.1f}%", flush=True)

    # The question is whether the reading MOVES with n, so report the movement, not the values.
    by_pages = {}
    for r in rows:
        by_pages.setdefault(r["n_pages"], []).append(r["usable_width_pct"])
    if len(by_pages) > 1:
        smallest, largest = min(by_pages), max(by_pages)
        drift = np.mean(by_pages[largest]) - np.mean(by_pages[smallest])
        spread = max(np.ptp(v) for v in by_pages.values() if len(v) > 1) if any(
            len(v) > 1 for v in by_pages.values()) else float("nan")
        print(f"\n{a.label}: {smallest} -> {largest} pages moves usable width by "
              f"{drift:+.1f} points; worst seed-to-seed spread at one size is {spread:.1f}")
        print("A reading that drifts with n is partly a property of the measurement, not only "
              "of the checkpoint.")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_recs = json.loads(out.read_text()) if out.exists() else {}
    all_recs[a.label] = rows
    out.write_text(json.dumps(all_recs, indent=1, sort_keys=True))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
