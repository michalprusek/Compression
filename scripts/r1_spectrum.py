"""Token-spectrum descriptors per checkpoint (A1): how much of its nominal token width
does a late-interaction encoder actually use?

The compression claim is that tolerance is a checkpoint property. If so, the checkpoint's
own token spectrum should say how much headroom there is: an encoder whose 4096 nominal
dimensions carry a few hundred dimensions' worth of variance has room to spend, while one
already sitting at its effective rank does not. This script computes, per (model, dataset),
the uncentered second-moment eigenspectrum and four standard effective-rank descriptors,
so the certified ratios from runs/r1_cert/*.json can be regressed on them.

Descriptors (all on eigenvalues of the uncentered second moment, i.e. token energy):
  stable rank      trace / lambda_max          -- outlier-dominated, small when one
                                                 direction carries the energy
  participation    (sum l)^2 / sum l^2         -- inverse Simpson index of the spectrum
  entropy rank     exp(-sum p_i log p_i)       -- Roy-Vetterli effective rank
  k90 / k95 / k99  smallest k reaching that fraction of cumulative energy

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_spectrum.py --fit-pages 200
"""

import argparse
import json
from pathlib import Path

import numpy as np

PAIRS = [
    ("colnomic-multimodal-7b", "sujb"),
    ("colnomic-multimodal-7b", "vidore_v3"),
    ("colnomic-multimodal-7b", "mmdocir"),
    ("nemotron-colembed-v2-8b", "sujb"),
    ("nemotron-colembed-v2-8b", "vidore_v3"),
    ("nemotron-colembed-v2-8b", "mmdocir"),
    ("colqwen25-3b", "sujb"),
    ("colqwen25-3b", "vidore_v3"),
    ("colpali-v1.3", "vidore_v3"),  # third model family (PaliGemma)
    # Matryoshka prefix-truncations of ColEmbed: NOT independent checkpoints, but they vary
    # nominal width while holding training fixed, which is the axis the predictor needs and
    # the three real checkpoints only sample at 128 and 4096.
    ("nemotron-colembed-v2-8b-d100", "sujb"),
    ("nemotron-colembed-v2-8b-d128", "sujb"),
    ("nemotron-colembed-v2-8b-d200", "sujb"),
    ("nemotron-colembed-v2-8b-d256", "sujb"),
    ("nemotron-colembed-v2-8b-d512", "sujb"),
    # Text late interaction: a different modality and a different lineage entirely.
    ("colbertv2", "beir_nfcorpus"),
    ("colbertv2", "beir_nq"),
]


def cache_dirs(index_dir: Path, dataset: str, model_name: str):
    """mv_pooled_all where it exists, else the per-subset shards (ColEmbed on ViDoRe).
    Tries the image arm first, then text (the ColBERTv2 ladder of scripts/r1_text_ladder.py)."""
    for arm in ("image", "text"):
        base = index_dir / dataset / model_name / arm
        pooled = base / "mv_pooled_all"
        if pooled.is_dir():
            return [pooled]
        shards = sorted(p for p in base.glob("mv_subset_*") if p.is_dir())
        if shards:
            return shards
    return []


def descriptors(evals: np.ndarray, d: int) -> dict:
    lam = np.clip(np.asarray(evals, dtype=np.float64), 0, None)
    lam = np.sort(lam)[::-1]
    total = lam.sum()
    p = lam / total
    nz = p[p > 0]
    entropy_rank = float(np.exp(-(nz * np.log(nz)).sum()))
    cum = np.cumsum(lam) / total
    out = {
        "d_nominal": int(d),
        "stable_rank": float(total / lam[0]),
        "participation_ratio": float(total ** 2 / (lam ** 2).sum()),
        "entropy_rank": entropy_rank,
        "k90": int(np.searchsorted(cum, 0.90) + 1),
        "k95": int(np.searchsorted(cum, 0.95) + 1),
        "k99": int(np.searchsorted(cum, 0.99) + 1),
        "lambda_top1_share": float(p[0]),
    }
    for key in ("stable_rank", "participation_ratio", "entropy_rank", "k90", "k95", "k99"):
        out[f"redundancy_{key}"] = float(d / out[key])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit-pages", type=int, default=200)
    ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--out", default="runs/r1_cert/spectrum.json")
    a = ap.parse_args()

    import torch

    from bench import paths
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache

    report = {}
    for model, dataset in PAIRS:
        try:
            model_name = load_model_config(model).name
        except Exception:  # noqa: BLE001 - the text ladder writes caches under a bare label
            model_name = model
        dirs = cache_dirs(paths.INDEX_DIR, dataset, model_name)
        if not dirs:
            print(f"{model}/{dataset}: no cache, skipped")
            continue
        cache = CorpusCache(dirs)
        n_pages_total = cache.n_pages
        _, first = next(cache.iter_pages([0], device="cpu"))
        d = int(first.shape[-1])

        rng = np.random.default_rng(a.fit_seed)
        take = list(rng.choice(np.arange(n_pages_total),
                               size=min(a.fit_pages, n_pages_total), replace=False))
        m = torch.zeros(d, d, dtype=torch.float64)
        n_tok = 0
        for _gi, page in cache.iter_pages(take, device="cpu"):
            t = page.to(torch.float64)
            t = t[t.norm(dim=-1) > 1e-6]
            m += t.T @ t
            n_tok += len(t)
        evals = torch.linalg.eigvalsh(m / max(n_tok, 1)).numpy()

        rec = descriptors(evals, d)
        # Robustness: these are UNCENTERED second moments of l2-normalized tokens, so a
        # strong shared mean shows up as one dominant eigenvalue. Recompute without it to
        # show the checkpoint contrast is not just that mean direction.
        rec["no_top1"] = descriptors(np.sort(evals)[::-1][1:], d - 1)
        rec["eigenvalues_desc"] = np.sort(evals)[::-1].astype(np.float32).tolist()
        rec["fit_pages"] = len(take)
        rec["fit_tokens"] = int(n_tok)
        rec["tokens_per_page"] = n_tok / max(len(take), 1)
        rec["corpus_pages"] = int(n_pages_total)
        report[f"{model}/{dataset}"] = rec
        print(f"{model:26s} {dataset:10s} d={d:5d} tok/page={rec['tokens_per_page']:7.0f} "
              f"stable={rec['stable_rank']:7.1f} partic={rec['participation_ratio']:7.1f} "
              f"entropy={rec['entropy_rank']:7.1f} k90={rec['k90']:5d} k99={rec['k99']:5d} "
              f"| no-top1: entropy={rec['no_top1']['entropy_rank']:7.1f} "
              f"k90={rec['no_top1']['k90']:5d} k99={rec['no_top1']['k99']:5d}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
