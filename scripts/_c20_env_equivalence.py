#!/usr/bin/env python3
"""Does ColEmbed 8B embed the same page the same way under transformers 5 + SDPA as it did
under transformers 4 + flash-attention?

Every published ColEmbed number came from an environment that no longer exists on any host
(both venvs rebuilt 2026-08-25; the checkpoint's remote code now needs a transformers-5 class,
and the venv with transformers 5 has no flash-attn). Two things hang on the answer:

  * whether the third corpus can carry ColEmbed at all without a disclosure that its index was
    built in a different environment from its ViDoRe and MMDocIR ones;
  * whether item B (the full-precision MMDocIR twin) is a clean substrate comparison or a
    comparison confounded with a library upgrade -- and, more bluntly, whether the artifact can
    reproduce the paper's headline row.

Method: embed the first N ViDoRe pages with the SDPA config, compare token-by-token against the
full-precision twin cache (nemotron-colembed-v2-8b-fp16, embedded 2026-07-28 in the old
environment, pooled, in corpus order), and score a few dozen queries against both. A second SDPA
pass with a different batch split gives the run-to-run noise floor that bf16 already has, so the
environment difference can be read against it rather than against zero.

    PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES=1 <colnomic>/bin/python \\
        scripts/_c20_env_equivalence.py --out runs/r1_cert/env_equivalence_colembed8b.json

Exit 0 when the environments agree to within the stated thresholds; 1 otherwise. The JSON is
written either way -- a failed check is a result, not a crash.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# Thresholds, stated before the numbers are seen. Token-level cosine is on bf16 outputs, where
# ~1e-3 disagreement is expected; a rank correlation across pages and a top-1 agreement are the
# quantities the paper's metric actually depends on.
MIN_TOKEN_COS = 0.99
MIN_MEAN_SPEARMAN = 0.99
MIN_TOP1_AGREE = 0.95


def _as_pages(embs):
    """Adapter output (padded [B,T,D] tensor or list of [T,D]) -> list of [T_real, D] fp32."""
    import torch

    if isinstance(embs, torch.Tensor):
        pages = list(embs.detach().to(torch.float32).cpu())
    else:
        pages = [e.detach().to(torch.float32).cpu() for e in embs]
    return [p[p.norm(dim=-1) > 1e-6] for p in pages]


def _token_cos(a, b):
    """Row-wise cosine between two [T,D] matrices with equal T."""
    import torch

    an = torch.nn.functional.normalize(a, dim=-1)
    bn = torch.nn.functional.normalize(b, dim=-1)
    return (an * bn).sum(-1)


def _compare(name, A, R, queries, out):
    """Fill out[name] with token- and score-level agreement between page lists A and R."""
    import torch
    from scipy.stats import spearmanr

    from bench.mvcomp.offline import _maxsim

    rec = {"n_pages": len(A), "token_count_mismatch": [], "token_cos_min": [], "token_cos_mean": [],
           "rel_frob_err": []}
    for i, (a, r) in enumerate(zip(A, R)):
        if a.shape != r.shape:
            rec["token_count_mismatch"].append({"page": i, "a": list(a.shape), "ref": list(r.shape)})
            continue
        c = _token_cos(a, r)
        rec["token_cos_min"].append(float(c.min()))
        rec["token_cos_mean"].append(float(c.mean()))
        rec["rel_frob_err"].append(float((a - r).norm() / r.norm().clamp_min(1e-12)))
    sa = _maxsim(queries, A, pad_floor=False).numpy()
    sr = _maxsim(queries, R, pad_floor=False).numpy()
    rho = [float(spearmanr(sa[q], sr[q]).correlation) for q in range(sa.shape[0])]
    rec.update({
        "maxsim_abs_diff_max": float(np.abs(sa - sr).max()),
        "maxsim_abs_diff_mean": float(np.abs(sa - sr).mean()),
        "maxsim_rel_diff_mean": float((np.abs(sa - sr) / np.abs(sr).clip(1e-9)).mean()),
        "spearman_mean": float(np.mean(rho)),
        "spearman_min": float(np.min(rho)),
        "top1_agree": float(np.mean(sa.argmax(1) == sr.argmax(1))),
    })
    out[name] = rec
    tc = min(rec["token_cos_min"]) if rec["token_cos_min"] else float("nan")
    print(f"[{name}] pages={len(A)} token-count mismatches={len(rec['token_count_mismatch'])} "
          f"token-cos min={tc:.5f} mean={np.mean(rec['token_cos_mean']) if rec['token_cos_mean'] else float('nan'):.5f} "
          f"relFrob={np.mean(rec['rel_frob_err']) if rec['rel_frob_err'] else float('nan'):.4f} | "
          f"MaxSim |d|max={rec['maxsim_abs_diff_max']:.4f} rel={rec['maxsim_rel_diff_mean']:.2e} "
          f"spearman mean={rec['spearman_mean']:.5f} min={rec['spearman_min']:.4f} top1={rec['top1_agree']:.3f}",
          flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="nemotron-colembed-v2-8b-sdpa")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--ref-model", default="nemotron-colembed-v2-8b-fp16",
                    help="whose pooled cache and query dump are the old-environment reference")
    ap.add_argument("--n-pages", type=int, default=16)
    ap.add_argument("--n-queries", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.schema import load_corpus
    from r1_dump_queries import load_query_npz

    ref_dir = paths.INDEX_DIR / a.dataset / a.ref_model / "image" / "mv_pooled_all"
    ref_q = paths.INDEX_DIR / a.dataset / a.ref_model / "_queries_english.npz"
    for p in (ref_dir, ref_q):
        if not p.exists():
            print(f"reference missing: {p}", file=sys.stderr)
            return 2

    corpus = load_corpus(a.dataset)
    ds_dir = paths.dataset_dir(a.dataset)
    paths_img = [str(ds_dir / p) for p in corpus["image_path"].iloc[: a.n_pages]]

    cfg = load_model_config(a.model)
    adapter = build_adapter(cfg)
    t0 = time.time()
    A = _as_pages(adapter.embed_images(paths_img))
    t_a = time.time() - t0
    # Noise floor: same pages, different batch composition (second half first, then reordered).
    half = len(paths_img) // 2
    B_perm = _as_pages(adapter.embed_images(paths_img[half:] + paths_img[:half]))
    B = B_perm[len(paths_img) - half:] + B_perm[: len(paths_img) - half]
    R = [page for _, page in CorpusCache([ref_dir]).iter_pages(range(a.n_pages))]

    uids, qs = load_query_npz(ref_q)
    queries = qs[: a.n_queries]

    out = {"model": a.model, "ref_model": a.ref_model, "dataset": a.dataset, "n_pages": a.n_pages,
           "n_queries": len(queries), "embed_seconds": t_a,
           "thresholds": {"min_token_cos": MIN_TOKEN_COS, "min_mean_spearman": MIN_MEAN_SPEARMAN,
                          "min_top1_agree": MIN_TOP1_AGREE}}
    env = _compare("sdpa_vs_old_env_fp16_ref", A, R, queries, out)
    noise = _compare("sdpa_vs_sdpa_rebatched (noise floor)", A, B, queries, out)

    tc = min(env["token_cos_min"]) if env["token_cos_min"] else float("nan")
    ok = (not env["token_count_mismatch"] and tc >= MIN_TOKEN_COS
          and env["spearman_mean"] >= MIN_MEAN_SPEARMAN and env["top1_agree"] >= MIN_TOP1_AGREE)
    ratio = (env["maxsim_abs_diff_mean"] / noise["maxsim_abs_diff_mean"]
             if noise["maxsim_abs_diff_mean"] > 0 else float("inf"))
    out["verdict"] = {"equivalent": bool(ok), "env_over_noise_ratio": float(ratio)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"\nVERDICT: {'EQUIVALENT' if ok else 'NOT equivalent'} -- environment discrepancy is "
          f"{ratio:.1f}x the bf16 run-to-run noise floor -> {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
