"""E2 (runs/r1_cert/PREREGISTRATION_head_vs_untrained_128.md): write the two non-PCA 128-d
projections of a head-bypassed checkpoint as r1_grid fit artifacts.

  <INDEX_DIR>/_r1_fits/vidore19000s0-<model>-headW/pca.npz   mean 0, components = W^T  [D, 128]
  <INDEX_DIR>/_r1_fits/vidore19000s0-<model>-haar/pca.npz    mean 0, components = Q    [D, 128]

W is the head's EFFECTIVE weight, read as head(I) - head(0) so that a LoRA-adapted head is
captured exactly as the forward pass applies it (merged or not); b = head(0) is the bias, which
this arm drops -- the cache stores h/|h| and the model applies the head to h, so W on the cached
state reproduces the shipped index only up to bias and normalization. Both are recorded.

`project_multivectors` computes (x - mean) @ components and re-normalizes, so these files are
consumed by r1_grid's pca128 / bin-pca128 specs unchanged. Q is the Q factor of a seeded Gaussian
[D, 128] (Haar on the Stiefel manifold), the random projection rotated quantizers use.

    PYTHONPATH=src:scripts python scripts/_e2_make_projections.py --model colpali-v1.3-pre
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-head", action="store_true", help="Haar only (no model load)")
    a = ap.parse_args()

    from bench import paths
    from bench.config import load_model_config

    cfg = load_model_config(a.model)
    D = int(cfg.extra["pre_dim"])
    fits = Path(paths.INDEX_DIR) / "_r1_fits"
    info = {"model": a.model, "pre_dim": D, "k": a.k}

    rng = np.random.default_rng(a.seed)
    q, r = np.linalg.qr(rng.standard_normal((D, a.k)))
    q = q * np.sign(np.diag(r))  # sign fix -> exactly Haar-distributed
    assert np.allclose(q.T @ q, np.eye(a.k), atol=1e-5)
    hd = fits / f"vidore19000s0-{a.model}-haar"
    hd.mkdir(parents=True, exist_ok=True)
    np.savez(hd / "pca.npz", mean=np.zeros(D, np.float32), components=q.astype(np.float32))
    info["haar_path"] = str(hd / "pca.npz")

    if not a.skip_head:
        import torch
        from bench.adapters import build_adapter

        adapter = build_adapter(cfg)
        model, _ = adapter._load()
        name, head = adapter._head(model)
        p = next(head.parameters())
        with torch.no_grad():
            eye = torch.eye(D, device=p.device, dtype=p.dtype)
            zero = torch.zeros(1, D, device=p.device, dtype=p.dtype)
            b = head(zero).float()[0]
            wt = (head(eye).float() - b).cpu().numpy()  # [D, out]: row i = W e_i = column i of W
        assert wt.shape == (D, a.k), wt.shape
        # linearity check: head(x) == x @ wt + b for a random batch, in the head's own dtype
        with torch.no_grad():
            x = torch.randn(4, D, device=p.device, dtype=p.dtype)
            err = (head(x).float() - (x.float() @ torch.from_numpy(wt).to(p.device) + b)).abs().max().item()
        wd = fits / f"vidore19000s0-{a.model}-headW"
        wd.mkdir(parents=True, exist_ok=True)
        np.savez(wd / "pca.npz", mean=np.zeros(D, np.float32), components=wt.astype(np.float32))
        wn = np.linalg.norm(wt, axis=1)
        info.update({
            "head_module": name, "head_dtype": str(p.dtype), "linearity_max_abs_err": err,
            "bias_norm": float(b.norm()), "bias_abs_max": float(b.abs().max()),
            # typical |W x| for a UNIT-norm input (what the cache stores), for scale against |b|
            "W_frob": float(np.linalg.norm(wt)),
            "W_unit_input_norm_rms": float(np.linalg.norm(wt) / np.sqrt(D)),
            "W_row_norm_mean": float(wn.mean()),
            "headW_path": str(wd / "pca.npz"),
        })
    out = Path("runs/r1_cert") / f"e2_projections_{a.model}.json"
    out.write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
