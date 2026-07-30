"""Dump ColEmbed v2's full 4096-d *query* patch vectors for the SÚJB queries.

Needed for the union-PCA ablation: the cached corpus only has document patches, so
to fit a PCA basis that sees both modalities we embed the queries once at full dim
(no reduction) and save their real (non-padding) patch vectors. GPU.

    CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/colembed_dump_query_patches.py \
        --out data/index/vidore_v3/_pca/query_patches.npz
"""

import argparse

import numpy as np
import torch

from bench.adapters import build_adapter
from bench.config import load_model_config
from bench.schema import load_queries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nemotron-colembed-v2-8b")  # full 4096-d (embedding_dim null)
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    adapter = build_adapter(load_model_config(a.model))
    texts = load_queries(a.dataset)["text"].tolist()
    embs = adapter.embed_texts(texts, is_query=True)  # multi-vectors, no reduction
    if isinstance(embs, torch.Tensor):
        x = embs.reshape(-1, embs.shape[-1])
    else:
        x = torch.cat([e.reshape(-1, e.shape[-1]) for e in embs])
    x = x.to(torch.float32).cpu().numpy()
    x = x[np.linalg.norm(x, axis=1) > 1e-6]  # drop padding rows
    from pathlib import Path

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, patches=x)
    print(f"saved {a.out}: query patches {x.shape} from {len(texts)} queries")


if __name__ == "__main__":
    main()
