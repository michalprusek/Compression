"""Embed and persist query multi-vectors once per (model, dataset, languages) so the
offline engine (bench.mvcomp.offline) never needs a GPU forward pass per method config.

    .venv/bin/python scripts/r1_dump_queries.py --model nemotron-colembed-v2-8b \
        --dataset vidore_v3 --languages czech,czech_paraphrase
"""

import argparse
from pathlib import Path

import numpy as np


def load_query_npz(path):
    import torch

    z = np.load(path, allow_pickle=True)
    flat = torch.from_numpy(z["flat"].astype(np.float32))
    return list(z["uids"]), list(torch.split(flat, z["lens"].tolist()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--languages", default=None)
    a = ap.parse_args()

    import torch

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_dataset_config, load_model_config
    from bench.schema import load_queries

    cfg = load_model_config(a.model)
    langs = a.languages.split(",") if a.languages else load_dataset_config(a.dataset).languages
    queries = load_queries(a.dataset, langs)
    adapter = build_adapter(cfg)
    embs = adapter.embed_texts(queries["text"].tolist(), is_query=True)
    items = [e.detach().float().cpu() for e in (list(embs) if not isinstance(embs, list) else embs)]
    items = [t[t.norm(dim=-1) > 1e-6] for t in items]  # strip padding rows
    out = paths.INDEX_DIR / a.dataset / cfg.name / f"_queries_{'-'.join(langs)}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        lens=np.array([len(t) for t in items], dtype=np.int32),
        flat=torch.cat(items).numpy().astype(np.float16),
        uids=np.array(queries["query_uid"].tolist()),
    )
    print(f"wrote {out} ({len(items)} queries)")


if __name__ == "__main__":
    main()
