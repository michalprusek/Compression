#!/usr/bin/env python3
"""MUVERA reference reproduction on BEIR (external-review request).

Reproduces the MUVERA operating regime (Dhulipala et al., NeurIPS 2024) with OUR
FDE implementation (src/bench/mvcomp/fde.py) on a BEIR dataset from their eval set
(default ArguAna, 8.7k docs), using ColBERTv2 token embeddings as in the paper.

Reported: 1-Recall@N (fraction of queries whose exact-Chamfer top-1 doc appears in
the FDE-only top-N) and Recall@100 of the Chamfer top-10, for FDE dims ~5k/10k
(the regime where MUVERA reports ~95% recall with <=100 candidates), plus end-task
nDCG@10 of exact Chamfer vs FDE->rescore against BEIR qrels.

Run on kajman (separate env; bench.mvcomp.fde needs only torch):
  PYTHONPATH=/data/prusek/compression-bench/src /data/prusek/pylate_env/bin/python \
      scripts/muvera_beir_repro.py --dataset arguana
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch


def load_beir(name: str):
    from datasets import load_dataset

    corpus = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels = load_dataset(f"BeIR/{name}-qrels", split="test")
    docs = {str(r["_id"]): (r.get("title") or "") + " " + r["text"] for r in corpus}
    qs = {str(r["_id"]): r["text"] for r in queries}
    rels: dict[str, dict[str, int]] = {}
    for r in qrels:
        rels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    qs = {k: v for k, v in qs.items() if k in rels}
    return docs, qs, rels


def encode(model, texts, is_query, bs):
    embs = model.encode(texts, is_query=is_query, batch_size=bs,
                        show_progress_bar=True, convert_to_numpy=False)
    out = []
    for e in embs:
        t = e if isinstance(e, torch.Tensor) else torch.tensor(np.asarray(e))
        t = t.float()
        t = t[t.norm(dim=-1) > 1e-6]  # strip padding rows if any
        out.append(t)
    return out


def chamfer_topk(qmats, dmats, k, device, dbatch=2048):
    """Exact Chamfer (MaxSim) scores -> per-query scores matrix [nq, nd] (float32 CPU)."""
    nd = len(dmats)
    scores = torch.zeros(len(qmats), nd)
    dev_q = [q.to(device) for q in qmats]
    for s in range(0, nd, dbatch):
        chunk = dmats[s:s + dbatch]
        lens = [d.shape[0] for d in chunk]
        pad = torch.nn.utils.rnn.pad_sequence(chunk, batch_first=True).to(device)  # [B,T,D]
        for qi, q in enumerate(dev_q):
            sim = torch.einsum("qd,btd->bqt", q, pad)  # [B, Tq, Td]
            mask = torch.arange(pad.shape[1], device=device)[None, :] >= torch.tensor(
                lens, device=device)[:, None]
            sim = sim.masked_fill(mask[:, None, :], -1e4)
            scores[qi, s:s + len(chunk)] = sim.max(-1).values.sum(-1).float().cpu()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="arguana")
    ap.add_argument("--model", default="lightonai/colbertv2.0")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-json", default="runs/muvera_beir_repro.json")
    a = ap.parse_args()

    from pylate import models

    from bench.mvcomp.fde import FDEConfig, fde_doc, fde_query

    device = "cuda" if torch.cuda.is_available() else "cpu"
    docs, qs, rels = load_beir(a.dataset)
    doc_ids = list(docs)
    q_ids = list(qs)
    print(f"{a.dataset}: {len(doc_ids)} docs, {len(q_ids)} queries with qrels")

    model = models.ColBERT(model_name_or_path=a.model, device=device)
    dmats = encode(model, [docs[d] for d in doc_ids], is_query=False, bs=a.batch_size)
    qmats = encode(model, [qs[q] for q in q_ids], is_query=True, bs=a.batch_size)
    toks = [d.shape[0] for d in dmats]
    print(f"doc tokens mean={np.mean(toks):.1f}, dim={dmats[0].shape[1]}")

    print("exact Chamfer scoring ...")
    ch = chamfer_topk(qmats, dmats, 100, device)
    ch_rank = torch.argsort(ch, dim=1, descending=True)

    # end-task nDCG@10 helper
    def ndcg10(order_rows):
        vals = []
        for qi, qid in enumerate(q_ids):
            rel = rels[qid]
            gains = [rel.get(doc_ids[j], 0) for j in order_rows[qi][:10].tolist()]
            dcg = sum(g / math.log2(r + 2) for r, g in enumerate(gains))
            ideal = sorted(rel.values(), reverse=True)[:10]
            idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
            vals.append(dcg / idcg if idcg > 0 else 0.0)
        return float(np.mean(vals))

    results = {"dataset": a.dataset, "n_docs": len(doc_ids), "n_queries": len(q_ids),
               "doc_tokens_mean": float(np.mean(toks)),
               "chamfer_ndcg10": ndcg10(ch_rank), "fde": {}}
    print(f"exact Chamfer nDCG@10 = {results['chamfer_ndcg10']:.4f}")

    for (reps, ksim, dproj) in [(20, 5, 16), (20, 4, 16), (16, 5, 32)]:
        cfg = FDEConfig(reps=reps, ksim=ksim, dproj=dproj, seed=0)
        dim = cfg.dim(dmats[0].shape[1])
        qf = torch.stack([fde_query(q.to(device), cfg) for q in qmats])
        df = torch.stack([fde_doc(d.to(device), cfg) for d in dmats])
        fs = (qf @ df.T).cpu()
        f_rank = torch.argsort(fs, dim=1, descending=True)
        # 1-Recall@N: Chamfer top-1 inside FDE top-N
        top1 = ch_rank[:, 0]
        rec = {}
        for N in (10, 50, 100):
            hit = sum(1 for qi in range(len(q_ids))
                      if top1[qi].item() in set(f_rank[qi, :N].tolist()))
            rec[f"1-recall@{N}"] = hit / len(q_ids)
        # Recall@100 of Chamfer top-10
        r100 = []
        for qi in range(len(q_ids)):
            t10 = set(ch_rank[qi, :10].tolist())
            f100 = set(f_rank[qi, :100].tolist())
            r100.append(len(t10 & f100) / 10)
        # FDE -> exact rescore of top-100
        rs_orders = []
        for qi in range(len(q_ids)):
            cand = f_rank[qi, :100]
            sub = ch[qi, cand]
            rs_orders.append(cand[torch.argsort(sub, descending=True)])
        key = f"r{reps}k{ksim}p{dproj}(dim={dim})"
        results["fde"][key] = {
            **{k: round(v, 4) for k, v in rec.items()},
            "chamfer-top10-recall@100": round(float(np.mean(r100)), 4),
            "fde_only_ndcg10": round(ndcg10(f_rank), 4),
            "fde_rescore100_ndcg10": round(ndcg10(torch.stack(rs_orders)), 4),
        }
        print(key, json.dumps(results["fde"][key]))

    Path(a.out_json).parent.mkdir(exist_ok=True, parents=True)
    Path(a.out_json).write_text(json.dumps(results, indent=2))
    print("wrote", a.out_json)


if __name__ == "__main__":
    main()
