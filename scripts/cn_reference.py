"""Reference check on vidore/docvqa_test_subsampled (1:1 query->image; published ColQwen2.5/
ColNomic nDCG@5 ~90). Validates a ColQwen2_5-class model end-to-end in this colpali env.

env: CN_MODEL (hf id), CN_BASE (optional; if set -> base+load_adapter, else direct load),
     CN_MAXPX (longest_edge, default 1806336)."""
import os
import numpy as np
import torch
from datasets import load_dataset

from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

MODEL = os.environ["CN_MODEL"]
BASE = os.environ.get("CN_BASE")
HIRES = int(os.environ.get("CN_MAXPX", "1806336"))

ds = load_dataset("vidore/docvqa_test_subsampled", split="test")
rows = list(range(len(ds)))
q_rows = [i for i in rows if ds[i].get("query")]
print(f"MODEL={MODEL} BASE={BASE} HIRES={HIRES} | corpus={len(rows)} queries={len(q_rows)}")

if BASE:
    model = ColQwen2_5.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cuda:0",
                                       attn_implementation="sdpa").eval()
    model.load_adapter(MODEL)
else:
    model = ColQwen2_5.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0",
                                       attn_implementation="sdpa").eval()
proc = ColQwen2_5_Processor.from_pretrained(MODEL)
proc.image_processor.size = {"shortest_edge": 3136, "longest_edge": HIRES}


def emb(fn, items, bs):
    out = []
    for i in range(0, len(items), bs):
        b = fn(items[i:i + bs]).to(model.device)
        with torch.no_grad():
            out.extend(list(torch.unbind(model(**b).to("cpu").float())))
    return out


de = emb(proc.process_images, [ds[i]["image"].convert("RGB") for i in rows], 2)
qe = emb(proc.process_queries, [ds[i]["query"] for i in q_rows], 16)
scores = torch.cat([proc.score_multi_vector(qe[i:i + 8], de) for i in range(0, len(qe), 8)], dim=0)
ndcg5, r1 = [], []
for k, qr in enumerate(q_rows):
    rank = scores[k].argsort(descending=True).tolist().index(qr) + 1
    r1.append(1.0 if rank == 1 else 0.0)
    ndcg5.append(1.0 / np.log2(rank + 1) if rank <= 5 else 0.0)
print(f"=== {MODEL} on docvqa: recall@1={np.mean(r1):.3f}  nDCG@5={np.mean(ndcg5):.3f}  n={len(q_rows)} ===")
