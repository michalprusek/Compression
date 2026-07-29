"""Low-level: embed query0 + its gold image + 4 others; compare manual MaxSim vs
score_multi_vector; check embedding normalization. Isolates embedding-bug vs scoring-bug."""
import torch
from datasets import load_dataset

from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

ds = load_dataset("vidore/docvqa_test_subsampled", split="test")
model = ColQwen2_5.from_pretrained("nomic-ai/colqwen2.5-7B-base", torch_dtype=torch.bfloat16,
                                   device_map="cuda:0", attn_implementation="sdpa").eval()
model.load_adapter("nomic-ai/colnomic-embed-multimodal-7b")
proc = ColQwen2_5_Processor.from_pretrained("nomic-ai/colnomic-embed-multimodal-7b")
proc.image_processor.size = {"shortest_edge": 3136, "longest_edge": 1806336}


def emb(fn, items):
    b = fn(items).to(model.device)
    with torch.no_grad():
        return [t.float().cpu() for t in torch.unbind(model(**b))]


qe = emb(proc.process_queries, [ds[0]["query"]])[0]  # [tq,128]
de = emb(proc.process_images, [ds[i]["image"].convert("RGB") for i in range(5)])  # gold = idx 0
print("query:", ds[0]["query"][:70])
print("query token norms (first 6):", [round(x, 3) for x in qe.norm(dim=1)[:6].tolist()], "| n_tok:", qe.shape[0])
print("doc0 token norms (first 6):", [round(x, 3) for x in de[0].norm(dim=1)[:6].tolist()], "| n_tok:", de[0].shape[0])
print("\nmanual MaxSim (sum_q max_d q.d):")
for j, d in enumerate(de):
    sim = qe @ d.T
    print(f"  doc{j} {'GOLD' if j == 0 else '    '}: {float(sim.max(dim=1).values.sum()):.3f}")
sm = proc.score_multi_vector([qe], de)
print("\nscore_multi_vector row:", [round(x, 3) for x in sm[0].tolist()])
