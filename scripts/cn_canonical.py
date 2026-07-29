"""Canonical colpali-engine usage for ColNomic, to isolate adapter bugs.
Tests query vs gold + 40 random finance_fr docs. If gold ranks top here but not via the
bench adapter, the adapter's trimming/score-batching is wrong."""
import torch
from PIL import Image

from bench.paths import dataset_dir
from bench.schema import load_corpus, load_qrels, load_queries

from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
from peft import PeftModel

ds = dataset_dir("vidore_v3")
corpus = load_corpus("vidore_v3").set_index("doc_id")
q = load_queries("vidore_v3", ["english"])
qr = load_qrels("vidore_v3")
quid = q.query_uid.iloc[0]
qtext = q[q.query_uid == quid].text.iloc[0]
gold = qr[(qr.query_uid == quid) & (qr.relevance > 0)].doc_id.tolist()
sub = [d for d in corpus[corpus.subset == "finance_fr"].index.tolist() if d not in gold]
docs = gold[:3] + sub[:40]
paths = [str(ds / corpus.loc[d, "image_path"]) for d in docs]
print("query:", qtext[:80], "| gold:", gold[:3], "| docs:", len(docs))

import os
MODE = os.environ.get("CN_LOAD", "direct")
if MODE == "direct":  # model-card canonical
    model = ColQwen2_5.from_pretrained("nomic-ai/colnomic-embed-multimodal-7b",
                                       torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
else:  # base + peft merge
    base = ColQwen2_5.from_pretrained("nomic-ai/colqwen2.5-7B-base", torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = PeftModel.from_pretrained(base, "nomic-ai/colnomic-embed-multimodal-7b").merge_and_unload().to("cuda").eval()
proc = ColQwen2_5_Processor.from_pretrained("nomic-ai/colnomic-embed-multimodal-7b")
print("LOAD MODE:", MODE, "| is PeftModel:", type(model).__name__)


def embed_q(texts):
    b = proc.process_queries(texts).to(model.device)
    with torch.no_grad():
        return model(**b)


def embed_i(images):
    b = proc.process_images(images).to(model.device)
    with torch.no_grad():
        return model(**b)


qe = embed_q([qtext])  # [1, Tq, D] padded
imgs = [Image.open(p).convert("RGB") for p in paths]
# embed docs in small batches, keep as list of FULL padded tensors (canonical colpali)
de = []
for i in range(0, len(imgs), 4):
    out = embed_i(imgs[i:i + 4])
    de.extend(list(torch.unbind(out.to("cpu").float())))
qe = list(torch.unbind(qe.to("cpu").float()))
scores = proc.score_multi_vector(qe, de)  # [1, N]
order = scores[0].argsort(descending=True)
print("CANONICAL (no trim) ranking:")
for rank, idx in enumerate(order.tolist()[:12], 1):
    d = docs[idx]
    print(f"  {rank:2d} {'GOLD' if d in gold else '    '} {d}  {float(scores[0][idx]):.3f}")
print("score range:", round(float(scores.min()), 2), "-", round(float(scores.max()), 2))
