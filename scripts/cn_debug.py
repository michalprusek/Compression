"""Diagnostic: does the ColNomic adapter score a query's gold page above random pages?"""
import numpy as np

from bench.adapters import build_adapter
from bench.config import load_model_config
from bench.paths import dataset_dir
from bench.schema import load_corpus, load_qrels, load_queries

cfg = load_model_config("colnomic-multimodal-7b")
ad = build_adapter(cfg)
ds = dataset_dir("vidore_v3")
corpus = load_corpus("vidore_v3").set_index("doc_id")
q = load_queries("vidore_v3", ["english"])
qr = load_qrels("vidore_v3")

quid = q.query_uid.iloc[0]
gold = qr[(qr.query_uid == quid) & (qr.relevance > 0)].doc_id.tolist()
qtext = q[q.query_uid == quid].text.iloc[0]
subset = quid.split("/")[0]
sub_docs = [d for d in corpus[corpus.subset == subset].index.tolist() if d not in gold]
docs = gold[:2] + sub_docs[:6]
paths = [str(ds / corpus.loc[d, "image_path"]) for d in docs]

print("query:", qtext[:90])
print("gold:", gold[:3], "subset:", subset)
qe = ad.embed_texts([qtext], is_query=True)
de = ad.embed_images(paths)
print("q emb:", type(qe).__name__, "len", len(qe), "shape0", tuple(qe[0].shape), "dtype", qe[0].dtype)
print("d emb:", type(de).__name__, "len", len(de), "shape0", tuple(de[0].shape))
sc = ad.score(qe, de)
print("score matrix shape:", tuple(sc.shape))
order = np.argsort(-np.asarray(sc[0]))
print("ranked:")
for r in order:
    d = docs[int(r)]
    print(f"  {'GOLD' if d in gold else '    '} {d}  score={float(sc[0][int(r)]):.4f}")
