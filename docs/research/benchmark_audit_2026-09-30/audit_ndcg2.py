import glob, json, math, os, sys
import numpy as np, pandas as pd

ROOT = "/data/prusek/compression-bench"
os.chdir(ROOT)
CELLS = json.loads(sys.argv[1])  # list of [cell, method_run_dir, full_point]


def find(name):
    for base in ("runs", "data/i8_runs_view"):
        p = os.path.join(base, name)
        if os.path.isdir(p):
            return p
    return None


def load(d):
    df = pd.read_parquet(f"{d}/run.parquet")
    qrels = json.load(open(f"{d}/qrels.json"))
    return df, qrels


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_variants(g, qr):
    # g: DataFrame for one query sorted by rank. returns (as_ranked, optimistic, pessimistic, n_tie_groups_touching_top10)
    ideal = sorted(qr.values(), reverse=True)[:10]
    idcg = dcg(ideal) or 1.0
    docs = g.doc_id.tolist(); sc = g.score.to_numpy()
    rel = [qr.get(d, 0) for d in docs]
    base = dcg(rel[:10]) / idcg
    # regroup by exact equal score
    order_opt = sorted(range(len(docs)), key=lambda i: (-sc[i], -rel[i]))
    order_pes = sorted(range(len(docs)), key=lambda i: (-sc[i], rel[i]))
    opt = dcg([rel[i] for i in order_opt[:10]]) / idcg
    pes = dcg([rel[i] for i in order_pes[:10]]) / idcg
    # ties touching the top 10
    order_id = sorted(range(len(docs)), key=lambda i: (-sc[i], docs[i]))
    canon = dcg([rel[i] for i in order_id[:10]]) / idcg
    top = sc[:11]
    ties = int(np.sum(np.diff(top) == 0)) if len(top) > 1 else 0
    return base, opt, pes, ties, canon


out = []
for cell, mdir, fpoint in CELLS:
    md = find(mdir)
    parts = mdir.split("_")
    # <ts>_<model>_<dataset>_image_r1_<point>_<seed>_<method>
    i = mdir.index("_image_r1_")
    head = mdir[: i]
    model_ds = head.split("_", 1)[1]
    pat = f"*_{model_ds}_image_r1_{fpoint}_s0_full"
    cands = sorted(glob.glob("runs/" + pat)) + sorted(glob.glob("data/i8_runs_view/" + pat))
    fd = cands[-1]
    mdf, mq = load(md); fdf, fq = load(fd)
    mmeta = json.load(open(f"{md}/meta.json")); fmeta = json.load(open(f"{fd}/meta.json"))
    res = {"cell": cell, "full": fd, "method": md,
           "n_pages": (fmeta["n_pages"], mmeta["n_pages"]), "nq": (fmeta["n_queries"], mmeta["n_queries"]),
           "qrels_equal": fq == mq, "topk": (fmeta.get("top_k"), mmeta.get("top_k"))}
    exp_path = None
    for base in ("runs/r1_cert/per_query",):
        pass
    rows = {}
    for tag, df, qr in (("full", fdf, fq), ("comp", mdf, mq)):
        per = {}
        dup_docs = 0; short = 0
        for q, g in df.sort_values(["query_uid", "rank"]).groupby("query_uid"):
            if g.doc_id.duplicated().any():
                dup_docs += 1
            if len(g) < 10:
                short += 1
            per[str(q)] = ndcg_variants(g, qr[str(q)])
        rows[tag] = per
        res[f"{tag}_dupdoc_queries"] = dup_docs
        res[f"{tag}_short_queries"] = short
        res[f"{tag}_uids_eq_qrels"] = set(per) == set(qr)
    common = sorted(set(rows["full"]) & set(rows["comp"]))
    res["n_common"] = len(common)
    F = np.array([rows["full"][u] for u in common]); C = np.array([rows["comp"][u] for u in common])
    res["ndcg_full"] = F[:, 0].mean(); res["ndcg_comp"] = C[:, 0].mean()
    res["deficit"] = (F[:, 0] - C[:, 0]).mean()
    # tie sensitivity
    res["tie_queries_full"] = int((F[:, 3] > 0).sum()); res["tie_queries_comp"] = int((C[:, 3] > 0).sum())
    res["tie_changes_full"] = int((F[:, 1] != F[:, 2]).sum()); res["tie_changes_comp"] = int((C[:, 1] != C[:, 2]).sum())
    res["deficit_worstcase_for_comp"] = (F[:, 1] - C[:, 2]).mean()  # full optimistic, comp pessimistic
    res["deficit_bestcase_for_comp"] = (F[:, 2] - C[:, 1]).mean()
    res["max_ndcg"] = float(max(F[:, 0].max(), C[:, 0].max()))
    # doc overlap sanity: fraction of compressed top-100 docs present in full top-100
    res["per_query"] = {u: [round(x, 7) for x in (rows["full"][u][0], rows["comp"][u][0], rows["full"][u][1], rows["full"][u][2], rows["comp"][u][1], rows["comp"][u][2], rows["full"][u][4], rows["comp"][u][4])] for u in common}
    out.append(res)

for r in out:
    pq = r.pop("per_query")
    print(json.dumps(r, default=str))
    # write per-query for local comparison to stdout marker
    print("PQ", r["cell"], json.dumps(pq))
