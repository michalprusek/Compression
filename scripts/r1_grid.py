"""R1 grid driver: expand configs/r1_grid.yaml into MethodSpecs and evaluate each on a
corpus point via the offline engine. Resumable: existing run dirs are skipped.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_grid.py \
        --model nemotron-colembed-v2-8b --dataset vidore_v3 --point all --fit-tag vidore19000s0
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_grid.py \
        --model colnomic-multimodal-7b --dataset vidore_v3 --point 2000 --seed s0 --fit-tag vidore2000

A "point" is a scale-ladder size (e.g. "2000") resolved via the dataset's
data/index/<dataset>/_r1_ladder.json manifest, or "all" for the full corpus (no ladder).
--fit-tag selects which corpus's PCA/PQ artifacts to load, so a foreign fit-tag runs the
fit-transfer ablation. Run dirs are named <ts>_<model>_<dataset>_image_r1_<point>_<seed>_<method>,
or with --tag-suffix set: ..._<method>_<suffix> — use it for fit-transfer runs so they don't
collide with the base run's skip-glob (same point/seed/method, foreign --fit-tag).
"""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from bench import paths
from bench.mvcomp.fde import FDEConfig
from bench.mvcomp.offline import MethodSpec, bytes_per_page, offline_search, write_run


def _fit(fit_tag: str, kind: str, arg) -> str:
    """Artifact path convention: <INDEX_DIR>/_r1_fits/<fit_tag>/<kind><arg>.npz

    Absolute, rooted at paths.INDEX_DIR (= BENCH_DATA_ROOT/index): offline._load_npz
    resolves relative strings against REPO_ROOT, which diverges from DATA_ROOT on
    kajman (BENCH_DATA_ROOT=/data) — a repo-relative path would FileNotFoundError
    there for every fit-dependent spec."""
    return str(paths.INDEX_DIR / "_r1_fits" / fit_tag / f"{kind}{arg}.npz")


def _pool_tag(ratios) -> str:
    """Readable, filesystem/glob-safe tag for a pool ladder, e.g. [0.5,0.25] -> 'pool50-25'."""
    return "pool" + "-".join(str(int(r * 100)) for r in ratios)


def expand_grid(grid: dict, family: str, fit_tag: str = "FIT") -> list[MethodSpec]:
    """Expand the declarative grid for one model family into concrete MethodSpecs.

    Every spec gets a unique, readable, glob-safe ``name`` (used verbatim in the run-dir
    tag). PCA/PQ artifact paths are resolved through ``fit_tag`` so the same grid can be
    replayed against a foreign corpus's fits for the fit-transfer ablation."""
    f = grid["families"][family]
    specs = [MethodSpec(name="full")]

    for k in f["pca_dims"]:
        specs.append(MethodSpec(name=f"pca{k}", pca_path=_fit(fit_tag, "pca", ""), pca_dim=k))

    for pq in f["pq"]:
        specs.append(MethodSpec(
            name=f"pcapq{pq['pca']}m{pq['m']}",
            pca_path=_fit(fit_tag, "pca", ""), pca_dim=pq["pca"],
            pq_path=_fit(fit_tag, "pqpca", f"{pq['pca']}_m{pq['m']}"),
        ))

    for b in f["binary"]:
        nm = f"bin-pca{b['pca']}" if b["pca"] else "bin"
        specs.append(MethodSpec(
            name=nm, binary=True,
            pca_path=_fit(fit_tag, "pca", "") if b["pca"] else None, pca_dim=b["pca"],
        ))

    for b in f["binary_query_also"]:
        nm = f"binsym-pca{b['pca']}" if b["pca"] else "binsym"
        specs.append(MethodSpec(
            name=nm, binary=True, binary_query=True,
            pca_path=_fit(fit_tag, "pca", "") if b["pca"] else None, pca_dim=b["pca"],
        ))

    for b in f.get("eq", []):
        specs.append(MethodSpec(name=f"eq{b}", ss_path=_fit(fit_tag, "ss", ""), eq_bits=b))

    for ratios in f["pools"]:
        specs.append(MethodSpec(name=_pool_tag(ratios), pool_ratios=tuple(ratios)))

    for st in f["stacks"]:
        parts = ["stack"]
        if st.get("pool"):
            parts.append(_pool_tag(st["pool"]))
        if st.get("pca"):
            parts.append(f"pca{st['pca']}")
        if st.get("m"):
            parts.append(f"m{st['m']}")
        if st.get("binary"):
            parts.append("bin")
        specs.append(MethodSpec(
            name="-".join(parts),
            pool_ratios=tuple(st.get("pool", ())),
            pca_path=_fit(fit_tag, "pca", "") if st.get("pca") else None,
            pca_dim=st.get("pca", 0),
            pq_path=_fit(fit_tag, "pqpca", f"{st['pca']}_m{st['m']}") if st.get("m") else None,
            binary=bool(st.get("binary")),
        ))

    for fd in f["fde"]:
        cfg = FDEConfig(reps=fd["reps"], ksim=fd["ksim"], dproj=fd["dproj"])
        for rk in f["fde_rescore"]:
            nm = f"fde-r{fd['reps']}k{fd['ksim']}p{fd['dproj'] or 0}" + (f"-rs{rk}" if rk else "")
            specs.append(MethodSpec(name=nm, fde=cfg, fde_rescore=rk))

    return specs


def _spec_meta(spec: MethodSpec) -> dict:
    """asdict of the spec with the nested FDEConfig flattened to a JSON-safe dict."""
    d = asdict(spec)  # asdict recurses: fde -> dict|None, pool_ratios -> tuple
    d["pool_ratios"] = list(spec.pool_ratios)
    return d


def _ndcg10(uids, doc_ids, scores, idx, qrels_dict) -> float:
    """Inline nDCG@10 for the just-written run (operator watches these live)."""
    from ranx import Qrels, Run, evaluate

    run = {
        str(uid): {doc_ids[int(idx[qi, r])]: float(scores[qi, r]) for r in range(idx.shape[1])}
        for qi, uid in enumerate(uids)
    }
    q = {k: v for k, v in qrels_dict.items() if k in run}
    if not q:
        return 0.0
    from bench.eval.ties import deterministic_run
    r = deterministic_run({k: run[k] for k in q})
    return float(evaluate(Qrels(q), Run(r), "ndcg@10", make_comparable=True))


def measure_avg_tokens(cache, page_indices, device: str = "cpu") -> float:
    """Mean real (non-padding) token count per page over the selected subset — one cheap
    pass over the cache; feeds bytes_per_page, which applies pool ratios itself."""
    total = n = 0
    for _, page in cache.iter_pages(page_indices, device=device):
        total += int(page.shape[0])
        n += 1
    return total / max(n, 1)


def run_grid(
    *, cache, page_indices, doc_ids, uids, q_embs, specs, qrels_dict, runs_dir,
    model, dataset, point, seed, fit_tag, d_native, avg_tokens,
    top_k: int = 100, device: str = "cpu", batch_pages: int = 256, ts: str | None = None,
    tag_suffix: str = "", transform_workers: int = 0,
) -> list[dict]:
    """Evaluate every spec on one resolved (cache, subset, queries) point and write a run
    dir per spec. Resumable: any spec with a COMPLETED run dir (any timestamp,
    meta.json present — write_run writes it last) is skipped; a partial dir from a
    crashed run is re-run under a fresh timestamp, so no collision. Returns one summary
    dict per NEWLY written run. ``page_indices`` and ``doc_ids`` are position-aligned
    (doc_ids[i] is the doc at page_indices[i]).

    ``tag_suffix``: fit-transfer ablation runs share (point, seed, method) with the base
    run but load a FOREIGN --fit-tag; without a distinguishing suffix their tag collides
    with the base run's skip-glob and gets silently skipped. Set to append
    ``_{tag_suffix}`` to the tag (and thus the run-dir name), keeping the two disjoint."""
    ts = ts or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for spec in specs:
        tag = f"r1_{point}_{seed}_{spec.name}"
        if tag_suffix:
            tag = f"{tag}_{tag_suffix}"
        # only a COMPLETED run counts: meta.json is written last by write_run, so a
        # partial dir left by a crash between mkdir and the writes must not block a rerun
        existing = [d for d in runs_dir.glob(f"*_{model}_{dataset}_image_{tag}")
                    if (d / "meta.json").exists()]
        if existing:
            print(f"[skip] {spec.name}: run dir exists ({existing[0].name})")
            continue

        run_name = f"{ts}_{model}_{dataset}_image_{tag}"
        scores, idx = offline_search(
            cache, page_indices, q_embs, spec, top_k=top_k, batch_pages=batch_pages,
            device=device, transform_workers=transform_workers,
        )
        bpp = bytes_per_page(spec, avg_tokens, d_native)
        meta = {
            "method": spec.name, "point": point, "seed": seed, "fit_tag": fit_tag,
            "tag_suffix": tag_suffix,
            "bytes_per_page": bpp, "avg_tokens": avg_tokens,
            "model": model, "dataset": dataset,
            "d_native": d_native, "n_pages": len(page_indices), "n_queries": len(uids),
            "top_k": top_k, "timestamp": ts, "spec": _spec_meta(spec),
        }
        write_run(runs_dir, run_name, uids, doc_ids, scores, idx, qrels_dict, meta)
        ndcg = _ndcg10(uids, doc_ids, scores, idx, qrels_dict)
        print(f"[ok] {spec.name:28s} ndcg@10={ndcg:.4f}  bytes/page={bpp:>10.0f}  -> {run_name}")
        results.append({"method": spec.name, "ndcg@10": ndcg, "bytes_per_page": bpp, "run_name": run_name})

    return results


def _resolve_queries_npz(explicit, index_dir, dataset, model_name) -> Path:
    if explicit:
        return Path(explicit)
    hits = sorted((index_dir / dataset / model_name).glob("_queries_*.npz"))
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(
        f"--queries-npz required: found {len(hits)} _queries_*.npz under "
        f"{index_dir / dataset / model_name} ({[p.name for p in hits]})"
    )


def corpus_block_order(corpus) -> list[str]:
    """Subset first-appearance order in the corpus — the ONLY order in which per-subset
    caches concatenate into a corpus-aligned page index. Empty for flat corpora."""
    if "subset" not in getattr(corpus, "columns", ()):
        return []
    return list(dict.fromkeys(corpus["subset"].astype(str)))


def resolve_cache_sources(cache_dirs, dataset, model_name, corpus) -> list[Path]:
    """Cache dirs for (dataset, model), guaranteed to be a corpus-ALIGNED page index.

    CorpusCache concatenates its sources in the order given and addresses pages purely by
    global position; the chunk files carry no doc ids. So when a model's cache is split per
    corpus subset (``mv_subset_<block>`` — ColEmbed on ViDoRe, which has no ``mv_pooled_all``),
    those dirs must be concatenated in the corpus's own subset first-appearance order. Any
    other order silently retrieves the WRONG document for every page whose block moved, and
    that failure scores as a plausible mid-range number rather than raising: an alphabetical
    shell glob over ``mv_subset_*`` cost this study four ColEmbed/ViDoRe pooling runs, where
    five of the eight blocks were scrambled to nDCG@10 = 0.0000 and the three blocks that
    happened to keep their offset carried the reported 0.2355 (against a true 0.6375).

    Hence: build the list here when the caller gives none, and reject a mis-ordered one when
    the caller does. Callers must never assemble subset dirs by globbing.
    """
    blocks = corpus_block_order(corpus)
    base = paths.INDEX_DIR / dataset / model_name / "image"
    if cache_dirs:
        sources = [Path(c) for c in cache_dirs]
        got = [p.name[len("mv_subset_"):] for p in sources if p.name.startswith("mv_subset_")]
        if got and got != blocks:
            raise SystemExit(
                f"--cache-dir mv_subset_* order is not the {dataset} corpus block order.\n"
                f"  got : {got}\n"
                f"  want: {blocks}\n"
                "CorpusCache addresses pages by POSITION, so a permuted or partial subset list "
                "silently retrieves the wrong documents instead of failing. An alphabetical "
                "shell glob is the usual cause — iterate the corpus block order instead."
            )
        return sources
    pooled = base / "mv_pooled_all"
    subset_dirs = [base / f"mv_subset_{b}" for b in blocks]
    if not pooled.is_dir() and blocks and all(d.is_dir() for d in subset_dirs):
        return subset_dirs
    return [pooled]  # absent -> CorpusCache raises the usual "no mv_*.npz in ..."


def _resolve_subset(point, seed, dataset, corpus):
    """(page_indices, doc_ids, manifest_query_uids|None) for a ladder point or 'all'."""
    corpus_doc_ids = corpus["doc_id"].astype(str).tolist()
    if point == "all":
        return list(range(len(corpus_doc_ids))), corpus_doc_ids, None

    manifest = json.loads((paths.INDEX_DIR / dataset / "_r1_ladder.json").read_text())
    if point not in manifest["points"] or seed not in manifest["points"][point]:
        avail = {p: sorted(s) for p, s in manifest["points"].items()}
        raise SystemExit(f"point/seed {point}/{seed} not in ladder manifest; available: {avail}")
    pos_of_doc = {d: i for i, d in enumerate(corpus_doc_ids)}
    point_docs = [str(d) for d in manifest["points"][point][seed]]
    page_indices = [pos_of_doc[d] for d in point_docs]  # global cache indices, position-aligned
    manifest_queries = {str(u) for u in manifest["queries"]}
    return page_indices, point_docs, manifest_queries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--point", required=True, help="ladder size (e.g. '2000') or 'all'")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--family", default=None,
                    help="override the native-dim grid family (see configs/r1_grid.yaml)")
    ap.add_argument("--fit-tag", required=True, help="which corpus's PCA/PQ fits to load")
    ap.add_argument("--tag-suffix", default="",
                    help="appended to the run-dir tag (r1_<point>_<seed>_<method>_<suffix>); "
                         "set this for fit-transfer ablation runs (foreign --fit-tag) so they "
                         "don't collide with the base run's skip-glob")
    ap.add_argument("--only", default=None, help="comma-separated method-name filter")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--transform-workers", type=int, default=0,
                    help="process-parallel doc-side transform workers for pool/stack specs "
                         "(scipy pooling is single-threaded and CPU-bound); 0 = serial")
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--queries-npz", default=None, help="explicit query dump; else auto-derived")
    ap.add_argument("--cache-dir", action="append", default=None,
                    help="mv cache dir (repeatable, IN corpus order); default "
                         "<index>/<dataset>/<model>/image/mv_pooled_all, falling back to the "
                         "per-subset mv_subset_* dirs in corpus block order")
    a = ap.parse_args()

    from bench.config import load_model_config
    from bench.schema import load_corpus, load_qrels, qrels_to_ranx_dict
    from bench.mvcomp.cache_index import CorpusCache
    from r1_dump_queries import load_query_npz

    cfg = load_model_config(a.model)
    model_name = cfg.name

    corpus = load_corpus(a.dataset)
    sources = resolve_cache_sources(a.cache_dir, a.dataset, model_name, corpus)
    cache = CorpusCache(sources)
    # Page indices are corpus POSITIONS (see _resolve_subset), so a cache that does not span
    # exactly the corpus is misaligned by construction — fail instead of scoring shifted docs.
    if cache.n_pages != len(corpus):
        raise SystemExit(
            f"cache spans {cache.n_pages} pages but the {a.dataset} corpus has {len(corpus)}; "
            f"page indices are corpus positions, so the two must match exactly.\n"
            f"  sources: {[str(s) for s in sources]}"
        )

    # native token dim from the first cached page -> which grid family to expand
    _, first_page = next(cache.iter_pages([0], device="cpu"))
    d_native = int(first_page.shape[-1])
    # --family overrides the native-dim dispatch. Used by the PCA-curve run (item F), which
    # needs a spec list that must NOT become part of what a normal ColEmbed run expands to:
    # the canonical family defines the grid the ledger counts come from, so growing it would
    # move numbers the paper quotes. Default is unchanged.
    family = a.family or str(d_native)
    grid = yaml.safe_load(open(paths.CONFIGS_DIR / "r1_grid.yaml"))
    if family not in grid["families"]:
        raise SystemExit(f"no grid family for native dim {d_native}; have {list(grid['families'])}")

    specs = expand_grid(grid, family, fit_tag=a.fit_tag)
    if a.only:
        wanted = {s.strip() for s in a.only.split(",")}
        specs = [s for s in specs if s.name in wanted]
        missing = wanted - {s.name for s in specs}
        if missing:
            raise SystemExit(f"--only names not in grid: {sorted(missing)}")
    print(f"family={family} d_native={d_native} -> {len(specs)} method(s); cache n_pages={cache.n_pages}")

    qrels = load_qrels(a.dataset)
    page_indices, doc_ids, manifest_queries = _resolve_subset(a.point, a.seed, a.dataset, corpus)
    subset_docs = set(doc_ids)

    qpath = _resolve_queries_npz(a.queries_npz, paths.INDEX_DIR, a.dataset, model_name)
    dump_uids, dump_embs = load_query_npz(qpath)
    dump_uids = [str(u) for u in dump_uids]
    emb_of = dict(zip(dump_uids, dump_embs))

    # a query is kept if it is in the ladder manifest (when using a ladder point) AND has
    # at least one relevant doc inside the selected page subset
    qrels_by_q: dict[str, set] = {}
    for row in qrels.itertuples(index=False):
        qrels_by_q.setdefault(str(row.query_uid), set()).add(str(row.doc_id))
    uids, q_embs = [], []
    for u in dump_uids:  # dump order -> stable, aligned uids/q_embs
        if manifest_queries is not None and u not in manifest_queries:
            continue
        if not (qrels_by_q.get(u, set()) & subset_docs):
            continue
        uids.append(u)
        q_embs.append(emb_of[u])
    if not uids:
        raise SystemExit("no queries left after manifest/qrels-in-subset filtering")

    qsel = qrels[qrels["query_uid"].astype(str).isin(set(uids))]
    qrels_dict = qrels_to_ranx_dict(qsel)
    avg_tokens = measure_avg_tokens(cache, page_indices, device=a.device)
    print(f"point={a.point} seed={a.seed}: {len(page_indices)} pages, {len(uids)} queries, "
          f"avg_tokens={avg_tokens:.1f}, queries={qpath.name}")

    results = run_grid(
        cache=cache, page_indices=page_indices, doc_ids=doc_ids, uids=uids, q_embs=q_embs,
        specs=specs, qrels_dict=qrels_dict, runs_dir=paths.RUNS_DIR,
        model=model_name, dataset=a.dataset, point=a.point, seed=a.seed, fit_tag=a.fit_tag,
        d_native=d_native, avg_tokens=avg_tokens, top_k=a.top_k, device=a.device,
        tag_suffix=a.tag_suffix, transform_workers=a.transform_workers,
    )
    print(f"done: {len(results)} new run(s), {len(specs) - len(results)} skipped")


if __name__ == "__main__":
    main()
