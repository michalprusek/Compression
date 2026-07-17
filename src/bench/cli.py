"""bench CLI: prepare-data | prepare-ocr | run | report | compare | inspect."""

import json
import logging
import time
from datetime import datetime, timezone
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from bench import paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("bench")

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
console = Console()

ARMS_HELP = (
    "image | text-provided | text-<engine> (e.g. text-docling, text-mineru) | "
    "render-<source> (text rendered to synthetic page images, e.g. render-provided)"
)


@app.command("prepare-data")
def prepare_data(dataset: str = typer.Option(..., help="vidore_v3 | mmdocir")):
    """Convert a raw HF dataset into the unified corpus/queries/qrels schema."""
    from bench.datasets import PREPARERS

    if dataset not in PREPARERS:
        raise typer.BadParameter(f"unknown dataset '{dataset}', available: {sorted(PREPARERS)}")
    PREPARERS[dataset]()


@app.command("prepare-ocr")
def prepare_ocr(
    dataset: str = typer.Option(...),
    engine: str = typer.Option("docling", help="variant: docling[-accurate|-fast|-rapidocr] | mineru[-vlm|-pipeline] | unstructured[-fast]"),
    mode: str = typer.Option("pdf", help="pdf (split source PDFs per page) | image (full-page OCR)"),
    shard: int = typer.Option(0),
    n_shards: int = typer.Option(1),
    page_num_base: int = typer.Option(1, help="0 if corpus page_num is 0-based, 1 if 1-based"),
):
    """Run a text-extraction arm over a prepared corpus (resumable, shardable across GPUs).

    The engine name is a tuned-config variant; each writes to data/ocr/<dataset>/<engine>/
    so configs are directly comparable as text-<engine> retrieval arms.
    """
    from bench.ocr import run_engine

    run_engine(engine, dataset, mode=mode, shard=shard, n_shards=n_shards, page_num_base=page_num_base)


@app.command("prepare-render")
def prepare_render_cmd(
    dataset: str = typer.Option(...),
    source: str = typer.Option("provided", help="provided | docling | mineru (which text to render)"),
):
    """Render corpus page texts to synthetic plain-layout images (render-<source> arm)."""
    from bench.render.text_to_image import prepare_render

    prepare_render(dataset, source)


@app.command()
def run(
    model: str = typer.Option(..., help="model config name, e.g. qwen3-vl-embedding-8b"),
    dataset: str = typer.Option(..., help="dataset name, e.g. vidore_v3"),
    arm: str = typer.Option(..., help=ARMS_HELP),
    languages: Optional[str] = typer.Option(None, help="comma-separated, default: all in dataset"),
    top_k: int = typer.Option(100),
    limit_queries: int = typer.Option(0, help="smoke test: keep only N query rows"),
    limit_docs: int = typer.Option(0, help="smoke test: gold pages of kept queries + distractors up to N"),
    tag: str = typer.Option("", help="optional suffix for the run directory name"),
    scope: str = typer.Option(
        "pooled", help="pooled = one merged corpus; subset = retrieve within each subset (official ViDoRe protocol)"
    ),
    query_instruction: Optional[str] = typer.Option(None, help="override the model config query instruction"),
    maxp: bool = typer.Option(
        False, help="chunk+MaxP ablation: split pages >~1k tokens into ~512-token chunks, page score = max over chunks"
    ),
    render_query: bool = typer.Option(
        False, help="render each query to a synthetic image and embed via the vision path (render-query ablation)"
    ),
):
    """Index the dataset with the model and evaluate retrieval for one arm."""
    import numpy as np

    from bench.adapters import build_adapter
    from bench.config import load_dataset_config, load_model_config
    from bench.eval.metrics import evaluate_all
    from bench.schema import load_corpus, load_ocr_texts, load_qrels, load_queries, qrels_to_ranx_dict

    if arm != "image" and not arm.startswith("text-") and not arm.startswith("render-"):
        raise typer.BadParameter(f"arm must be {ARMS_HELP}")
    if scope not in ("pooled", "subset"):
        raise typer.BadParameter("scope must be pooled or subset")
    model_cfg = load_model_config(model)
    if query_instruction:
        model_cfg.query_instruction = query_instruction
    ds_cfg = load_dataset_config(dataset)
    langs = [s.strip() for s in languages.split(",")] if languages else ds_cfg.languages

    corpus = load_corpus(dataset)
    queries = load_queries(dataset, langs)
    qrels_df = load_qrels(dataset)
    ds_dir = paths.dataset_dir(dataset)

    # optional subset restriction (BENCH_SUBSETS=finance_en) — used to compare a slow parser
    # (unstructured) on a table-heavy subset; restricts corpus + queries consistently
    import os as _os

    subset_filter = _os.environ.get("BENCH_SUBSETS")
    if subset_filter:
        keep_subsets = {s.strip() for s in subset_filter.split(",")}
        corpus = corpus[corpus["subset"].isin(keep_subsets)].reset_index(drop=True)
        queries = queries[queries["subset"].isin(keep_subsets)].reset_index(drop=True)

    # --- payloads for the chosen arm
    if arm == "image":
        kind, payloads = "image", [str(ds_dir / p) for p in corpus["image_path"]]
    elif arm.startswith("render-"):
        from bench.render.text_to_image import render_paths

        kind, payloads = "image", render_paths(dataset, arm.removeprefix("render-"), corpus["doc_id"].tolist())
    elif arm == "text-provided":
        kind, payloads = "text", corpus["text_provided"].fillna("").tolist()
    else:
        engine = arm.removeprefix("text-")
        ocr = load_ocr_texts(dataset, engine)
        coverage = sum(d in ocr for d in corpus["doc_id"]) / len(corpus)
        if coverage < 0.98:
            raise RuntimeError(
                f"{engine} coverage only {coverage:.1%} — run `bench prepare-ocr --engine {engine}` first"
            )
        kind, payloads = "text", [ocr.get(d, "") for d in corpus["doc_id"]]

    # --- smoke-test subsetting: sampled queries + their gold pages + random distractors
    smoke = bool(limit_queries or limit_docs)
    if limit_queries:
        queries = queries.head(limit_queries).reset_index(drop=True)
    if limit_docs:
        rng = np.random.default_rng(42)
        gold = set(qrels_df[qrels_df["query_uid"].isin(queries["query_uid"])]["doc_id"])
        gold_mask = corpus["doc_id"].isin(gold)
        n_extra = max(0, limit_docs - int(gold_mask.sum()))
        distractor_idx = rng.choice(corpus.index[~gold_mask], size=min(n_extra, int((~gold_mask).sum())), replace=False)
        keep = corpus.index[gold_mask].union(distractor_idx)
        corpus = corpus.loc[keep].reset_index(drop=True)
        payloads = [payloads[i] for i in keep]
    qrels_df = qrels_df[qrels_df["query_uid"].isin(set(queries["query_uid"]))]

    doc_ids = corpus["doc_id"].tolist()
    adapter = build_adapter(model_cfg)
    t0 = time.time()
    if render_query:
        from bench.render.text_to_image import RENDER_DIR, render_query_image

        qdir = RENDER_DIR / dataset / "_queries"
        qdir.mkdir(parents=True, exist_ok=True)
        qpaths = []
        for uid, qt in zip(queries["query_uid"], queries["text"]):
            fp = qdir / (uid.replace("/", "__") + ".png")
            if not fp.exists():
                render_query_image(qt, fp)
            qpaths.append(str(fp))
        q_emb = adapter.embed_images(qpaths)
    else:
        q_emb = adapter.embed_texts(queries["text"].tolist(), is_query=True)
    t_query = time.time() - t0

    run_dict: dict[str, dict[str, float]] = {}
    rows: list[tuple] = []

    def _accumulate(quids: list[str], scores, idx, id_list: list[str]) -> None:
        for qi, quid in enumerate(quids):
            for rank in range(idx.shape[1]):
                did = id_list[int(idx[qi, rank])]
                s = float(scores[qi, rank])
                run_dict.setdefault(quid, {})[did] = s
                rows.append((quid, did, rank + 1, s))

    def _select_embs(embs, indices):
        try:
            return embs[indices]  # np.ndarray / padded tensor fancy indexing
        except (TypeError, IndexError):
            return [embs[int(i)] for i in indices]

    all_uids = queries["query_uid"].tolist()
    # scope="subset" replicates the official ViDoRe protocol: each subset is its own corpus
    subset_groups = (
        [(s, np.where((queries["subset"] == s).to_numpy())[0]) for s in queries["subset"].unique()]
        if scope == "subset"
        else [(None, np.arange(len(queries)))]
    )
    doc_subsets = corpus["subset"].to_numpy()

    if maxp and (kind != "text" or adapter.scoring != "cosine"):
        raise typer.BadParameter("--maxp applies only to text arms with dense (cosine) models")

    t0 = time.time()
    if adapter.scoring == "cosine":
        from bench.retrieval import dense

        if maxp:
            from bench.retrieval import maxp as maxp_mod

            chunk_texts, chunk_page = maxp_mod.build_chunks(payloads)
            counts: dict[int, int] = {}
            chunk_ids = []
            for p in chunk_page:
                counts[p] = counts.get(p, 0) + 1
                chunk_ids.append(f"{doc_ids[p]}#c{counts[p]}")
            log.info("maxp: %d pages -> %d chunks (%d pages split)", len(payloads), len(chunk_texts),
                     sum(1 for v in counts.values() if v > 1))
            if smoke:
                matrix = np.asarray(adapter.embed_texts(chunk_texts))
            else:
                index_path = paths.INDEX_DIR / dataset / model_cfg.name / f"{arm}_maxp"
                _, matrix = dense.build_or_load_index(adapter, chunk_ids, chunk_texts, "text", index_path)
            chunk_page_arr = np.asarray(chunk_page)
            q_np = np.asarray(q_emb)
            for subset_name, q_idx in subset_groups:
                dmask = doc_subsets == subset_name if subset_name is not None else np.ones(len(doc_ids), dtype=bool)
                sub_ids = [i for i, m in zip(doc_ids, dmask) if m]
                global_to_local = np.full(len(doc_ids), -1, dtype=np.int64)
                global_to_local[np.where(dmask)[0]] = np.arange(len(sub_ids))
                cmask = dmask[chunk_page_arr]
                scores, idx = maxp_mod.maxp_search(
                    q_np[q_idx], matrix[cmask], global_to_local[chunk_page_arr[cmask]].tolist(),
                    n_pages=len(sub_ids), top_k=top_k,
                )
                _accumulate([all_uids[i] for i in q_idx], scores, idx, sub_ids)
        else:
            if smoke:
                emb = adapter.embed_images(payloads) if kind == "image" else adapter.embed_texts(payloads)
                ids, matrix = doc_ids, np.asarray(emb)
            else:
                index_path = paths.INDEX_DIR / dataset / model_cfg.name / f"{arm}"
                ids, matrix = dense.build_or_load_index(adapter, doc_ids, payloads, kind, index_path)
            q_np = np.asarray(q_emb)
            for subset_name, q_idx in subset_groups:
                dmask = doc_subsets == subset_name if subset_name is not None else np.ones(len(ids), dtype=bool)
                sub_ids = [i for i, m in zip(ids, dmask) if m]
                scores, idx = dense.search(q_np[q_idx], sub_ids, matrix[dmask], top_k=top_k)
                _accumulate([all_uids[i] for i in q_idx], scores, idx, sub_ids)
    else:
        from bench.retrieval import late_interaction

        # long text documents need smaller scoring chunks than images (MaxSim einsum
        # scales with the longest document in the chunk)
        chunk = model_cfg.extra.get(f"chunk_size_{kind}", model_cfg.extra.get("chunk_size", 128))
        cache_mv = model_cfg.extra.get("cache_multivector", True) and not smoke
        for subset_name, q_idx in subset_groups:
            dmask = doc_subsets == subset_name if subset_name is not None else np.ones(len(doc_ids), dtype=bool)
            sub_ids = [i for i, m in zip(doc_ids, dmask) if m]
            sub_payloads = [p for p, m in zip(payloads, dmask) if m]
            cache_dir = (
                paths.INDEX_DIR / dataset / model_cfg.name / arm / f"mv_{scope}_{subset_name or 'all'}"
                if cache_mv
                else None
            )
            scores, idx = late_interaction.stream_search(
                adapter,
                _select_embs(q_emb, q_idx),
                sub_payloads,
                kind,
                top_k=top_k,
                chunk_size=chunk,
                cache_dir=cache_dir,
            )
            _accumulate([all_uids[i] for i in q_idx], scores, idx, sub_ids)
    t_search = time.time() - t0

    qrels_dict = qrels_to_ranx_dict(qrels_df)
    metrics = evaluate_all(queries, qrels_dict, run_dict)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = (
        f"{ts}_{model_cfg.name}_{dataset}_{arm}"
        + ("_maxp" if maxp else "")
        + (f"_{scope}" if scope != "pooled" else "")
        + (f"_{tag}" if tag else "")
        + ("_smoke" if smoke else "")
    )
    out = paths.RUNS_DIR / run_name
    out.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    pd.DataFrame(rows, columns=["query_uid", "doc_id", "rank", "score"]).to_parquet(out / "run.parquet", index=False)
    (out / "qrels.json").write_text(json.dumps(qrels_dict))
    meta = {
        "model": model_cfg.name,
        "hf_id": model_cfg.hf_id,
        "scoring": adapter.scoring,
        "dataset": dataset,
        "arm": arm,
        "languages": langs,
        "top_k": top_k,
        "scope": scope,
        "maxp": maxp,
        "query_instruction": model_cfg.query_instruction,
        "n_docs": len(doc_ids),
        "n_query_rows": len(queries),
        "smoke": smoke,
        "duration_query_embed_s": round(t_query, 1),
        "duration_index_search_s": round(t_search, 1),
        "timestamp": ts,
    }
    (out / "results.json").write_text(json.dumps({"meta": meta, "metrics": metrics}, indent=2))

    table = Table(
        title=f"{run_name}  (nDCG@10 overall: {metrics['overall']['ndcg@10']}, "
        f"official macro: {metrics['official']['macro_ndcg@10']})"
    )
    table.add_column("slice")
    for m in ("ndcg@10", "recall@10", "mrr@10", "n_queries"):
        table.add_column(m, justify="right")
    for lang, vals in metrics["per_language"].items():
        if vals:
            table.add_row(f"lang:{lang}", *(str(vals[m]) for m in ("ndcg@10", "recall@10", "mrr@10", "n_queries")))
    console.print(table)
    console.print(f"[green]saved -> {out}[/green]")


@app.command()
def bm25(
    dataset: str = typer.Option(...),
    arm: str = typer.Option("text-provided"),
    scope: str = typer.Option("subset"),
    languages: Optional[str] = typer.Option(None),
):
    """BM25 sparse retrieval run over a text arm."""
    from bench.retrieval.bm25 import bm25_run

    langs = [s.strip() for s in languages.split(",")] if languages else None
    name, metrics = bm25_run(dataset, arm, scope=scope, languages=langs)
    console.print(f"[green]{name}[/green] overall ndcg@10: {metrics['overall']['ndcg@10']}, "
                  f"macro: {metrics['official']['macro_ndcg@10']}")


@app.command()
def fuse(run_a: str, run_b: str, weight_b: float = typer.Option(0.5, help="weight of run_b (run_a gets 1-w)")):
    """Reciprocal-rank fusion of two runs (hybrid retrieval)."""
    from bench.retrieval.bm25 import rrf_fuse

    name, metrics = rrf_fuse(run_a, run_b, weight_b=weight_b)
    console.print(f"[green]{name}[/green] overall ndcg@10: {metrics['overall']['ndcg@10']}, "
                  f"macro: {metrics['official']['macro_ndcg@10']}")


@app.command()
def rerank(
    base_run: str = typer.Option(...),
    arm: str = typer.Option("image", help="what the reranker sees: image | text-provided | text-<engine>"),
    depth: int = typer.Option(20),
    languages: Optional[str] = typer.Option("english"),
    batch_size: int = typer.Option(8),
    limit: int = typer.Option(0, help="smoke test: only first N queries"),
    gpu_util: float = typer.Option(0.85),
):
    """Rerank the top-N of a run with Qwen3-VL-Reranker-8B."""
    from bench.rerank import rerank_run

    langs = [s.strip() for s in languages.split(",")] if languages else None
    name, metrics = rerank_run(
        base_run, arm=arm, depth=depth, languages=langs, batch_size=batch_size, limit=limit, gpu_util=gpu_util
    )
    console.print(f"[green]{name}[/green] overall ndcg@10: {metrics['overall']['ndcg@10']}, "
                  f"macro: {metrics['official']['macro_ndcg@10']}")


@app.command("prepare-answers")
def prepare_answers_cmd(dataset: str = typer.Option(...)):
    """Fetch reference answers (ViDoRe v3 human-verified) for the generation eval."""
    from bench.genai.answers import prepare_answers

    prepare_answers(dataset)


@app.command()
def generate(
    dataset: str = typer.Option(...),
    run_name: str = typer.Option(..., help="retrieval run providing the fixed top-k context"),
    context: str = typer.Option(..., help="image | text-provided | text-<engine>"),
    top_k: int = typer.Option(5),
    limit: int = typer.Option(400, help="stratified sample size of queries"),
    languages: str = typer.Option("english"),
    endpoint: str = typer.Option("http://localhost:8011/v1"),
    model: str = typer.Option("qwen3.5"),
):
    """Generation eval phase 1: answer queries from a fixed retrieved context."""
    from bench.genai.generate import generate as gen

    out = gen(
        dataset, run_name, context, top_k=top_k, limit=limit,
        languages=[s.strip() for s in languages.split(",")], endpoint=endpoint, model=model,
    )
    console.print(f"[green]answers -> {out}[/green]")


@app.command()
def judge(
    gen_dirs: list[str] = typer.Argument(..., help="two or more gen_* run directory names"),
    dataset: str = typer.Option("vidore_v3"),
    endpoint: str = typer.Option("http://localhost:8011/v1"),
    model: str = typer.Option("qwen3.5"),
):
    """Generation eval phase 2: reference-anchored grading + paired permutation test."""
    from bench.genai.judge import judge_and_compare

    console.print(judge_and_compare(gen_dirs, dataset, endpoint, model))


@app.command()
def report(metric: str = typer.Option("ndcg@10")):
    """Cross-run comparison pivot (datasets x arms)."""
    from bench.report.render import collect_results, comparison_table

    df = collect_results()
    if df.empty:
        console.print("no runs found")
        raise typer.Exit(1)
    console.print(df.to_string(index=False))
    console.print("\n[bold]pivot:[/bold]")
    console.print(comparison_table(df, metric).round(4).to_string())


@app.command()
def compare(
    runs: list[str] = typer.Argument(..., help="two or more run directory names"),
    names: Optional[str] = typer.Option(None, help="comma-separated display names matching the runs"),
):
    """Paired significance test (Fisher randomization) across runs on the same query set."""
    from bench.report.render import significance

    display = [s.strip() for s in names.split(",")] if names else None
    console.print(significance(runs, display))


@app.command()
def inspect(dataset: str = typer.Option(...)):
    """Sanity stats for a prepared dataset."""
    from bench.schema import load_corpus, load_qrels, load_queries

    corpus, queries, qrels = load_corpus(dataset), load_queries(dataset), load_qrels(dataset)
    console.print(f"corpus: {len(corpus)} pages, {corpus['subset'].nunique()} subsets")
    console.print(corpus.groupby("subset").size().to_string())
    console.print(f"queries: {len(queries)} rows, languages: {sorted(queries['language'].unique())}")
    console.print(f"qrels: {len(qrels)} rows, {qrels['query_uid'].nunique()} judged queries")
    empty = (corpus["text_provided"].fillna("").str.strip() == "").sum()
    console.print(f"pages with empty text_provided: {empty} ({empty / len(corpus):.1%})")


if __name__ == "__main__":
    app()
