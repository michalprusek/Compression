"""Two-stage retrieval: rerank the top-N of an existing run with a multimodal
cross-encoder (Qwen3-VL-Reranker). The reranker scores (query, page) pairs where the
page is either its image or its parsed text; ranks below the rerank depth keep their
original order, scored below the reranked block.
"""

import json
import logging
import time

import pandas as pd

from bench import paths
from bench.schema import load_corpus, load_ocr_texts, load_qrels, load_queries

log = logging.getLogger(__name__)


def load_reranker(hf_id: str = "Qwen/Qwen3-VL-Reranker-8B", gpu_util: float = 0.85):
    """Load the Qwen3-VL cross-encoder reranker via vLLM (official model-card recipe:
    pooling runner + yes/no classifier head) and return (llm, chat_template). Factored
    out of ``rerank_run`` so other harnesses (e.g. scripts/r1_rerank_ladder.py) reuse the
    exact same vLLM configuration instead of re-deriving it."""
    from vllm import LLM

    log.info("loading reranker %s via vLLM", hf_id)
    template = (paths.REPO_ROOT / "scripts" / "qwen3_vl_reranker.jinja").read_text()
    llm = LLM(
        model=hf_id,
        runner="pooling",
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=gpu_util,
        max_model_len=8192,
        limit_mm_per_prompt={"image": 1},
        allowed_local_media_path=str(paths.DATA_ROOT),
        hf_overrides={
            "architectures": ["Qwen3VLForSequenceClassification"],
            "classifier_from_token": ["no", "yes"],
            "is_original_qwen3_reranker": True,
        },
    )
    return llm, template


def image_payload(path) -> dict:
    """vLLM ScoreMultiModalParam for a page IMAGE: {"content": [openai-style parts]}."""
    return {"content": [{"type": "image_url", "image_url": {"url": f"file://{path}"}}]}


def rerank_run(
    base_run: str,
    hf_id: str = "Qwen/Qwen3-VL-Reranker-8B",
    model_name: str = "qwen3-vl-reranker-8b",
    arm: str = "image",  # what the reranker SEES: image | text-provided | text-<engine>
    depth: int = 20,
    languages: list[str] | None = None,
    batch_size: int = 8,
    limit: int = 0,
    gpu_util: float = 0.85,
) -> tuple[str, dict]:
    from bench.runio import save_run

    base_dir = paths.RUNS_DIR / base_run
    base_meta = json.loads((base_dir / "results.json").read_text())["meta"]
    dataset = base_meta["dataset"]
    corpus = load_corpus(dataset).set_index("doc_id")
    queries = load_queries(dataset, languages or base_meta.get("languages"))
    qrels_df = load_qrels(dataset)
    ds_dir = paths.dataset_dir(dataset)

    df = pd.read_parquet(base_dir / "run.parquet")
    df = df[df["query_uid"].isin(set(queries["query_uid"]))]
    by_query = {q: g.sort_values("rank") for q, g in df.groupby("query_uid")}
    queries = queries[queries["query_uid"].isin(by_query)].reset_index(drop=True)
    if limit:
        queries = queries.head(limit).reset_index(drop=True)
    qtext = dict(zip(queries["query_uid"], queries["text"]))

    if arm.startswith("text-"):
        if arm == "text-provided":
            page_text = corpus["text_provided"].fillna("").to_dict()
        else:
            page_text = load_ocr_texts(dataset, arm.removeprefix("text-"))

    def doc_payload(doc_id: str) -> dict:
        if arm == "image":
            return image_payload((ds_dir / corpus.loc[doc_id, "image_path"]).resolve())
        text = (page_text.get(doc_id) or " ").strip() or " "
        return {"content": [{"type": "text", "text": text}]}

    # official vLLM recipe from the model card: pooling runner + yes/no classifier head
    _t_load0 = time.time()
    llm, template = load_reranker(hf_id, gpu_util)
    t_load = time.time() - _t_load0
    run_dict: dict[str, dict[str, float]] = {}
    todo = list(queries["query_uid"])
    _t_score0 = time.time()
    for qi, quid in enumerate(todo):
        g = by_query[quid]
        head = g.head(depth)
        outputs = llm.score(
            qtext[quid],
            [doc_payload(d) for d in head["doc_id"]],
            chat_template=template,
            use_tqdm=False,
        )
        new_scores = dict(zip(head["doc_id"], (float(o.outputs.score) for o in outputs)))
        floor = min(new_scores.values()) if new_scores else 0.0
        for j, (_, row) in enumerate(g.iloc[depth:].iterrows(), start=1):
            new_scores[row.doc_id] = floor - j * 1e-3
        run_dict[quid] = new_scores
        if (qi + 1) % 100 == 0:
            log.info("reranked %d/%d queries", qi + 1, len(todo))
    t_score = time.time() - _t_score0
    n = max(1, len(todo))
    log.info("rerank scoring: %.1fs, %.1f ms/query, %.2f ms/pair (depth %d, arm %s)",
             t_score, 1000 * t_score / n, 1000 * t_score / (n * depth), depth, arm)

    return save_run(
        ["rerank", model_name, dataset, f"see-{arm}", f"d{depth}"],
        queries,
        qrels_df,
        run_dict,
        {"model": f"{base_meta['model']}+{model_name}", "dataset": dataset,
         "arm": f"{base_meta['arm']}>rerank({arm})", "scope": base_meta.get("scope"),
         "languages": languages or base_meta.get("languages"), "top_k": base_meta.get("top_k"),
         "smoke": False, "scoring": "cross-encoder", "base_run": base_run, "rerank_depth": depth,
         "duration_load_s": round(t_load, 1), "duration_rerank_s": round(t_score, 2),
         "rerank_ms_per_query": round(1000 * t_score / n, 1),
         "rerank_ms_per_pair": round(1000 * t_score / (n * depth), 2)},
    )
