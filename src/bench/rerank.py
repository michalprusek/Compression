"""Two-stage retrieval: rerank the top-N of an existing run with a multimodal
cross-encoder (Qwen3-VL-Reranker). The reranker scores (query, page) pairs where the
page is either its image or its parsed text; ranks below the rerank depth keep their
original order, scored below the reranked block.
"""

import json
import logging

import pandas as pd

from bench import paths
from bench.schema import load_corpus, load_ocr_texts, load_qrels, load_queries

log = logging.getLogger(__name__)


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
        # vLLM ScoreMultiModalParam: {"content": [openai-style content parts]}
        if arm == "image":
            path = (ds_dir / corpus.loc[doc_id, "image_path"]).resolve()
            return {"content": [{"type": "image_url", "image_url": {"url": f"file://{path}"}}]}
        text = (page_text.get(doc_id) or " ").strip() or " "
        return {"content": [{"type": "text", "text": text}]}

    # official vLLM recipe from the model card: pooling runner + yes/no classifier head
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

    run_dict: dict[str, dict[str, float]] = {}
    todo = list(queries["query_uid"])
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

    return save_run(
        ["rerank", model_name, dataset, f"see-{arm}", f"d{depth}"],
        queries,
        qrels_df,
        run_dict,
        {"model": f"{base_meta['model']}+{model_name}", "dataset": dataset,
         "arm": f"{base_meta['arm']}>rerank({arm})", "scope": base_meta.get("scope"),
         "languages": languages or base_meta.get("languages"), "top_k": base_meta.get("top_k"),
         "smoke": False, "scoring": "cross-encoder", "base_run": base_run, "rerank_depth": depth},
    )
