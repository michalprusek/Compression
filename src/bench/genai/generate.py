"""Generation eval, phase 1: answer queries from a FIXED retrieved context, with the
context represented either as page images or as page text.

The retrieved top-k comes from ONE retrieval run (run.parquet), so both representation
arms see exactly the same pages — isolating "how well does the agent read the context"
from retrieval quality. Answers go to runs/<gen_name>/answers.jsonl (resumable).
"""

import base64
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from bench import paths
from bench.schema import load_corpus, load_ocr_texts, load_queries

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a precise document question-answering assistant. Answer the user's question "
    "using ONLY the provided document pages. Output ONLY the final answer (one to three "
    "sentences), no reasoning steps, in the same language as the question. If the pages do "
    "not contain the answer, reply exactly: NOT FOUND."
)

MAX_IMAGE_PIXELS = 1_572_864  # 1.5 MP — recommended band for the agent; caps tokens/page


def _b64_image(path: Path) -> dict:
    import io

    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width * im.height > MAX_IMAGE_PIXELS:
            scale = (MAX_IMAGE_PIXELS / (im.width * im.height)) ** 0.5
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    data = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def _top_k(run_dir: Path, k: int) -> dict[str, list[str]]:
    df = pd.read_parquet(run_dir / "run.parquet")
    df = df[df["rank"] <= k].sort_values(["query_uid", "rank"])
    return df.groupby("query_uid")["doc_id"].apply(list).to_dict()


def generate(
    dataset: str,
    run_name: str,
    context: str,  # "image" | "text-provided" | "text-<engine>"
    top_k: int = 5,
    limit: int = 400,
    languages: list[str] | None = None,
    endpoint: str = "http://localhost:8011/v1",
    model: str = "qwen3.5",
    max_tokens: int = 256,
    workers: int = 8,
) -> Path:
    import requests

    corpus = load_corpus(dataset).set_index("doc_id")
    queries = load_queries(dataset, languages or ["english"])
    topk = _top_k(paths.RUNS_DIR / run_name, top_k)
    queries = queries[queries["query_uid"].isin(topk)].reset_index(drop=True)
    # deterministic stratified sample over subsets
    if limit and len(queries) > limit:
        queries = (
            queries.groupby("subset", group_keys=False)
            .apply(lambda g: g.sample(max(1, round(limit * len(g) / len(queries))), random_state=42))
            .reset_index(drop=True)
        )

    needs_text = context.startswith("text-") or context.startswith("hybrid")
    if needs_text:
        if context in ("text-provided", "hybrid", "hybrid-provided"):
            page_text = corpus["text_provided"].fillna("").to_dict()
        else:
            page_text = load_ocr_texts(dataset, context.split("-", 1)[1])
    ds_dir = paths.dataset_dir(dataset)

    out_dir = paths.RUNS_DIR / f"gen_{run_name}_{context}_k{top_k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "answers.jsonl"
    done = set()
    if out_file.exists():
        with open(out_file) as f:
            done = {json.loads(line)["query_uid"] for line in f}
    todo = queries[~queries["query_uid"].isin(done)]
    log.info("generation %s: %d queries to do (%d done)", out_dir.name, len(todo), len(done))

    want_image = context == "image" or context.startswith("hybrid")
    want_text = context.startswith("text-") or context.startswith("hybrid")

    def ask(row) -> dict:
        docs = topk[row.query_uid]
        content: list[dict] = []
        if want_image:
            content += [_b64_image(ds_dir / corpus.loc[d, "image_path"]) for d in docs]
        if want_text:
            joined = "\n\n".join(
                f"=== Page {i + 1} ===\n{(page_text.get(d) or '').strip() or '(empty page)'}"
                for i, d in enumerate(docs)
            )
            content.append({"type": "text", "text": f"Document pages:\n\n{joined}"})
        content.append({"type": "text", "text": f"Question: {row.text}"})
        resp = requests.post(
            f"{endpoint}/chat/completions",
            json={
                "model": model,
                "temperature": 0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content},
                ],
            },
            timeout=600,
        )
        resp.raise_for_status()
        body = resp.json()
        return {
            "query_uid": row.query_uid,
            "question": row.text,
            "context_doc_ids": docs,
            "answer": body["choices"][0]["message"]["content"],
            "prompt_tokens": body.get("usage", {}).get("prompt_tokens"),
            "completion_tokens": body.get("usage", {}).get("completion_tokens"),
        }

    def safe_ask(row) -> dict | None:
        try:
            return ask(row)
        except Exception as e:  # noqa: BLE001 - one failed request must not kill the run
            log.error("generation failed for %s: %s", row.query_uid, e)
            return None

    n_err = 0
    with open(out_file, "a") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        for i, rec in enumerate(pool.map(safe_ask, todo.itertuples(index=False))):
            if rec is None:
                n_err += 1
            else:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
            if (i + 1) % 25 == 0:
                log.info("generated %d/%d (errors: %d)", i + 1, len(todo), n_err)
    log.info("generation done -> %s (%d errors)", out_file, n_err)
    meta = {"dataset": dataset, "run_name": run_name, "context": context, "top_k": top_k, "model": model}
    (out_dir / "gen_meta.json").write_text(json.dumps(meta))
    return out_dir
