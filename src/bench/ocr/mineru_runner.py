"""MinerU text arm (hybrid-engine, MinerU2.5-Pro VLM).

Unlike the docling runner (page-by-page), MinerU parses whole PDFs efficiently with an
in-process vLLM engine and emits per-page blocks in *_content_list.json (page_idx, 0-based).

Two phases, both resumable:
  1. parse: one `mineru -p <dir>` batch call over a symlink dir of not-yet-parsed shard PDFs
  2. collect: content_list.json -> per-page markdown -> data/ocr/<dataset>/mineru/<shard>.jsonl

The mineru CLI lives in its own venv (MINERU_BIN env var) so the bench venv stays clean.
"""

import json
import logging
import os
import subprocess
import zlib
from collections import defaultdict
from pathlib import Path

import pandas as pd

from bench.paths import dataset_dir, ocr_dir
from bench.schema import load_corpus

log = logging.getLogger(__name__)

MINERU_BIN = os.environ.get("MINERU_BIN", "/data/prusek/venvs/mineru/bin/mineru")


def _per_page_markdown(doc_out_dir: Path) -> dict[int, str]:
    """Rebuild per-page markdown from MinerU's content_list blocks (every block has page_idx)."""
    files = sorted(doc_out_dir.rglob("*_content_list.json"))
    if not files:
        raise FileNotFoundError(f"no content_list.json under {doc_out_dir}")
    pages: dict[int, list[str]] = defaultdict(list)
    for block in json.loads(files[0].read_text(encoding="utf-8")):
        idx, btype = block["page_idx"], block.get("type")
        if btype in ("text", "equation"):
            level = block.get("text_level")
            text = block.get("text", "")
            pages[idx].append(f"{'#' * level} {text}" if level else text)
        elif btype == "table":
            pages[idx].append(block.get("table_body", ""))
            pages[idx].extend(block.get("table_caption", []) + block.get("table_footnote", []))
        elif btype in ("image", "chart"):
            pages[idx].extend(block.get("image_caption", block.get("img_caption", [])) or [])
        elif btype == "code":
            pages[idx].append(block.get("code_body", block.get("text", "")))
    return {i: "\n\n".join(s for s in segs if s and s.strip()) for i, segs in pages.items()}


def run_ocr(
    dataset: str,
    mode: str = "pdf",
    shard: int = 0,
    n_shards: int = 1,
    page_num_base: int = 0,
    engine_label: str = "mineru",
    backend: str = "hybrid-engine",
    effort: str = "high",
) -> None:
    if mode != "pdf":
        raise ValueError("mineru engine only supports mode=pdf (it parses source PDFs)")
    corpus = load_corpus(dataset)
    ds_dir = dataset_dir(dataset)
    out_dir = ocr_dir(dataset, engine_label)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"shard_{shard:02d}_of_{n_shards:02d}.jsonl"

    done: set[str] = set()
    for f in out_dir.glob("*.jsonl"):
        with open(f) as fh:
            done.update(json.loads(line)["doc_id"] for line in fh)

    # optional subset restriction (BENCH_SUBSETS=finance_en) for the parser comparison
    subset_filter = os.environ.get("BENCH_SUBSETS")
    if subset_filter:
        keep = {s.strip() for s in subset_filter.split(",")}
        corpus = corpus[corpus["subset"].isin(keep)].reset_index(drop=True)

    docs = pd.read_parquet(ds_dir / "docs.parquet")
    if subset_filter:
        docs = docs[docs["doc_id"].isin(set(corpus["source_doc"]))]
    docs = docs[[zlib.crc32(str(d).encode()) % n_shards == shard for d in docs["doc_id"]]]
    corpus_by_doc = dict(tuple(corpus.groupby("source_doc")))

    raw_dir = out_dir / f"raw_shard{shard:02d}"
    input_dir = raw_dir / "input"
    parsed_dir = raw_dir / "parsed"
    input_dir.mkdir(parents=True, exist_ok=True)
    parsed_dir.mkdir(parents=True, exist_ok=True)

    # phase 1: symlink every shard PDF whose parse output doesn't exist yet, one batch call
    todo_links = []
    safe_names: dict[str, str] = {}  # doc_id -> symlink stem
    for row in docs.itertuples(index=False):
        stem = f"{row.subset}__{Path(row.file_name).stem}"
        safe_names[str(row.doc_id)] = stem
        if list(parsed_dir.rglob(f"{stem}*_content_list.json")):
            continue
        src = ds_dir / "pdfs" / row.subset / row.file_name
        if not src.exists():
            log.warning("missing PDF for %s: %s", row.doc_id, src)
            continue
        link = input_dir / f"{stem}.pdf"
        if not link.exists():
            link.symlink_to(src.resolve())
        todo_links.append(link)

    if todo_links:
        log.info("mineru shard %d/%d: parsing %d PDFs (batch)", shard, n_shards, len(todo_links))
        env = os.environ | {"MINERU_MODEL_SOURCE": "huggingface"}
        subprocess.run(
            [MINERU_BIN, "-p", str(input_dir), "-o", str(parsed_dir), "-b", backend, "--effort", effort],
            check=True,
            env=env,
        )
    else:
        log.info("mineru shard %d/%d: all PDFs already parsed", shard, n_shards)

    # phase 2: content_list.json -> per-page jsonl in unified doc_id space
    n_written = n_missing_pages = 0
    with open(out_file, "a") as out:
        for row in docs.itertuples(index=False):
            doc_id = str(row.doc_id)
            pages_corpus = corpus_by_doc.get(doc_id)
            if pages_corpus is None or all(d in done for d in pages_corpus["doc_id"]):
                continue
            stem = safe_names[doc_id]
            candidates = [d for d in parsed_dir.iterdir() if d.is_dir() and d.name.startswith(stem)]
            try:
                page_md = _per_page_markdown(candidates[0] if candidates else parsed_dir / stem)
            except FileNotFoundError as e:
                log.error("no MinerU output for %s: %s", doc_id, e)
                continue
            for prow in pages_corpus.itertuples(index=False):
                if prow.doc_id in done:
                    continue
                page_idx = int(prow.page_num) - page_num_base
                text = page_md.get(page_idx, "")
                if not text:
                    n_missing_pages += 1
                out.write(json.dumps({"doc_id": prow.doc_id, "text": text}) + "\n")
                n_written += 1
            out.flush()
    log.info("mineru shard done: %d pages written, %d empty/missing", n_written, n_missing_pages)
