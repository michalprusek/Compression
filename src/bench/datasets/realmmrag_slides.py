"""REAL-MM-RAG slide decks (FinSlides + TechSlides, CDLA-Permissive-2.0) -> unified schema.

The paper's third corpus, and the first with a layout the other two do not share: slides,
not report pages. Two subsets from ibm-research/REAL-MM-RAG_{FinSlides,TechSlides}, test
split only. Each HF row is one QUERY carrying the page image it was generated from; rows with
an empty ``query`` are corpus-only pages. So the corpus is the set of unique
``image_filename`` values over all rows, and the qrels are one gold page per query.

Facts a reader of the paper needs, all measured from the parquets rather than the card:
    FinSlides   65 decks, 2,280 pages, 1,052 queries
    TechSlides  61 decks, 1,963 pages, 1,354 queries
    combined   126 decks, 4,243 pages, 2,406 queries

Caveats stated once, here, and again in the paper: the queries are VLM-generated and
LLM-filtered, not human-annotated; relevance is binary and single-gold (the page the query
came from), so a near-identical sibling slide in another quarter's deck that also answers the
query is an unlabeled false negative. Both cancel in a paired within-query certificate to
first order, and neither cancels exactly.

The ``train`` split exists on the hub and is deliberately never downloaded: nothing in this
study is trained, and a held-out split that is never touched is the cheapest defence against
the accusation that a corpus was chosen after seeing results on it.

Rephrase levels 1--3 and the answer are kept in ``queries_aux.parquet`` for a later robustness
axis; nothing in the pipeline reads them.
"""

import logging
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from bench.paths import dataset_dir

log = logging.getLogger(__name__)

DATASET_NAME = "realmmrag_slides"
SUBSETS = {
    "finslides": "ibm-research/REAL-MM-RAG_FinSlides",
    "techslides": "ibm-research/REAL-MM-RAG_TechSlides",
}
_PAGE_RE = re.compile(r"^(?P<deck>.+)_page_(?P<page>\d+)\.(?P<ext>png|jpg|jpeg)$", re.IGNORECASE)


def _split_filename(name: str) -> tuple[str, int, str]:
    """'ibm-1q17-earnings-charts_page_15.png' -> ('ibm-1q17-earnings-charts', 15, 'png')."""
    m = _PAGE_RE.match(name)
    if not m:
        raise ValueError(f"image_filename does not follow <deck>_page_<n>.<ext>: {name!r}")
    return m["deck"], int(m["page"]), m["ext"].lower()


def _safe(s: str) -> str:
    """Deck names carry spaces and punctuation; keep doc_ids and on-disk names identical and
    shell-safe so a glob in a campaign script can never split one page into two."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def prepare() -> None:
    out = dataset_dir(DATASET_NAME)
    corpus_rows, query_rows, qrel_rows, aux_rows = [], [], [], []

    for subset, hf_id in SUBSETS.items():
        img_dir = out / "images" / subset
        img_dir.mkdir(parents=True, exist_ok=True)
        # test split only -- see the module docstring for why train is never fetched
        repo = Path(snapshot_download(hf_id, repo_type="dataset",
                                      allow_patterns=["data/test-*.parquet"]))
        files = sorted(repo.glob("data/test-*.parquet"))
        if not files:
            raise FileNotFoundError(f"{hf_id}: no data/test-*.parquet after snapshot_download")

        seen: dict[str, str] = {}  # image_filename -> doc_id
        ids_seen: set[int] = set()
        for f in files:
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=64):  # image bytes are large; stream
                for rec in batch.to_pylist():
                    fname = rec["image_filename"]
                    deck, page, ext = _split_filename(fname)
                    doc_id = f"{subset}/{_safe(deck)}/p{page}"
                    if fname not in seen:
                        img_path = img_dir / f"{_safe(deck)}__p{page}.{ext}"
                        if not img_path.exists():
                            img = rec["image"]
                            data = img["bytes"] if isinstance(img, dict) else img
                            img_path.write_bytes(data)
                        seen[fname] = doc_id
                        corpus_rows.append({
                            "doc_id": doc_id,
                            "subset": subset,
                            "image_path": str(img_path.relative_to(out)),
                            "text_provided": "",  # the dataset ships no OCR; image arm only
                            "source_doc": f"{subset}/{_safe(deck)}",
                            "page_num": page,
                        })
                    q = rec.get("query")
                    if q is None or not str(q).strip():
                        continue  # corpus-only page
                    rid = int(rec["id"])
                    if rid in ids_seen:
                        raise ValueError(f"{subset}: duplicate row id {rid}; query_uid would collide")
                    ids_seen.add(rid)
                    query_uid = f"{subset}/q{rid}/english"
                    query_rows.append({
                        "query_uid": query_uid,
                        "query_id": f"{subset}/q{rid}",
                        "subset": subset,
                        "language": "english",
                        "text": str(q).strip(),
                    })
                    qrel_rows.append({"query_uid": query_uid, "doc_id": doc_id, "relevance": 1})
                    aux_rows.append({
                        "query_uid": query_uid,
                        "rephrase_level_1": rec.get("rephrase_level_1"),
                        "rephrase_level_2": rec.get("rephrase_level_2"),
                        "rephrase_level_3": rec.get("rephrase_level_3"),
                        "answer": rec.get("answer"),
                    })
        log.info("%s: %d pages, %d queries", subset, len(seen),
                 sum(1 for r in query_rows if r["subset"] == subset))

    from bench.schema import save_unified

    corpus = pd.DataFrame(corpus_rows)
    queries = pd.DataFrame(query_rows)
    qrels = pd.DataFrame(qrel_rows)
    # Loud, not a warning: a query whose gold page is not in the corpus would score 0 forever
    # and read as a hard query rather than as a broken loader.
    missing = set(qrels["doc_id"]) - set(corpus["doc_id"])
    if missing:
        raise RuntimeError(f"{len(missing)} qrel doc_ids missing from corpus, e.g. {sorted(missing)[:5]}")
    if corpus["doc_id"].duplicated().any():
        raise RuntimeError("duplicate doc_ids in corpus")
    save_unified(DATASET_NAME, corpus, queries, qrels)
    pd.DataFrame(aux_rows).to_parquet(out / "queries_aux.parquet", index=False)
    log.info("%s ready: %d pages (%d decks), %d queries, %d qrels", DATASET_NAME, len(corpus),
             corpus["source_doc"].nunique(), len(queries), len(qrels))
