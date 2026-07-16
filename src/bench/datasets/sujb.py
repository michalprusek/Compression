"""SÚJB Czech nuclear-safety legal benchmark -> unified schema.

Reconstructed from the TSD-2026 reproducibility release (``data_release_sujb``):
``queries.json`` + ``relevance_matrix.npz`` + ``similarity_matrix_{vision,text}.npz``,
plus the five source PDFs. The public release strips page images, so we render each
page_id ``<doc>_pNNN`` from page N (1-indexed) of ``_source_pdfs/<doc>.pdf`` with
poppler ``pdftoppm``. The ordered list of the 517 pages is taken from the
``page_ids`` array stored inside ``relevance_matrix.npz`` (its column space).

Raw inputs are staged under the dataset dir (kajman-local; ``data/`` is excluded
from the code sync):

    data/datasets/sujb/_release/{queries.json, relevance_matrix.npz,
                                 similarity_matrix_vision.npz, similarity_matrix_text.npz}
    data/datasets/sujb/_source_pdfs/<doc>.pdf

The 500 adversarial queries (``is_answerable == false``, no relevant page) are
dropped — they are the paper's adversarial-detection set, not retrieval targets.
Query language encodes the type so ``metrics["per_language"]`` splits them:
``czech`` (standard) vs ``czech_paraphrase`` (paraphrase / cross-lingual variants).
"""

import json
import logging
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from bench.paths import dataset_dir

log = logging.getLogger(__name__)

DATASET_NAME = "sujb"
SUBSET = "sujb"
RENDER_DPI = 150

_PAGE_RE = re.compile(r"^(?P<doc>.+)_p(?P<num>\d+)$")


def parse_page_id(page_id: str) -> tuple[str, int]:
    """``"Sb_2016_151_Castka_OZ_p045"`` -> ``("Sb_2016_151_Castka_OZ", 45)`` (1-indexed page)."""
    m = _PAGE_RE.match(page_id)
    if not m:
        raise ValueError(f"page_id {page_id!r} does not match '<doc>_pNNN'")
    return m.group("doc"), int(m.group("num"))


def language_for(query: dict) -> str:
    """Encode the query type into the language axis for the per-language metric split."""
    lang = query.get("language") or query.get("variant_language")
    if lang:
        return str(lang).lower()
    return "czech" if query.get("query_type") == "standard" else "czech_paraphrase"


def build_query_qrel_rows(
    queries: list[dict], page_ids: set[str]
) -> tuple[list[dict], list[dict]]:
    """Pure: answerable queries -> (query_rows, qrel_rows). Validates relevant pages exist."""
    query_rows, qrel_rows = [], []
    for q in queries:
        if not q.get("is_answerable"):
            continue
        qid = q["query_id"]
        lang = language_for(q)
        quid = f"{SUBSET}/{qid}/{lang}"
        query_rows.append(
            {
                "query_uid": quid,
                "query_id": f"{SUBSET}/{qid}",
                "subset": SUBSET,
                "language": lang,
                "text": q["query_text"],
            }
        )
        rel = q.get("relevant_page_ids") or []
        if not rel:
            raise ValueError(f"answerable query {qid} has no relevant_page_ids")
        for pid in rel:
            if pid not in page_ids:
                raise ValueError(f"query {qid}: relevant page {pid!r} not in corpus page_ids")
            qrel_rows.append({"query_uid": quid, "doc_id": f"{SUBSET}/{pid}", "relevance": 1})
    return query_rows, qrel_rows


def _load_page_ids(npz_path: Path) -> list[str]:
    """Read the ordered page-id list (the matrix column space) from an NPZ.

    The NPZ holds a 2-D score matrix plus 1-D ``query_ids`` (rows) and ``page_ids``
    (columns). Prefer the ``page_ids`` key; fall back to the 1-D string array whose
    length matches the matrix column count (never ``query_ids``).
    """
    z = np.load(npz_path, allow_pickle=True)
    if "page_ids" in z.files:
        return [str(x) for x in z["page_ids"].tolist()]
    matrix = next((z[k] for k in z.files if z[k].ndim == 2), None)
    n_cols = matrix.shape[1] if matrix is not None else None
    for key in z.files:
        arr = z[key]
        if arr.ndim == 1 and arr.dtype.kind in ("U", "S", "O") and (n_cols is None or len(arr) == n_cols):
            return [str(x) for x in arr.tolist()]
    raise RuntimeError(f"no page_ids array in {npz_path} (keys: {z.files})")


def _render_page(pdf: Path, page_num: int, out_no_ext: Path, dpi: int) -> Path:
    """Render one 1-indexed PDF page to ``<out_no_ext>.jpg`` via pdftoppm; return the jpg path."""
    out_jpg = out_no_ext.with_suffix(".jpg")
    if out_jpg.exists():
        return out_jpg
    subprocess.run(
        ["pdftoppm", "-jpeg", "-r", str(dpi), "-f", str(page_num), "-l", str(page_num),
         "-singlefile", str(pdf), str(out_no_ext)],
        check=True, capture_output=True,
    )
    if not out_jpg.exists():
        raise RuntimeError(f"pdftoppm produced no output for {pdf} page {page_num}")
    return out_jpg


def prepare() -> None:
    out = dataset_dir(DATASET_NAME)
    release = out / "_release"
    pdf_dir = out / "_source_pdfs"
    if not (release / "queries.json").exists():
        raise FileNotFoundError(f"stage raw inputs first: {release}/queries.json missing")

    page_ids = _load_page_ids(release / "relevance_matrix.npz")
    log.info("sujb: %d pages in corpus column space", len(page_ids))

    img_dir = out / "images" / SUBSET
    img_dir.mkdir(parents=True, exist_ok=True)
    corpus_rows = []
    for pid in page_ids:
        doc, page_num = parse_page_id(pid)
        pdf = pdf_dir / f"{doc}.pdf"
        if not pdf.exists():
            raise FileNotFoundError(f"source PDF missing for page {pid}: {pdf}")
        jpg = _render_page(pdf, page_num, img_dir / pid, RENDER_DPI)
        corpus_rows.append(
            {
                "doc_id": f"{SUBSET}/{pid}",
                "subset": SUBSET,
                "image_path": str(jpg.relative_to(out)),
                "text_provided": "",
                "source_doc": doc,
                "page_num": page_num,
            }
        )

    queries = json.load(open(release / "queries.json"))["queries"]
    query_rows, qrel_rows = build_query_qrel_rows(queries, set(page_ids))

    from bench.schema import save_unified

    save_unified(
        DATASET_NAME,
        pd.DataFrame(corpus_rows),
        pd.DataFrame(query_rows),
        pd.DataFrame(qrel_rows),
    )
    log.info(
        "sujb ready: %d pages, %d answerable query rows, %d qrels",
        len(corpus_rows), len(query_rows), len(qrel_rows),
    )
