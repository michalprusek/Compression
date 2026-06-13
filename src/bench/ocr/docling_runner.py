"""Docling OCR arm: convert corpus pages to markdown, one page at a time, resumable.

Two input modes per corpus row:
    PDF mode   - the source PDF is split per page (pypdf) and each single-page PDF is
                 converted by docling (uses the text layer when present + OCR for bitmaps,
                 i.e. the realistic production pipeline).
    image mode - the page image itself goes through docling with full-page OCR.

Output: data/ocr/<dataset>/docling/<shard>.jsonl with {"doc_id", "text"} per line.
Already-processed doc_ids are skipped, so the job can be killed and resumed freely.
"""

import io
import json
import logging
from pathlib import Path

import pandas as pd

from bench.paths import dataset_dir, ocr_dir
from bench.schema import load_corpus

log = logging.getLogger(__name__)


def _build_converter(
    force_full_page_ocr: bool,
    table_mode: str = "accurate",
    cell_matching: bool | None = None,
    ocr_engine: str = "easyocr",
):
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CUDA)
    opts.table_structure_options.mode = (
        TableFormerMode.ACCURATE if table_mode == "accurate" else TableFormerMode.FAST
    )
    if cell_matching is not None:
        opts.table_structure_options.do_cell_matching = cell_matching
    if ocr_engine == "rapidocr":
        from docling.datamodel.pipeline_options import RapidOcrOptions

        opts.ocr_options = RapidOcrOptions(force_full_page_ocr=force_full_page_ocr)
    elif ocr_engine == "tesseract":
        from docling.datamodel.pipeline_options import TesseractCliOcrOptions

        opts.ocr_options = TesseractCliOcrOptions(force_full_page_ocr=force_full_page_ocr)
    elif force_full_page_ocr:
        opts.ocr_options.force_full_page_ocr = True
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts),
        }
    )


def _page_pdf_bytes(pdf_path: Path, page_num: int) -> bytes:
    """Extract one page as a standalone PDF (page_num is 1-based)."""
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(str(pdf_path))
    writer = PdfWriter()
    writer.add_page(reader.pages[page_num - 1])
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _convert_bytes(converter, payload: bytes, name: str):
    from docling.datamodel.base_models import DocumentStream

    result = converter.convert(DocumentStream(name=name, stream=io.BytesIO(payload)), raises_on_error=True)
    return result.document.export_to_markdown()


def run_ocr(
    dataset: str,
    mode: str = "pdf",
    shard: int = 0,
    n_shards: int = 1,
    page_num_base: int = 1,
    engine_label: str = "docling",
    table_mode: str = "accurate",
    cell_matching: bool | None = None,
    ocr_engine: str = "easyocr",
) -> None:
    """mode: "pdf" (needs docs.parquet file_name mapping + pdfs/ dir) or "image"."""
    corpus = load_corpus(dataset)
    ds_dir = dataset_dir(dataset)
    out_dir = ocr_dir(dataset, engine_label)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"shard_{shard:02d}_of_{n_shards:02d}.jsonl"

    done: set[str] = set()
    for f in out_dir.glob("*.jsonl"):
        with open(f) as fh:
            for line in fh:
                done.add(json.loads(line)["doc_id"])

    pdf_map: dict[str, Path] = {}
    if mode == "pdf":
        docs = pd.read_parquet(ds_dir / "docs.parquet")
        for row in docs.itertuples(index=False):
            pdf_path = ds_dir / "pdfs" / row.subset / row.file_name
            if pdf_path.exists():
                pdf_map[str(row.doc_id)] = pdf_path
        log.info("resolved %d/%d source PDFs", len(pdf_map), len(docs))

    todo = [
        row
        for i, row in enumerate(corpus.itertuples(index=False))
        if i % n_shards == shard and row.doc_id not in done
    ]
    log.info("%s shard %d/%d: %d pages to OCR (%d already done)", dataset, shard, n_shards, len(todo), len(done))

    converter = _build_converter(
        force_full_page_ocr=(mode == "image"),
        table_mode=table_mode,
        cell_matching=cell_matching,
        ocr_engine=ocr_engine,
    )
    n_err = 0
    with open(out_file, "a") as out:
        for j, row in enumerate(todo):
            try:
                if mode == "pdf":
                    pdf_path = pdf_map.get(row.source_doc)
                    if pdf_path is None:
                        raise FileNotFoundError(f"no PDF for source_doc={row.source_doc}")
                    one_based = int(row.page_num) + (1 - page_num_base)
                    payload = _page_pdf_bytes(pdf_path, one_based)
                    text = _convert_bytes(converter, payload, f"{row.doc_id}.pdf")
                else:
                    text = _convert_bytes(converter, (ds_dir / row.image_path).read_bytes(), Path(row.image_path).name)
            except Exception as e:  # noqa: BLE001 - one bad page must not kill an overnight run
                n_err += 1
                log.error("OCR failed for %s: %s", row.doc_id, e)
                text = ""
            out.write(json.dumps({"doc_id": row.doc_id, "text": text}) + "\n")
            out.flush()
            if (j + 1) % 50 == 0:
                log.info("progress: %d/%d (errors: %d)", j + 1, len(todo), n_err)
    log.info("shard done: %d pages, %d errors", len(todo), n_err)
    if n_err:
        log.warning("%d pages failed OCR and were stored with empty text — they stay in the corpus", n_err)
