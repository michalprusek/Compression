"""OCR/parser engine registry. Each engine converts corpus pages to per-page markdown
stored under data/ocr/<dataset>/<engine>/ and becomes a "text-<engine>" arm at run time."""


def run_engine(engine: str, dataset: str, **kwargs) -> None:
    if engine == "docling":
        from bench.ocr.docling_runner import run_ocr

        run_ocr(dataset, **kwargs)
    elif engine == "mineru":
        from bench.ocr.mineru_runner import run_ocr

        run_ocr(dataset, **kwargs)
    else:
        raise KeyError(f"unknown OCR engine '{engine}' (available: docling, mineru)")
