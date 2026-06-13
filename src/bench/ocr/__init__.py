"""OCR/parser engine registry. Each engine converts corpus pages to per-page markdown
stored under data/ocr/<dataset>/<engine-variant>/ and becomes a "text-<engine-variant>" arm.

The optional `variant` selects a tuned config (e.g. docling-accurate, mineru-vlm,
unstructured-hires); each writes to its own dir so configs can be compared head-to-head.
"""

# variant -> (engine module, kwargs). engine_label is the on-disk dir name = variant.
VARIANTS: dict[str, tuple[str, dict]] = {
    # docling
    "docling": ("docling", {}),
    "docling-accurate": ("docling", {"table_mode": "accurate", "cell_matching": True}),
    "docling-fast": ("docling", {"table_mode": "fast"}),
    "docling-rapidocr": ("docling", {"ocr_engine": "rapidocr"}),
    # mineru
    "mineru": ("mineru", {}),  # hybrid-engine + effort high (default)
    "mineru-vlm": ("mineru", {"backend": "vlm-engine"}),
    "mineru-pipeline": ("mineru", {"backend": "pipeline"}),
    # unstructured
    "unstructured": ("unstructured", {"strategy": "hi_res", "infer_table_structure": True}),
    "unstructured-fast": ("unstructured", {"strategy": "fast", "infer_table_structure": False}),
}


def run_engine(variant: str, dataset: str, **call_kwargs) -> None:
    if variant not in VARIANTS:
        raise KeyError(f"unknown variant '{variant}'. Available: {sorted(VARIANTS)}")
    engine, cfg = VARIANTS[variant]
    kwargs = {**cfg, **call_kwargs, "engine_label": variant}
    if engine == "docling":
        from bench.ocr.docling_runner import run_ocr
    elif engine == "mineru":
        from bench.ocr.mineru_runner import run_ocr
    elif engine == "unstructured":
        from bench.ocr.unstructured_runner import run_ocr
    else:
        raise KeyError(f"unknown engine '{engine}'")
    run_ocr(dataset, **kwargs)
