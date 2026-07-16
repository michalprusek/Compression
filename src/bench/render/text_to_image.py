"""Render page text to synthetic plain-layout images ("render-<source>" arms).

Purpose: isolate the question "does the vision encoder add value even when the ONLY
information is the text itself?" — the rendered image carries the same characters as the
text arm, but no original layout/design signal (uniform mono font, white background).

Design choices (documented for the report):
- canvas 1240x1486 px (~1.84 MP, just under the embedder's max_pixels) so the embedder
  never downscales the render into illegibility
- adaptive font size 18 -> 14 -> 11 px; if content still overflows at 11 px it is
  truncated and counted (the text arm sees up to 4096 tokens, so overflow = small bias
  against the render arm on very long pages; we report the truncation rate)
"""

import json
import logging
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from bench.paths import DATA_ROOT
from bench.schema import load_corpus, load_ocr_texts

log = logging.getLogger(__name__)

RENDER_DIR = DATA_ROOT / "render"
W, H, MARGIN = 1240, 1486, 40
FONT_CANDIDATES = [
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/Library/Fonts/Menlo.ttc",
]


def _font(size: int):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def render_text(text: str, path: Path) -> bool:
    """Render text to a fixed-size page image. Returns True if content was truncated."""
    text = text if (text and text.strip()) else " "
    lines: list[str] = []
    truncated = False
    font = _font(18)
    line_h = 24
    for font_size in (18, 14, 11):
        font = _font(font_size)
        bbox = font.getbbox("M")
        char_w = max(1, bbox[2] - bbox[0])
        line_h = int(font_size * 1.35)
        chars_per_line = max(20, (W - 2 * MARGIN) // char_w)
        max_lines = (H - 2 * MARGIN) // line_h
        lines = []
        for para in text.splitlines():
            lines.extend(textwrap.wrap(para, width=chars_per_line) or [""])
        if len(lines) <= max_lines:
            truncated = False
            break
        truncated = True
    max_lines = (H - 2 * MARGIN) // line_h
    lines = lines[:max_lines]

    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    y = MARGIN
    for line in lines:
        draw.text((MARGIN, y), line, fill="black", font=font)
        y += line_h
    img.save(path, optimize=True)
    return truncated


def render_query_image(text: str, path: Path) -> None:
    """Render a (short) query string to a legible image — large font, square ~1 MP canvas.

    Steelmans the "render-query" ablation: the query text fills the image at a readable size
    rather than being lost as tiny text on a page canvas, so the vision path gets a fair shot.
    """
    text = text if (text and text.strip()) else " "
    Wq, Hq, Mq = 1024, 1024, 64
    font = _font(40)
    line_h = 56
    lines: list[str] = []
    for size in (40, 34, 28, 22, 17):
        font = _font(size)
        bbox = font.getbbox("M")
        char_w = max(1, bbox[2] - bbox[0])
        line_h = int(size * 1.4)
        chars_per_line = max(12, (Wq - 2 * Mq) // char_w)
        max_lines = (Hq - 2 * Mq) // line_h
        lines = []
        for para in text.splitlines():
            lines.extend(textwrap.wrap(para, width=chars_per_line) or [""])
        if len(lines) <= max_lines:
            break
    lines = lines[: (Hq - 2 * Mq) // line_h]
    img = Image.new("RGB", (Wq, Hq), "white")
    draw = ImageDraw.Draw(img)
    y = Mq
    for line in lines:
        draw.text((Mq, y), line, fill="black", font=font)
        y += line_h
    img.save(path, optimize=True)


def prepare_render(dataset: str, source: str = "provided") -> None:
    """Render every corpus page's text to an image under data/render/<dataset>/<source>/."""
    corpus = load_corpus(dataset)
    if source == "provided":
        texts = corpus["text_provided"].fillna("").tolist()
    else:
        ocr = load_ocr_texts(dataset, source)
        texts = [ocr.get(d, "") for d in corpus["doc_id"]]

    out_dir = RENDER_DIR / dataset / source
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    done = set()
    if manifest.exists():
        with open(manifest) as f:
            done = {json.loads(line)["doc_id"] for line in f}

    n_trunc = n_new = 0
    with open(manifest, "a") as mf:
        for doc_id, text in zip(corpus["doc_id"], texts):
            if doc_id in done:
                continue
            fname = doc_id.replace("/", "__") + ".png"
            truncated = render_text(text, out_dir / fname)
            mf.write(json.dumps({"doc_id": doc_id, "file": fname, "truncated": truncated}) + "\n")
            n_new += 1
            n_trunc += truncated
            if n_new % 1000 == 0:
                log.info("rendered %d pages (%d truncated)", n_new, n_trunc)
                mf.flush()
    log.info("render done: %d new pages, %d truncated (%.1f%%)", n_new, n_trunc, 100 * n_trunc / max(1, n_new))


def render_paths(dataset: str, source: str, doc_ids: list[str]) -> list[str]:
    out_dir = RENDER_DIR / dataset / source
    manifest = out_dir / "manifest.jsonl"
    files: dict[str, str] = {}
    if manifest.exists():
        with open(manifest) as f:
            for line in f:
                rec = json.loads(line)
                files[rec["doc_id"]] = rec["file"]
    coverage = sum(d in files for d in doc_ids) / max(1, len(doc_ids))
    if coverage < 0.98:
        raise RuntimeError(f"render coverage only {coverage:.1%} — run `bench prepare-render` first")
    return [str(out_dir / files[d]) for d in doc_ids]
