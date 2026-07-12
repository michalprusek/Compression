"""Distractor-pool pipeline: turn license-clean public PDFs into a bench dataset of
rendered page images, used to extend the R1 scale ladder to ~150k pages (plan Task 15).

SOURCE: GovDocs1 (Garfinkel et al.) — ~1M mixed government files, PUBLIC DOMAIN, served
as 1000 zip archives of ~1000 files each at
``https://corp.digitalcorpora.org/corpora/files/govdocs1/zipfiles/NNN.zip`` (NNN = 000..999).
We download zips one at a time, keep ONLY the ``*.pdf`` members, render each PDF's first few
pages to PNG at 150 DPI with ``pdftoppm``, then delete the PDFs and the zip (disk hygiene) —
only the page PNGs survive. Page images are the distractors: they carry no queries and no
qrels, so pooling them into a retrieval corpus lowers nDCG@10 ONLY through genuine
distraction, never through the metric (see scripts/r1_ext_point.py).

Two subcommands (combinable in one invocation):

  --fetch     download + render, stopping once --target-pages images exist. Resumable:
              zips already handled are recorded in ``<workdir>/processed_zips.txt`` and
              skipped; corrupt PDFs / failed renders are skipped gracefully; a zip that
              fails to download is left unmarked so the next run retries it.
  --manifest  scan the rendered pages and write the bench dataset layout (corpus.parquet +
              EMPTY queries.parquet / qrels.parquet with the right columns) so the pool is a
              first-class dataset resolvable by name.

DATASET LAYOUT / why --workdir defaults to the dataset dir:
``bench.schema.load_corpus(name)`` reads ``<BENCH_DATA_ROOT>/datasets/<name>/corpus.parquet``
and resolves each ``image_path`` relative to that same directory. So for
``r1_embed_corpus.py --dataset r1_distractors`` and ``r1_ext_point.py --dist-dataset
r1_distractors`` to work UNCHANGED, the pages and corpus.parquet must live under
``bench.paths.dataset_dir("r1_distractors")`` — which is exactly the default ``--workdir``
here (honouring ``BENCH_DATA_ROOT``; = /data/datasets/r1_distractors on kajman). Images are
stored at ``<workdir>/pages/gd1/<zip>_<pdf>_p<i>.png`` and recorded in corpus.parquet with
``image_path`` = ``pages/gd1/...png`` (relative to workdir) and ``doc_id`` = ``gd1/<zip>_<pdf>_p<i>``.

NESTED POOLS: build_manifest sorts rows deterministically by image_path, so corpus.parquet
has a STABLE order that does not depend on fetch order. The ordering of doc_ids in
corpus.parquet IS the nesting order — a 50k pool is the first 50k rows of the 150k pool, so
scale-ladder points stay nested (50k ⊂ 150k). Keep this sort stable; re-running --manifest on
a grown pages/ dir only appends new rows at their sorted positions.

EMBEDDING (Task 15 Step 2 — chosen path): embedding/caching is NOT done here. Once the
dataset layout exists, the existing cache builder handles it with zero new code:
``r1_embed_corpus.py --dataset r1_distractors --arm image`` embeds every page through the
adapter and writes ``<INDEX_DIR>/r1_distractors/<model>/image/mv_pooled_all/mv_*.npz`` — the
exact cache dir ``r1_ext_point.py`` mounts as a second CorpusCache source. This reuses the
sharded, resumable embedder rather than re-implementing a `stream_search` loop here.

    # 1) fetch + render (multi-day for ~131k pages; resumable — run in tmux)
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_distractors.py --fetch --target-pages 131000

    # 2) build the dataset manifest (fast)
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_distractors.py --manifest

    # 3) embed with the two late-interaction models (one GPU each, tmux)
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_embed_corpus.py \
        --model nemotron-colembed-v2-8b --dataset r1_distractors --arm image
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_embed_corpus.py \
        --model colnomic-multimodal-7b --dataset r1_distractors --arm image
"""

import argparse
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

SUBSET = "govdocs1"
PREFIX = "gd1"  # doc_id / pages subdir namespace for the GovDocs1 source
BASE_URL = "https://corp.digitalcorpora.org/corpora/files/govdocs1/zipfiles"
PAGES_SUBDIR = "pages"
PROCESSED_LOG = "processed_zips.txt"
# Mirrors bench.schema.CORPUS_COLUMNS; write_dataset asserts they still match.
CORPUS_COLUMNS = ["doc_id", "subset", "image_path", "text_provided", "source_doc", "page_num"]


# --------------------------------------------------------------------------- #
# Manifest + nesting order (pure, no network / pdftoppm — the testable core)
# --------------------------------------------------------------------------- #
def _iter_page_pngs(pages_dir: Path):
    """All rendered page PNGs under pages_dir, in a STABLE, deterministic order (sorted by
    posix path). This order defines corpus.parquet row order = the nested-pool order."""
    pages_dir = Path(pages_dir)
    if not pages_dir.exists():
        return []
    return sorted(pages_dir.rglob("*.png"), key=lambda p: p.as_posix())


def build_manifest(workdir, subset: str = SUBSET):
    """Scan ``<workdir>/pages`` and build the corpus DataFrame (bench corpus schema).

    doc_id       = <pages-relative path without .png>, e.g. ``gd1/000_000123_p1``
    image_path   = <workdir-relative path>,            e.g. ``pages/gd1/000_000123_p1.png``
    source_doc   = the originating PDF,                 e.g. ``gd1/000_000123`` (strips _p<i>)
    page_num     = 1-based page index within that PDF

    Rows are sorted by image_path so the manifest is reproducible regardless of fetch order;
    first-N-rows therefore gives nested distractor pools (50k ⊂ 150k)."""
    import pandas as pd

    workdir = Path(workdir)
    pages_dir = workdir / PAGES_SUBDIR
    rows = []
    for png in _iter_page_pngs(pages_dir):
        image_path = png.relative_to(workdir).as_posix()
        doc_id = png.relative_to(pages_dir).with_suffix("").as_posix()
        m = re.search(r"^(.*)_p(\d+)$", doc_id)
        source_doc = f"{PREFIX}/{m.group(1).split('/', 1)[-1]}" if m else doc_id
        page_num = int(m.group(2)) if m else 0
        rows.append((doc_id, subset, image_path, "", source_doc, page_num))
    return pd.DataFrame(rows, columns=CORPUS_COLUMNS)


def write_dataset(workdir, subset: str = SUBSET):
    """Write the minimal bench dataset layout under workdir: corpus.parquet (from
    build_manifest) plus EMPTY queries.parquet / qrels.parquet carrying the correct columns,
    so load_queries / load_qrels never crash even though the pool has none. Returns
    (corpus_path, n_pages)."""
    import pandas as pd

    from bench.schema import CORPUS_COLUMNS as SCHEMA_CORPUS, QREL_COLUMNS, QUERY_COLUMNS

    assert CORPUS_COLUMNS == SCHEMA_CORPUS, (
        f"corpus schema drift: {CORPUS_COLUMNS} != bench.schema {SCHEMA_CORPUS}"
    )
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    corpus = build_manifest(workdir, subset)
    corpus_path = workdir / "corpus.parquet"
    corpus.to_parquet(corpus_path, index=False)
    pd.DataFrame(columns=QUERY_COLUMNS).to_parquet(workdir / "queries.parquet", index=False)
    pd.DataFrame(columns=QREL_COLUMNS).to_parquet(workdir / "qrels.parquet", index=False)
    return corpus_path, len(corpus)


# --------------------------------------------------------------------------- #
# Resumability bookkeeping (pure)
# --------------------------------------------------------------------------- #
def read_processed_zips(workdir) -> set[int]:
    p = Path(workdir) / PROCESSED_LOG
    if not p.exists():
        return set()
    return {int(tok) for tok in p.read_text().split() if tok.strip().lstrip("-").isdigit()}


def remaining_zips(workdir, zip_start: int, zip_end: int) -> list[int]:
    """Zip numbers in [zip_start, zip_end) not yet recorded as processed."""
    done = read_processed_zips(workdir)
    return [z for z in range(zip_start, zip_end) if z not in done]


def mark_zip_processed(workdir, zipnum: int) -> None:
    p = Path(workdir) / PROCESSED_LOG
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(f"{zipnum}\n")


def count_pages(workdir) -> int:
    return len(_iter_page_pngs(Path(workdir) / PAGES_SUBDIR))


# --------------------------------------------------------------------------- #
# Fetch + render primitives
# --------------------------------------------------------------------------- #
def _sanitize(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_") or "doc"


def download_zip(zipnum: int, dest: Path, base_url: str = BASE_URL,
                 timeout: int = 120, retries: int = 3) -> str:
    """Stream one GovDocs1 zip to `dest`. Returns 'ok', 'missing' (HTTP 404 — permanently
    skip), or 'error' (transient — leave unmarked so a later run retries)."""
    import requests

    url = f"{base_url}/{zipnum:03d}.zip"
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 404:
                    return "missing"
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            return "ok"
        except Exception as e:  # noqa: BLE001 — any network/IO error is a transient retry
            print(f"  [zip {zipnum:03d}] download attempt {attempt + 1}/{retries} failed: {e}")
            time.sleep(2 * (attempt + 1))
    return "error"


def extract_pdfs(zip_path: Path, out_dir: Path) -> list[tuple[Path, str]]:
    """Extract only *.pdf members to out_dir. Returns [(temp_pdf_path, clean_stem), ...];
    temp files are index-prefixed to stay unique, `clean_stem` names the final page images.
    Corrupt archives / members are skipped."""
    out: list[tuple[Path, str]] = []
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as e:
        print(f"  bad zip {zip_path.name}: {e}")
        return out
    with zf:
        for idx, member in enumerate(zf.namelist()):
            if not member.lower().endswith(".pdf"):
                continue
            stem = _sanitize(Path(member).stem)
            dest = out_dir / f"{idx:05d}_{stem}.pdf"
            try:
                with zf.open(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            except (zipfile.BadZipFile, OSError, RuntimeError) as e:
                print(f"  skip member {member}: {e}")
                continue
            out.append((dest, stem))
    return out


def render_pdf(pdf_path, out_dir, doc_prefix: str,
               dpi: int = 150, max_pages: int = 10, timeout: int = 180) -> list[Path]:
    """Render the first `max_pages` pages of one PDF to PNG at `dpi` via pdftoppm, renaming
    outputs to ``<out_dir>/<doc_prefix>_p<i>.png`` (i = 1-based). Returns the final paths, or
    [] if pdftoppm fails/times out (corrupt PDF -> graceful skip). Renders into a temp dir so
    a partial failure leaves no half-named images in out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        prefix = Path(td) / "pg"
        try:
            subprocess.run(
                ["pdftoppm", "-png", "-r", str(dpi), "-f", "1", "-l", str(max_pages),
                 str(pdf_path), str(prefix)],
                check=True, timeout=timeout,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
            return []
        finals: list[Path] = []
        for i, src in enumerate(sorted(Path(td).glob("pg*.png")), start=1):
            dst = out_dir / f"{doc_prefix}_p{i}.png"
            shutil.move(str(src), str(dst))
            finals.append(dst)
    return finals


def run_fetch(workdir, target_pages: int, zip_start: int, zip_end: int, base_url: str,
              dpi: int, max_pages_per_pdf: int) -> int:
    """Download/extract/render zips sequentially until `target_pages` PNGs exist under
    workdir/pages. Resumable and disk-clean (only the page PNGs persist). Returns the final
    cumulative page count."""
    workdir = Path(workdir)
    pages_root = workdir / PAGES_SUBDIR / PREFIX
    pages_root.mkdir(parents=True, exist_ok=True)

    total = count_pages(workdir)
    print(f"[resume] {total} page(s) already rendered under {workdir / PAGES_SUBDIR}")
    if total >= target_pages:
        print(f"[done] target {target_pages} already met; nothing to fetch")
        return total

    for zipnum in remaining_zips(workdir, zip_start, zip_end):
        if total >= target_pages:
            break
        with tempfile.TemporaryDirectory(prefix=f"gd1_{zipnum:03d}_") as td:
            tdp = Path(td)
            zpath = tdp / f"{zipnum:03d}.zip"
            status = download_zip(zipnum, zpath, base_url)
            if status == "missing":
                print(f"[zip {zipnum:03d}] HTTP 404 -> marking processed (skip)")
                mark_zip_processed(workdir, zipnum)
                continue
            if status == "error":
                print(f"[zip {zipnum:03d}] download failed after retries -> will retry next run")
                continue
            pdfs = extract_pdfs(zpath, tdp)
            zpath.unlink(missing_ok=True)
            rendered_here = n_fail = 0
            for pdf_path, stem in pdfs:
                if total >= target_pages:
                    break
                imgs = render_pdf(pdf_path, pages_root, f"{zipnum:03d}_{stem}",
                                  dpi=dpi, max_pages=max_pages_per_pdf)
                pdf_path.unlink(missing_ok=True)
                if not imgs:
                    n_fail += 1
                rendered_here += len(imgs)
                total += len(imgs)
            mark_zip_processed(workdir, zipnum)
            print(f"[zip {zipnum:03d}] {len(pdfs)} pdf(s), {n_fail} unreadable -> "
                  f"{rendered_here} page(s) | cumulative {total}/{target_pages}")

    print(f"[done] {total} page(s) under {workdir / PAGES_SUBDIR}")
    return total


def default_workdir() -> Path:
    from bench import paths

    return paths.dataset_dir("r1_distractors")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--fetch", action="store_true", help="download + render GovDocs1 PDFs")
    ap.add_argument("--manifest", action="store_true",
                    help="write corpus.parquet + empty queries/qrels for the rendered pages")
    ap.add_argument("--target-pages", type=int, default=120000,
                    help="stop fetching once this many page PNGs exist (default 120000)")
    ap.add_argument("--workdir", default=None,
                    help="dataset dir (default: bench dataset_dir('r1_distractors'), honours BENCH_DATA_ROOT)")
    ap.add_argument("--zip-start", type=int, default=0, help="first GovDocs1 zip number (default 0)")
    ap.add_argument("--zip-end", type=int, default=1000, help="one past last zip number (default 1000)")
    ap.add_argument("--base-url", default=BASE_URL, help="GovDocs1 zipfiles base URL")
    ap.add_argument("--dpi", type=int, default=150, help="render resolution (default 150)")
    ap.add_argument("--max-pages-per-pdf", type=int, default=10,
                    help="cap pages rendered per PDF for page diversity (default 10)")
    ap.add_argument("--subset", default=SUBSET, help="corpus 'subset' label (default govdocs1)")
    a = ap.parse_args()
    if not (a.fetch or a.manifest):
        ap.error("nothing to do: pass --fetch and/or --manifest")

    workdir = Path(a.workdir) if a.workdir else default_workdir()
    workdir.mkdir(parents=True, exist_ok=True)
    print(f"workdir = {workdir}")

    if a.fetch:
        run_fetch(workdir, a.target_pages, a.zip_start, a.zip_end, a.base_url,
                  a.dpi, a.max_pages_per_pdf)
    if a.manifest:
        corpus_path, n = write_dataset(workdir, a.subset)
        print(f"wrote {corpus_path} ({n} page(s)) + empty queries.parquet / qrels.parquet")


if __name__ == "__main__":
    main()
