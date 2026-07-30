"""R1 latency CLI: thin driver over `bench.mvcomp.latency.run_latency`, reusing
`scripts/r1_grid.py`'s grid expansion + corpus/queries resolution so the same
(model, dataset, point, seed, fit-tag) selects the identical MethodSpecs and page
subset as the quality grid.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_latency.py \\
        --model nemotron-colembed-v2-8b --dataset vidore_v3 --point all --fit-tag vidore19000s0 \\
        --device cpu
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_latency.py \\
        --model nemotron-colembed-v2-8b --dataset vidore_v3 --point 2000 --seed s0 \\
        --fit-tag vidore19000s0 --device cuda --only full,bin,pca256

Queries: loaded from the same `_queries_*.npz` dump `r1_grid.py` uses (or an explicit
`--queries-npz`), capped at `--n-measure` query tensors (no qrels/manifest filtering
-- unlike the quality grid, timing doesn't care whether a query has a relevant doc in
the selected subset).

Writes, per (point, seed, spec, device):
  - one line appended to `runs/r1_latency/latency.jsonl` (append-only human-readable
    log; NOT read by anything downstream -- `r1_frontier.py::load_latency` globs
    `*.json`, which does not match `.jsonl`).
  - one per-spec file `runs/r1_latency/<model>_<dataset>_<point>_<seed>_<method>_<device>.json`,
    which IS what `r1_frontier.py::load_latency` reads. Per that function's docstring,
    each such file must be a JSON **list** of records (not a bare object -- a bare
    dict would silently `list.extend()` over its *keys*), with fields model, dataset,
    point, seed, method, device, median_ms, p95_ms; `device` spelled "cpu"|"gpu"
    (never "cuda" -- `join_latency` compares it literally against those two strings).
    This module writes exactly that shape, plus n_pages/n_warmup/n_measure (extra
    columns `load_latency`/`join_latency` simply never select).
  - Skip-if-exists on the per-spec JSON makes reruns resumable, like r1_grid.py's run
    dirs.
"""

import argparse
import json
from pathlib import Path

from bench import paths
from bench.mvcomp.latency import run_latency
from r1_grid import _resolve_queries_npz, _resolve_subset, expand_grid


def _device_label(device: str) -> str:
    """Map a torch device string to the "cpu"|"gpu" spelling r1_frontier.py's
    load_latency/join_latency compare against literally -- passing through "cuda"
    unmapped would leave median_ms_gpu empty forever."""
    return "gpu" if device == "cuda" else "cpu"


def run_latency_grid(
    *, cache, page_indices, queries, specs, latency_dir,
    model, dataset, point, seed, device, n_warmup: int = 20, n_measure: int = 200,
) -> list[dict]:
    """Time every spec on one resolved (cache, subset, queries) point; write a
    per-spec JSON + append one line to latency.jsonl. Resumable: any spec whose
    per-spec JSON already exists is skipped (log-only, not re-measured, not
    re-appended). Returns one record dict per NEWLY measured spec."""
    latency_dir = Path(latency_dir)
    latency_dir.mkdir(parents=True, exist_ok=True)
    dev_label = _device_label(device)
    jsonl_path = latency_dir / "latency.jsonl"
    results: list[dict] = []

    for spec in specs:
        out_path = latency_dir / f"{model}_{dataset}_{point}_{seed}_{spec.name}_{dev_label}.json"
        if out_path.exists():
            print(f"[skip] {spec.name}: latency JSON exists ({out_path.name})")
            continue

        stats = run_latency(
            cache, page_indices, queries, spec, device, n_warmup=n_warmup, n_measure=n_measure
        )
        record = {
            "model": model, "dataset": dataset, "point": point, "seed": seed,
            "method": spec.name, "device": dev_label,
            "median_ms": stats["median_ms"], "p95_ms": stats["p95_ms"],
            "n_pages": stats["n_pages"], "n_warmup": n_warmup, "n_measure": n_measure,
        }
        out_path.write_text(json.dumps([record]))
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[ok] {spec.name:28s} median_ms={record['median_ms']:>8.3f}  "
              f"p95_ms={record['p95_ms']:>8.3f}  device={dev_label}")
        results.append(record)

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--point", required=True, help="ladder size (e.g. '2000') or 'all'")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--fit-tag", required=True, help="which corpus's PCA/PQ fits to load")
    ap.add_argument("--only", default=None, help="comma-separated method-name filter")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--n-warmup", type=int, default=20)
    ap.add_argument("--n-measure", type=int, default=200)
    ap.add_argument("--cache-dir", action="append", default=None,
                    help="mv cache dir (repeatable); default <index>/<dataset>/<model>/image/mv_pooled_all")
    ap.add_argument("--queries-npz", default=None, help="explicit query dump; else auto-derived")
    a = ap.parse_args()

    import yaml

    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.schema import load_corpus
    from r1_dump_queries import load_query_npz

    cfg = load_model_config(a.model)
    model_name = cfg.name

    sources = ([Path(c) for c in a.cache_dir] if a.cache_dir
               else [paths.INDEX_DIR / a.dataset / model_name / "image" / "mv_pooled_all"])
    cache = CorpusCache(sources)

    # native token dim from the first cached page -> which grid family to expand
    _, first_page = next(cache.iter_pages([0], device="cpu"))
    d_native = int(first_page.shape[-1])
    family = str(d_native)
    grid = yaml.safe_load(open(paths.CONFIGS_DIR / "r1_grid.yaml"))
    if family not in grid["families"]:
        raise SystemExit(f"no grid family for native dim {d_native}; have {list(grid['families'])}")

    specs = expand_grid(grid, family, fit_tag=a.fit_tag)
    if a.only:
        wanted = {s.strip() for s in a.only.split(",")}
        specs = [s for s in specs if s.name in wanted]
        missing = wanted - {s.name for s in specs}
        if missing:
            raise SystemExit(f"--only names not in grid: {sorted(missing)}")
    print(f"family={family} d_native={d_native} -> {len(specs)} method(s); cache n_pages={cache.n_pages}")

    corpus = load_corpus(a.dataset)
    page_indices, _doc_ids, _manifest_queries = _resolve_subset(a.point, a.seed, a.dataset, corpus)

    qpath = _resolve_queries_npz(a.queries_npz, paths.INDEX_DIR, a.dataset, model_name)
    dump_uids, dump_embs = load_query_npz(qpath)
    queries = list(dump_embs)[: a.n_measure]
    if not queries:
        raise SystemExit(f"no queries found in {qpath}")
    print(f"point={a.point} seed={a.seed}: {len(page_indices)} pages, "
          f"{len(queries)} quer{'y' if len(queries) == 1 else 'ies'} "
          f"(of {len(dump_uids)} in dump) from {qpath.name}")

    results = run_latency_grid(
        cache=cache, page_indices=page_indices, queries=queries, specs=specs,
        latency_dir=paths.RUNS_DIR / "r1_latency",
        model=model_name, dataset=a.dataset, point=a.point, seed=a.seed,
        device=a.device, n_warmup=a.n_warmup, n_measure=a.n_measure,
    )
    print(f"done: {len(results)} new measurement(s), {len(specs) - len(results)} skipped")


if __name__ == "__main__":
    main()
