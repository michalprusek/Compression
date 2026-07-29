"""R1 extended-scale point: one ladder point evaluated against a much larger corpus by
pooling in ALL pages (or a --dist-count-limited prefix) of a second dataset as pure,
unjudged distractors.

Corpus = {vidore_v3 ladder point (default 19000/s0) pages} ∪ {every page of --dist-dataset
(default mmdocir), or only the first --dist-count of them (manifest order) when that flag
is given} ≈ 39.6k pages at full scale. The distractors carry no qrels: queries and qrels
stay the vidore ladder ones, so nDCG@10 is affected ONLY through genuine distraction (a
distractor can be retrieved but is never relevant), never through the metric itself.

Mechanics: one CorpusCache spans the 8 vidore ``mv_subset_*`` dirs (in corpus block order:
finance_fr finance_en computer_science hr energy industrial pharmaceuticals physics) plus
the distractor dataset's ``mv_pooled_all`` dir, so the global page index is vidore rows
0..N-1 (N = full vidore corpus, expected 19252) then distractor rows N... . page_indices /
doc_ids are assembled by ``build_ext_indices``: the ladder point's vidore rows (addressed
by vidore corpus position, exactly as r1_grid._resolve_subset) followed by every distractor
row (or only its first --dist-count rows, in that same manifest order, when --dist-count >
0), with distractor doc_ids prefixed ``dist/`` so they can never collide with a vidore
doc_id or appear in qrels. The assembled point is then handed to r1_grid.run_grid under the
point label ``39600`` (override with --point-label) so its run dirs live in their own
frontier facet, separate from the plain ladder points.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_ext_point.py \
        --model nemotron-colembed-v2-8b --fit-tag vidore19000 \
        --dist-dataset mmdocir --transform-workers 8

    # nested, partial-scale variant: only the first 5000 distractor pages (manifest order)
    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_ext_point.py \
        --model nemotron-colembed-v2-8b --fit-tag vidore19000 \
        --dist-dataset mmdocir --dist-count 5000 --point-label 24252 --transform-workers 8
"""

import argparse
from pathlib import Path

EXPECTED_VIDORE_PAGES = 19252  # full vidore_v3 corpus = vidore cache pages (rows 0..19251)


def build_ext_indices(vidore_corpus_df, ladder_point_docids, n_vidore_cache_pages, dist_corpus_df,
                       dist_count=0, dist_seed=0):
    """Assemble (page_indices, doc_ids) for an extended-scale point over a combined cache.

    The combined CorpusCache is [vidore cache pages] ++ [distractor cache pages]: vidore
    occupies global rows ``0..n_vidore_cache_pages-1`` (addressed by each doc's position in
    ``vidore_corpus_df``, which must match the cache's concatenation order), the distractor
    corpus occupies the contiguous rows ``n_vidore_cache_pages..`` in ``dist_corpus_df``
    order.

    The selected point is the ladder point's vidore pages followed by distractor pages: ALL
    of them by default (``dist_count=0``), or only the FIRST ``dist_count`` rows when it is
    > 0. "First" means the row order given by ``dist_seed`` (below), so a smaller
    --dist-count is always a strict prefix of a larger one AT THE SAME SEED: points nest
    along the scale axis, which is what lets a drift slope be read off them. Distractor
    doc_ids are prefixed ``dist/`` so they are guaranteed collision-free with real vidore
    doc_ids and therefore never appear in the vidore qrels -- they are pure, unjudged
    distractors that can be retrieved but are always non-relevant.

    ``dist_seed`` selects WHICH distractors, and exists because the ladder seed alone cannot
    produce independent draws at these scales. The vidore block is drawn from a 19,252-page
    corpus, so at ladder point 19000 the three ladder seeds share 98.7% of their pages
    (18,754 of 19,000) -- s0/s1/s2 are near-duplicates there by construction. With the
    distractor block fixed as well, re-running an extended point under another ladder seed
    would re-score an essentially identical corpus, and the three results would agree to
    within noise for reasons that have nothing to do with sampling variability. Estimating a
    drift slope from those would understate its variance and shrink the ceiling spuriously.

    ``dist_seed=0`` is the identity permutation, i.e. exactly the manifest order every
    existing extended-point run used, so those results stay reproducible bit-for-bit; a
    nonzero seed permutes the distractor rows with ``default_rng(dist_seed)`` before the
    prefix is taken, giving a genuinely independent distractor draw at every scale.

    Returns (page_indices, doc_ids), position-aligned: ``doc_ids[i]`` is the doc cached at
    global page ``page_indices[i]`` (the position convention r1_grid.run_grid /
    offline.write_run rely on)."""
    import numpy as np

    pos_of_doc = {str(d): i for i, d in enumerate(vidore_corpus_df["doc_id"].astype(str))}
    vidore_indices = [pos_of_doc[str(d)] for d in ladder_point_docids]
    vidore_doc_ids = [str(d) for d in ladder_point_docids]

    # Permute cache ROWS, not just doc_ids: a distractor's cache row is its position in
    # dist_corpus_df, so the two must be permuted together or every page would carry
    # another page's embedding -- the positional-indexing trap CorpusCache cannot catch.
    n_all = len(dist_corpus_df)
    order = (np.arange(n_all) if dist_seed == 0
             else np.random.default_rng(dist_seed).permutation(n_all))
    if dist_count > 0:
        order = order[:dist_count]

    dist_raw = [str(d) for d in dist_corpus_df["doc_id"].to_numpy()[order]]
    dist_indices = [n_vidore_cache_pages + int(r) for r in order]
    dist_doc_ids = [f"dist/{d}" for d in dist_raw]

    return vidore_indices + dist_indices, vidore_doc_ids + dist_doc_ids


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--fit-tag", required=True, help="which corpus's PCA/PQ fits to load")
    ap.add_argument("--dataset", default="vidore_v3", help="ladder dataset (supplies gold pages + queries)")
    ap.add_argument("--ladder-point", default="19000", help="ladder size whose pages seed the vidore block")
    ap.add_argument("--seed", default="s0")
    ap.add_argument("--dist-dataset", default="mmdocir", help="dataset whose every page is a distractor")
    ap.add_argument("--dist-count", type=int, default=0,
                    help="use only the first N distractor-corpus rows (in --dist-seed order) as "
                         "distractors instead of all of them; 0 (default) = all pages of "
                         "--dist-dataset. A smaller --dist-count is always a prefix of a larger "
                         "one at the same seed, so points nest along the scale axis.")
    ap.add_argument("--dist-seed", type=int, default=None,
                    help="which distractor draw to use. 0 = manifest order (the draw every "
                         "existing extended-point run used). Default: derived from --seed "
                         "(s0->0, s1->1, ...). This, not --seed, is what makes two extended "
                         "points independent: the vidore block is 98.7%% shared across ladder "
                         "seeds at point 19000, so --seed alone re-scores the same corpus.")
    ap.add_argument("--point-label", default="39600",
                    help="run-dir point label for the combined scale (its own frontier facet)")
    ap.add_argument("--only", default=None, help="comma-separated method-name filter")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--transform-workers", type=int, default=0,
                    help="process-parallel doc-side transform workers for pool/stack specs; 0 = serial")
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--queries-npz", default=None, help="explicit query dump; else auto-derived")
    ap.add_argument("--cache-dir", action="append", default=None,
                    help="override the full source list (repeatable, IN cache order); default = 8 vidore "
                         "mv_subset_* dirs (corpus block order) + <dist>/<model>/image/mv_pooled_all")
    a = ap.parse_args()
    if a.dist_count < 0:
        raise SystemExit(f"--dist-count must be >= 0 (0 = all), got {a.dist_count}")
    if a.dist_seed is None:  # s0 -> 0 keeps every pre-existing extended point reproducible
        if not (a.seed.startswith("s") and a.seed[1:].isdigit()):
            raise SystemExit(f"--seed {a.seed!r} is not of the form s<int>; pass --dist-seed explicitly")
        a.dist_seed = int(a.seed[1:])

    import yaml

    from bench import paths
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.schema import load_corpus, load_qrels, qrels_to_ranx_dict
    from r1_dump_queries import load_query_npz
    from r1_grid import (
        _resolve_queries_npz, _resolve_subset, corpus_block_order, expand_grid,
        measure_avg_tokens, run_grid,
    )

    cfg = load_model_config(a.model)
    model_name = cfg.name

    vidore_corpus = load_corpus(a.dataset)
    dist_corpus = load_corpus(a.dist_dataset)

    # corpus block order = subset first-appearance order in the vidore corpus, which is exactly
    # how the 8 mv_subset_* caches concatenate into a corpus-aligned page index. CorpusCache
    # addresses pages by POSITION, so any other order silently retrieves the wrong document
    # (see resolve_cache_sources in r1_grid.py) — validate an explicit list, never trust a glob.
    blocks = corpus_block_order(vidore_corpus)
    if a.cache_dir:
        sources = [Path(c) for c in a.cache_dir]
        # The old check compared only the RELATIVE order of mv_subset_* names, which left the hole
        # it was written to close. It said nothing about absolute position, and a pooled cache is
        # invisible to it: pass the distractor's mv_pooled_all FIRST and `got` still equals
        # `blocks`, so the guard passes while every vidore page index is offset by n_dist and each
        # gold page becomes a distractor. The two asserts below cannot catch it either -- they
        # check the page TOTAL, which is unchanged by a permutation. A source list with no
        # recognised mv_subset_* names at all also slipped through, because `got` was then empty.
        #
        # Validate by dataset-of-origin and position instead. Path layout is
        # data/index/<dataset>/<model>/image/<cache dir>, so parts[-4] is the dataset.
        got = [p.name[len("mv_subset_"):] for p in sources if p.name.startswith("mv_subset_")]
        vid_srcs = [p for p in sources if p.parts[-4] == a.dataset]
        dist_srcs = [p for p in sources if p.parts[-4] == a.dist_dataset]
        if len(vid_srcs) + len(dist_srcs) != len(sources):
            raise SystemExit(
                f"--cache-dir holds a source from neither {a.dataset} nor {a.dist_dataset}:\n  "
                + "\n  ".join(str(p) for p in sources
                              if p.parts[-4] not in (a.dataset, a.dist_dataset)))
        if sources[:len(vid_srcs)] != vid_srcs:
            raise SystemExit(
                f"every {a.dataset} cache dir must precede every {a.dist_dataset} one; "
                f"CorpusCache indexes positionally, so interleaving them offsets each vidore "
                f"page by the distractor block size and turns every gold page into a distractor."
                f"\n  got: {[str(p) for p in sources]}")
        if got and got != blocks:
            raise SystemExit(
                f"--cache-dir mv_subset_* order is not the {a.dataset} corpus block order.\n"
                f"  got : {got}\n  want: {blocks}"
            )
    else:
        sources = [paths.INDEX_DIR / a.dataset / model_name / "image" / f"mv_subset_{b}" for b in blocks]
        sources.append(paths.INDEX_DIR / a.dist_dataset / model_name / "image" / "mv_pooled_all")
    cache = CorpusCache(sources)

    n_vidore, n_dist = len(vidore_corpus), len(dist_corpus)
    # n_dist here is always the FULL distractor corpus/cache size, independent of
    # --dist-count: these two guards validate the underlying combined cache is complete.
    # --dist-count only shrinks how many of those cached distractor pages build_ext_indices
    # selects (below) -- it never changes what the cache itself is expected to hold.
    assert cache.n_pages == n_vidore + n_dist, (
        f"cache has {cache.n_pages} pages; expected {n_vidore} vidore + {n_dist} dist "
        f"= {n_vidore + n_dist} (full {a.dist_dataset} corpus, independent of --dist-count; "
        f"check --cache-dir order / that both dataset caches are complete)"
    )
    assert cache.n_pages == EXPECTED_VIDORE_PAGES + n_dist, (
        f"cache n_pages {cache.n_pages} != {EXPECTED_VIDORE_PAGES} + {n_dist} dist (full "
        f"{a.dist_dataset} corpus, independent of --dist-count); the vidore block is "
        f"{n_vidore} pages, not the documented {EXPECTED_VIDORE_PAGES}"
    )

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

    # ladder subset resolution reuses r1_grid; we only need the ladder doc_ids + manifest
    # query set (the page positions are re-derived by build_ext_indices over the combined cache).
    _, point_docs, manifest_queries = _resolve_subset(a.ladder_point, a.seed, a.dataset, vidore_corpus)
    page_indices, doc_ids = build_ext_indices(
        vidore_corpus, point_docs, n_vidore, dist_corpus,
        dist_count=a.dist_count, dist_seed=a.dist_seed,
    )
    subset_docs = set(doc_ids)  # includes dist/ ids; qrels never reference them

    qrels = load_qrels(a.dataset)
    qpath = _resolve_queries_npz(a.queries_npz, paths.INDEX_DIR, a.dataset, model_name)
    dump_uids, dump_embs = load_query_npz(qpath)
    dump_uids = [str(u) for u in dump_uids]
    emb_of = dict(zip(dump_uids, dump_embs))

    # keep a query iff it is in the ladder manifest AND still has a gold in the selected
    # subset (the ladder guarantees every gold is in every point, so all 92 survive)
    qrels_by_q: dict[str, set] = {}
    for row in qrels.itertuples(index=False):
        qrels_by_q.setdefault(str(row.query_uid), set()).add(str(row.doc_id))
    uids, q_embs = [], []
    for u in dump_uids:  # dump order -> stable, aligned uids/q_embs
        if manifest_queries is not None and u not in manifest_queries:
            continue
        if not (qrels_by_q.get(u, set()) & subset_docs):
            continue
        uids.append(u)
        q_embs.append(emb_of[u])
    if not uids:
        raise SystemExit("no queries left after manifest/qrels-in-subset filtering")

    qsel = qrels[qrels["query_uid"].astype(str).isin(set(uids))]
    qrels_dict = qrels_to_ranx_dict(qsel)
    avg_tokens = measure_avg_tokens(cache, page_indices, device=a.device)
    n_dist_used = len(page_indices) - len(point_docs)  # actual selection, <= n_dist iff --dist-count
    print(
        f"ladder {a.dataset} {a.ladder_point}/{a.seed} ({len(point_docs)} pages) + "
        f"{n_dist_used}/{n_dist} {a.dist_dataset} distractors (draw {a.dist_seed}) = "
        f"{len(page_indices)} pages, {len(uids)} queries, avg_tokens={avg_tokens:.1f}, "
        f"label={a.point_label}, queries={qpath.name}"
    )

    results = run_grid(
        cache=cache, page_indices=page_indices, doc_ids=doc_ids, uids=uids, q_embs=q_embs,
        specs=specs, qrels_dict=qrels_dict, runs_dir=paths.RUNS_DIR,
        model=model_name, dataset=a.dataset, point=a.point_label, seed=a.seed, fit_tag=a.fit_tag,
        d_native=d_native, avg_tokens=avg_tokens, top_k=a.top_k, device=a.device,
        transform_workers=a.transform_workers,
    )
    print(f"done: {len(results)} new run(s), {len(specs) - len(results)} skipped")


if __name__ == "__main__":
    main()
