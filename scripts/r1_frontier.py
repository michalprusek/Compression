"""R1 frontier collector + figures: aggregate every `runs/*_r1_*` run dir (written by
`scripts/r1_grid.py` via `bench.mvcomp.offline.write_run`) into one flat table,
per-family significance flags, and the three headline plots for the R1 design spec
(`docs/superpowers/specs/2026-07-10-r1-pareto-frontier-design.md`).

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_frontier.py \\
        [--runs-dir runs] [--latency-dir runs/r1_latency] \\
        [--out-csv runs/r1_frontier.csv] [--figs-dir runs/figs]

Run-dir layout consumed (one dir per (model, dataset, point, seed, method)):
    <runs_dir>/<ts>_<model>_<dataset>_image_r1_<point>_<seed>_<method>/
        run.parquet   query_uid, doc_id, rank, score
        qrels.json    {query_uid: {doc_id: relevance}}
        meta.json     {"method", "point", "seed", "model", "dataset",
                        "bytes_per_page", ...}  (bench.mvcomp.offline.write_run)

Optional latency JSONs (`<runs_dir>/r1_latency/*.json`, produced by a harness driving
`bench.mvcomp.latency.run_latency` per (model, dataset, point, seed, method, device) —
not yet wired up as of this script; the frontier collector tolerates their absence).
Each file is a JSON **list** of records with this exact schema:

    [{"model": str, "dataset": str, "point": str, "seed": str, "method": str,
      "device": "gpu" | "cpu", "median_ms": float, "p95_ms": float}, ...]

`device` selects which of the two output columns (`median_ms_gpu`/`median_ms_cpu`) a
record's `median_ms` lands in; `p95_ms` is read but not carried into the CSV (kept in
the JSON for anyone doing latency-specific analysis directly on `r1_latency/*.json`).

Output: `runs/r1_frontier.csv` with columns
    model, dataset, point, seed, method, fit_tag, tag_suffix, bytes_page, ndcg10,
    recall10, mrr10, sig_below_full, noninferior, mean_diff, mde,
    median_ms_gpu, median_ms_cpu

(`fit_tag`/`tag_suffix` carried from meta.json so cross-fit / sample-size / cross-model
variants sharing a (model,dataset,point,method) key stay distinguishable — the report's
"native fit" cells are `tag_suffix` empty; see collect_runs.)

All four significance columns are computed per (model, dataset, point, seed) family
against that family's own `method == "full"` row (see `mark_significance`):
  - sig_below_full (legacy) — paired Fisher randomization superiority screen + Holm
    correction across the whole family at once; True = significantly BELOW full.
  - noninferior (primary, review-driven) — paired one-sided NON-INFERIORITY permutation
    test at margin 0.01 nDCG@10, NO Holm (per-method deployment decision); True =
    positive evidence the method is no worse than full by more than the margin.
  - mean_diff — full − method mean nDCG@10 (positive = degradation).
  - mde — paired minimum-detectable-effect, so every n.s./inconclusive call carries the
    effect size it was powered to catch.
See `bench.mvcomp.knee` for both permutation schemes.

Figures (matplotlib only, no seaborn; see `dataviz` skill for the color/mark rules
followed here — this is a static, print-oriented figure set for an ECIR submission, so
only a light/white-background variant is produced, not a light+dark pair):
  - r1_frontier_bytes.pdf    one PDF page per (model, dataset, point): nDCG@10 vs
                             bytes/page (log-x), scatter colored by method family
                             (fixed hue order) + Pareto-front line. Points that are
                             statistically indistinguishable from that family's `full`
                             run (sig_below_full == False) are filled; points
                             significantly below it are hollow -- the fill/hollow
                             transition as bytes shrink IS the knee. `dense` /
                             `dense_rerank` baseline rows (if present -- produced by a
                             later phase, not this task) are drawn as horizontal
                             reference lines instead of scatter points.
  - r1_frontier_latency.pdf  identical layout, x = median_ms_cpu. Skipped (with a
                             printed note) if no run has latency data at all.
  - r1_knee_vs_scale.pdf     x = point size (log2), y = max compression ratio
                             (full_bytes_page / method_bytes_page) among methods
                             certified NON-INFERIOR to full (noninferior == True —
                             positive evidence of safety), one line per (model, dataset)
                             pair, max'd over seeds. Falls back to the legacy
                             `sig_below_full == False` criterion (with a note) if the
                             noninferior column is absent. Non-numeric points (e.g.
                             "all") are excluded with a printed note.

If no `*_r1_*` run dirs are found under --runs-dir, prints a message and exits 0 (this
script is meant to run against real data on kajman; an empty local `runs/` is normal).
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # headless: this script only ever writes PDFs, never shows a window
import matplotlib.pyplot as plt  # noqa: E402  (backend must be selected before this import)

from bench import paths
from bench.mvcomp.knee import fisher_knee, noninferiority, per_query_ndcg, summarize_power

RUN_GLOB = "*_r1_*"

# Non-inferiority margin for the deployment decision: 0.01 nDCG@10, ~3x the ~0.003
# parity-gate noise floor (see bench.mvcomp.knee.noninferiority for the justification).
NONINF_MARGIN = 0.01

CSV_COLUMNS = [
    "model", "dataset", "point", "seed", "method", "fit_tag", "tag_suffix",
    "bytes_page", "ndcg10", "recall10", "mrr10",
    "sig_below_full", "noninferior", "mean_diff", "mde",
    "median_ms_gpu", "median_ms_cpu",
]

# Fixed categorical hue order (dataviz skill, references/palette.md) -- assigned by
# METHOD FAMILY, never by insertion order or cycled, so a color always means the same
# thing across every figure this script produces.
FAMILY_COLORS = {
    "full": "#2a78d6",      # blue
    "pca": "#1baf7a",       # aqua
    "pq": "#eda100",        # yellow
    "binary": "#008300",    # green
    "pool": "#4a3aa7",      # violet
    "stack": "#e34948",     # red
    "fde": "#e87ba4",       # magenta
    "baseline": "#eb6834",  # orange
}
OTHER_COLOR = "#898781"  # muted ink -- any family beyond the fixed 8 folds into "other"
INK = "#0b0b0b"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"
MUTED = "#898781"

BASELINE_METHODS = {"dense", "dense_rerank"}


def method_family(method: str) -> str:
    """Map a MethodSpec.name (see scripts/r1_grid.py's expand_grid) to a fixed color
    family. Order of checks matters: 'pcapq...' (PCA-then-PQ stacks) must be tested
    before the plain 'pca...' prefix, since it also starts with 'pca'."""
    if method == "full":
        return "full"
    if method in BASELINE_METHODS:
        return "baseline"
    if method.startswith("pcapq") or method.startswith("pq"):
        return "pq"
    if method.startswith("pca"):
        return "pca"
    if method.startswith("bin"):  # bin, binsym, bin-pcaN, binsym-pcaN
        return "binary"
    if method.startswith("pool"):
        return "pool"
    if method.startswith("stack"):
        return "stack"
    if method.startswith("fde"):
        return "fde"
    return "other"


def _run_dict_from_parquet(path: Path) -> dict[str, dict[str, float]]:
    """query_uid -> doc_id -> score, from a run.parquet written by offline.write_run."""
    df = pd.read_parquet(path)
    run: dict[str, dict[str, float]] = {}
    for row in df.itertuples(index=False):
        run.setdefault(row.query_uid, {})[row.doc_id] = float(row.score)
    # Deterministic tie-break among duplicate pages (bench.eval.ties; audit F1).
    from bench.eval.ties import deterministic_run
    return deterministic_run(run)


# The corpora this study releases results on. Everything else that may sit in a run tree --
# in particular the in-domain corpus withdrawn from the release, and the fit-transfer runs that
# score a PUBLIC corpus with a basis fitted on it -- is excluded here.
#
# This is an ALLOWLIST rather than a blocklist on purpose. The run tree on the compute host
# still holds 184 rows tied to the withdrawn corpus (146 of them scored on it, 38 public runs
# carrying its fit tag), and the committed ledger was filtered of them by hand. A blocklist has
# to be told each new name; an allowlist cannot silently admit one, and regenerating the ledger
# on that host without either would quietly put the withdrawn corpus back into every count the
# paper makes.
RELEASED_DATASETS = ("vidore_v3", "mmdocir", "realmmrag_slides", "beir_nq", "beir_nfcorpus", "r1_distractors")


# Side probes: real runs on released data that are deliberately NOT part of the counted grid.
# The budget-matched pooling probes (pool2 on ColNomic, pool8 on ColEmbed) hold each encoder's
# index to the 64-vectors-per-page budget an external paper reports as near-lossless. They
# answer a reviewer, not a research question, and folding them in would move bite counts that
# are themselves claims in the paper's prose. They live in runs/r1_cert/external_baseline.json.
#
# Their run dirs sit in the run tree and carry released datasets and fit tags, so the release
# allowlist admits them and only this list keeps them out. Listed explicitly rather than
# inferred: a probe entering the counted grid should be somebody's decision, not a side effect
# of a naming rule. Excluded probes are reported like every other exclusion.
PROBE_METHODS = frozenset({"pool2", "pool8", "pool3"})

# A fit tag always names the corpus its basis was fitted on:
#   vidore19000s0-colnomic, mmdocir-colpali, beir_nq-text, vidore_v3-spectail
# A tag SUFFIX does not. It labels whichever axis a variant run varies, and only the
# fit-transfer form names a corpus at all:
#   ft-mmdocir, ft-vid500   -> a corpus, and the one that must be checked
#   fs1r0, fs16r0, fs1domphysics -> fit SIZE and fit DOMAIN
#   lfrench, lgermanfs1r2        -> query LANGUAGE
#   xfit-cn, xfit-cq             -> a cross-model fit; names a MODEL
# Reading a corpus out of the others is how a first version of this filter dropped 130
# committed rows -- turning "fs1r0" into the corpus "fs" and refusing it. Dropping a real row
# is the worse direction of this filter's two possible errors, because the rows it silently
# removes are the evidence for claims the paper makes.
RELEASED_TAG_TOKENS = ("vidore", "vid", "mmdocir", "mmd", "slides", "realmmrag", "beir", "r1", "nemoret")

# Suffix prefixes that make a corpus claim. Anything else varies some other axis and is
# passed through untouched.
CORPUS_CLAIMING_SUFFIX = "ft-"


def _corpus_token(tag: str) -> str:
    """The corpus a fit tag names, lowercased; '' when the tag names no corpus.

    Stops at the first digit or separator, which is what turns vidore19000s0-colnomic into
    'vidore' and beir_nq-text into 'beir'.
    """
    tag = str(tag or "").strip().lower()
    if not tag:
        return ""
    out = []
    for ch in tag:
        if ch.isdigit() or ch in "-_":
            break
        out.append(ch)
    return "".join(out)


def _release_reason(meta: dict, allow) -> str | None:
    """None when the run belongs to the released study; otherwise why it does not.

    A run qualifies only if it is scored on a released corpus AND fitted on one: a public
    corpus scored with a basis fitted on the withdrawn corpus is still that corpus's result.
    An unrecognised CORPUS is excluded and named -- an allowlist that fails open is a
    blocklist with extra steps -- but an unrecognised suffix axis is not a corpus claim and
    is not treated as one.
    """
    if meta.get("method") in PROBE_METHODS:
        return f"method {meta.get('method')!r} is a side probe, not part of the counted grid"
    ds = meta.get("dataset")
    if ds not in allow:
        return f"dataset {ds!r} is not in the released set"
    token = _corpus_token(meta.get("fit_tag"))
    if token and token not in RELEASED_TAG_TOKENS:
        return f"fit_tag={meta.get('fit_tag')!r} names corpus token {token!r}"
    suffix = str(meta.get("tag_suffix") or "").strip().lower()
    if suffix.startswith(CORPUS_CLAIMING_SUFFIX):
        token = _corpus_token(suffix[len(CORPUS_CLAIMING_SUFFIX):])
        if token and token not in RELEASED_TAG_TOKENS:
            return f"tag_suffix={meta.get('tag_suffix')!r} names corpus token {token!r}"
    return None


def collect_runs(runs_dir, allow_datasets=None) -> pd.DataFrame:
    """Scan `<runs_dir>/*_r1_*` for completed run dirs (meta.json present -- write_run
    writes it last, so a partial dir from a crash is silently skipped) and compute
    nDCG@10 / recall@10 / MRR@10 from each run.parquet + qrels.json via ranx.

    Returns one row per run dir with columns: run_dir (internal join key, dropped
    before the final CSV), model, dataset, point, seed, method, fit_tag, tag_suffix,
    bytes_page, ndcg10, recall10, mrr10.

    `fit_tag` (which corpus/model the PCA/PQ basis was fit on) and `tag_suffix` (the
    cross-fit / sample-size / cross-model variant label, empty for the native run) are
    carried straight from `meta.json` so that rows sharing a
    `(model, dataset, point, method)` key -- e.g. the five ColEmbed SÚJB `pcapq256m64`
    fits spanning 0.83-0.84 -- stay machine-distinguishable and the report's "native
    fit" cell is selectable (`tag_suffix` empty/NaN) rather than collapsing to a mean.
    """
    from ranx import Qrels, Run, evaluate

    runs_dir = Path(runs_dir)
    allow = tuple(allow_datasets or RELEASED_DATASETS)
    rows, excluded = [], []
    for d in sorted(runs_dir.glob(RUN_GLOB)):
        if not d.is_dir() or not (d / "meta.json").exists():
            continue
        run_pq, qrels_json = d / "run.parquet", d / "qrels.json"
        if not (run_pq.exists() and qrels_json.exists()):
            continue
        meta = json.loads((d / "meta.json").read_text())
        why = _release_reason(meta, allow)
        if why is not None:
            excluded.append((d.name, why))
            continue
        run_dict = _run_dict_from_parquet(run_pq)
        qrels_dict = json.loads(qrels_json.read_text())
        q = {k: v for k, v in qrels_dict.items() if k in run_dict}
        if not q:
            continue
        r = {k: run_dict[k] for k in q}
        scores = evaluate(Qrels(q), Run(r), ["ndcg@10", "recall@10", "mrr@10"], make_comparable=True)
        rows.append({
            "run_dir": d.name,
            "model": meta.get("model"),
            "dataset": meta.get("dataset"),
            "point": str(meta.get("point")),
            "seed": meta.get("seed"),
            "method": meta.get("method"),
            "fit_tag": meta.get("fit_tag"),
            "tag_suffix": meta.get("tag_suffix"),
            "bytes_page": meta.get("bytes_per_page"),
            "ndcg10": float(scores["ndcg@10"]),
            "recall10": float(scores["recall@10"]),
            "mrr10": float(scores["mrr@10"]),
        })
    if excluded:
        # Never silent. An exclusion that prints nothing is indistinguishable from a run that
        # was never made, and this filter exists precisely because a silent one already
        # happened once -- by hand, leaving no record in the script that produced the ledger.
        by_reason = {}
        for name, why in excluded:
            by_reason.setdefault(why, []).append(name)
        print(f"[frontier] excluded {len(excluded)} run dir(s) as outside the released study:")
        for why, names in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
            print(f"    {len(names):4d}  {why}   e.g. {names[0]}")
    cols = ["run_dir", "model", "dataset", "point", "seed", "method",
            "fit_tag", "tag_suffix", "bytes_page", "ndcg10", "recall10", "mrr10"]
    return pd.DataFrame(rows, columns=cols)


# Two scripts label the SAME corpus differently: r1_grid writes point "all" for the full
# 19,252-page ViDoRe index, r1_spectral writes "wide19k" for the identical pages and the
# identical 2,419 queries, so a wide19k family holds methods but no `full`. The map is applied
# in BOTH directions: ColNomic's `full` sits at "all" while ColQwen's sits at "wide19k".
POINT_ALIAS = {"wide19k": "all"}


def find_reference_run(df, model, dataset, point, seed, tag):
    """The reference `full` run for a family, widening the search only in ways that stay valid.

    Three lookups, in order, and the order matters. Same (point, tag) is the only exact
    match. POINT_ALIAS covers the two labels that name the same 19,252 pages: r1_grid writes
    "all", r1_spectral writes "wide19k", and the alias is bidirectional because ColNomic's
    `full` sits at "all" while ColQwen's sits at "wide19k". Finally, a fit-dependent ablation
    (ft-* foreign fits, fs* fit-size draws) has no `full` of its own and never will: `full`
    applies no basis, so it is fit-independent by construction and the untagged `full` at the
    same point IS its reference. Without that last step 177 rows across ~136 families -- the
    one-page-fit and foreign-fit evidence -- end with a NaN deficit and no verdict.

    Language variants are the exception that makes the fallback safe rather than sloppy: they
    change the query set, and they already re-run their own `full`, so the exact match fires
    first and the fallback is never reached for them.
    """
    base = df[(df["model"] == model) & (df["dataset"] == dataset)
              & (df["seed"] == seed) & (df["method"] == "full")]
    has_tag = "tag_suffix" in df.columns
    points = [point]
    if point in POINT_ALIAS:
        points.append(POINT_ALIAS[point])
    points += [p for p, a in POINT_ALIAS.items() if a == point]
    for pt in points:
        cand = base[base["point"] == pt]
        if has_tag:
            cand = cand[cand["tag_suffix"] == tag]
        if not cand.empty:
            return cand
    if has_tag and tag:                      # fit-dependent ablation -> fit-free reference
        # A language tag changes the QUERY SET, so its reference is the `full` run of that
        # language, never the untagged English one. "lfrenchfs1r0" (a fit-size draw on the
        # French queries) used to fall through to the English full run, zero-fill the
        # non-overlapping uids and record mean_diff = the English mean (audit F2, 25 rows).
        lang = _language_prefix(tag)
        ref_tag = lang if lang else ""
        for pt in points:
            cand = base[(base["point"] == pt) & (base["tag_suffix"] == ref_tag)]
            if not cand.empty:
                return cand
    return base.iloc[0:0]


_LANGS = ("english", "french", "german", "italian", "portuguese", "spanish")


def _language_prefix(tag: str) -> str:
    """'lfrenchfs1r0' -> 'lfrench'; '' for tags that do not vary the query language."""
    for lang in _LANGS:
        if tag.startswith(f"l{lang}"):
            return f"l{lang}"
    return ""


def mark_significance(
    df: pd.DataFrame, runs_dir, alpha: float = 0.05, n_permutations: int = 10_000
) -> pd.DataFrame:
    """Add BOTH knee criteria per (model, dataset, point, seed) family, plus an MDE.

    `sig_below_full` (legacy, kept for continuity): True iff that row's run is
    significantly BELOW the family's `method == "full"` run -- a two-sided Fisher
    randomization superiority test read as a degradation flag, Holm-corrected across the
    WHOLE family at once (via `bench.mvcomp.knee.fisher_knee`). This is the criterion the
    reviewer objected to (failure-to-reject used as equivalence); we still report it so
    the two knees can be compared, but it is no longer the primary basis for the
    knee-vs-scale figure.

    `noninferior` (primary, review-driven): True iff that row's run passes a PAIRED
    ONE-SIDED NON-INFERIORITY test against `full` at margin=0.01 nDCG@10 (positive
    evidence that the method's deficit is smaller than the margin; see
    `bench.mvcomp.knee.noninferiority`). Holm correction is deliberately NOT applied to
    this column: non-inferiority is a per-method DEPLOYMENT decision ("is *this* method
    safe to ship?"), not one hypothesis in a family being screened for any effect, so
    each method is tested at its own alpha rather than sharing a family-wise budget that
    would make certification harder simply because more methods were evaluated. (The
    superiority screen `sig_below_full` keeps Holm, because there the family IS the unit
    of inference.) `mean_diff` (full - method mean nDCG@10) and `mde` (the paired MDE
    from `summarize_power`, so every non-inferior/inconclusive call carries the effect
    size it was powered to detect) are stored alongside.

    Families with no `full` row, or nothing else to compare, get the safe defaults
    (sig_below_full/noninferior False, mean_diff/mde NaN) for every row AND a warning
    naming the family -- a silently-empty comparison would otherwise be
    indistinguishable from a genuine "all n.s.", a real degradation mode when a run dir
    is missing/corrupt. Requires the `run_dir` column from `collect_runs`.
    """
    runs_dir = Path(runs_dir)
    df = df.copy()
    df["sig_below_full"] = False
    df["noninferior"] = False
    df["mean_diff"] = np.nan
    df["mde"] = np.nan

    # tag_suffix MUST be part of the grouping key. Without it, a family mixes runs that are not
    # comparable -- language variants, foreign-fit ablations, fit-size variants all share
    # (model, dataset, point, seed) and differ only by tag_suffix. The observed corruption: 75
    # ColNomic vidore_v3/wide19k rows -- six methods (eq1, eq2, eq3, rq2, rq3, xb2) across all 13
    # tag_suffix variants, so every fit-size and language ablation of them, not just the six
    # native-fit rows -- each received mean_diff = 0.5861, the nDCG of the FRENCH-query full run,
    # because that run landed in the same group and was picked as the reference. Silent, and it
    # inverts certification.
    # Two scripts label the SAME corpus differently: r1_grid writes point "all" for the full
    # 19,252-page ViDoRe index, r1_spectral writes "wide19k" for the identical pages and the
    # identical 2,419 queries. So a wide19k family contains methods but no `full`, and without
    # an alias every eq/rq/xb row there is left uncomparable -- a false negative, since the
    # certification battery pairs exactly these against the "all" full run and certifies eq-2
    # and eq-3 at the permutation floor. Resolve the reference across the alias rather than
    # dropping the family.
    group_keys = ["model", "dataset", "point", "seed"]
    if "tag_suffix" in df.columns:
        # Normalise before grouping, and group with dropna=False. `collect_runs` takes tag_suffix
        # from run metadata with .get(), so a run dir lacking the key yields None -- and pandas
        # groupby drops any group whose key contains NaN by default. That would delete whole
        # families silently AND suppress the "no 'full' run" warning below, since the family
        # never forms: the same shape of failure as the corruption this key was added to fix.
        # Measured on the 1,822-row ledger: 24 rows were being dropped, all of them the dense and
        # dense_rerank baselines, whose producers (r1_dense_ladder, r1_dense_wide,
        # r1_rerank_ladder) build meta without a tag_suffix key at all.
        df["tag_suffix"] = df["tag_suffix"].fillna("").astype(str)
        group_keys.append("tag_suffix")

    for key, group in df.groupby(group_keys, sort=False, dropna=False):
        full_rows = group[group["method"] == "full"]
        others = group[group["method"] != "full"]
        if full_rows.empty:
            full_rows = find_reference_run(df, key[0], key[1], key[2], key[3],
                                           key[4] if len(key) > 4 else "")
        if full_rows.empty or others.empty:
            model, dataset, point, seed = key[0], key[1], key[2], key[3]
            reason = "no 'full' run" if full_rows.empty else "no non-'full' methods to compare"
            print(
                f"[warn] mark_significance: family (model={model}, dataset={dataset}, "
                f"point={point}, seed={seed}) has {reason} -- sig_below_full/noninferior "
                "left False for every row in this family"
            )
            continue
        full_dir = runs_dir / full_rows.iloc[0]["run_dir"]
        full_run_dict = _run_dict_from_parquet(full_dir / "run.parquet")
        qrels_dict = json.loads((full_dir / "qrels.json").read_text())
        method_run_dicts = [
            _run_dict_from_parquet(runs_dir / rd / "run.parquet") for rd in others["run_dir"]
        ]
        # legacy Holm-corrected "significantly below full" screen
        flags = fisher_knee(
            qrels_dict, full_run_dict, method_run_dicts, alpha=alpha, n_permutations=n_permutations
        )
        df.loc[others.index, "sig_below_full"] = flags

        # primary per-method non-inferiority + MDE (no Holm; see docstring)
        full_pq = per_query_ndcg(qrels_dict, full_run_dict)
        for idx, run_dict in zip(others.index, method_run_dicts):
            method_pq = per_query_ndcg(qrels_dict, run_dict)
            ni = noninferiority(
                full_pq, method_pq, margin=NONINF_MARGIN, n_permutations=n_permutations
            )
            df.loc[idx, "noninferior"] = ni["noninferior"]
            df.loc[idx, "mean_diff"] = ni["mean_diff"]
            df.loc[idx, "mde"] = summarize_power(full_pq, method_pq)["mde"]
    return df


def load_latency(latency_dir) -> pd.DataFrame:
    """Read every `<latency_dir>/*.json` (schema in this module's docstring) into one
    long DataFrame with columns model, dataset, point, seed, method, device,
    median_ms, p95_ms. Missing dir / no files -> empty DataFrame (caller treats that
    as "no latency data")."""
    latency_dir = Path(latency_dir)
    cols = ["model", "dataset", "point", "seed", "method", "device", "median_ms", "p95_ms"]
    if not latency_dir.is_dir():
        return pd.DataFrame(columns=cols)
    records = []
    for f in sorted(latency_dir.glob("*.json")):
        records.extend(json.loads(f.read_text()))
    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame.from_records(records)
    df["point"] = df["point"].astype(str)
    return df


def join_latency(df: pd.DataFrame, latency_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join median_ms onto df, pivoted by device into median_ms_gpu/median_ms_cpu
    columns. `df` is unchanged (both columns are all-NaN) if latency_df is empty. If
    multiple latency records share the same (model, dataset, point, seed, method,
    device) key -- e.g. overlapping JSON files -- the last one (by sorted filename,
    see load_latency) wins rather than fanning the merge out into duplicate rows."""
    df = df.copy()
    key = ["model", "dataset", "point", "seed", "method"]
    for device, col in (("gpu", "median_ms_gpu"), ("cpu", "median_ms_cpu")):
        if latency_df.empty:
            df[col] = np.nan
            continue
        sub = latency_df[latency_df["device"] == device][key + ["median_ms"]]
        sub = sub.drop_duplicates(subset=key, keep="last").rename(columns={"median_ms": col})
        df = df.merge(sub, on=key, how="left")
    return df


def pareto_front(
    df: pd.DataFrame,
    x_col: str = "bytes_page",
    y_col: str = "ndcg10",
    group_cols: tuple = ("model", "dataset", "point"),
) -> pd.DataFrame:
    """Rows minimizing `x_col` while maximizing `y_col`, computed independently within
    each `group_cols` group (pass `group_cols=()` to treat `df` as a single group).
    A row is on the front unless some other row in its group has x <= its x AND
    y >= its y with at least one strict inequality (i.e. it is dominated)."""
    df = df.dropna(subset=[x_col, y_col])
    if df.empty:
        return df
    groups = df.groupby(list(group_cols), sort=False) if group_cols else [(None, df)]
    kept = []
    for _, g in groups:
        pts = g[[x_col, y_col]].to_numpy()
        dominated = np.zeros(len(g), dtype=bool)
        for i in range(len(g)):
            better_or_eq = (pts[:, 0] <= pts[i, 0]) & (pts[:, 1] >= pts[i, 1])
            strictly_better = (pts[:, 0] < pts[i, 0]) | (pts[:, 1] > pts[i, 1])
            dominated[i] = bool(np.any(better_or_eq & strictly_better))
        kept.append(g[~dominated])
    out = pd.concat(kept, ignore_index=True) if kept else df.iloc[0:0]
    sort_cols = list(group_cols) + [x_col]
    return out.sort_values(sort_cols).reset_index(drop=True)


# --------------------------------------------------------------------------- figures

def _facet_key(row) -> tuple:
    try:
        point_num = int(row["point"])
    except (TypeError, ValueError):
        point_num = float("inf")
    return (str(row["model"]), str(row["dataset"]), point_num, str(row["point"]))


def _style_axes(ax) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, which="major", axis="both", color=GRIDLINE, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _plot_one_facet(ax, sub: pd.DataFrame, x_col: str) -> None:
    """One facet page: scatter of all non-baseline methods colored by family (filled =
    n.s. vs full, hollow = significantly below full) + Pareto-front line; dense /
    dense_rerank rows (if any) drawn as horizontal reference lines instead."""
    points = sub[~sub["method"].isin(BASELINE_METHODS)].dropna(subset=[x_col, "ndcg10"])
    baselines = sub[sub["method"].isin(BASELINE_METHODS)]

    seen_families = []
    for _, r in points.iterrows():
        fam = method_family(r["method"])
        color = FAMILY_COLORS.get(fam, OTHER_COLOR)
        hollow = bool(r.get("sig_below_full", False))
        ax.scatter(
            [r[x_col]], [r["ndcg10"]],
            s=46 if fam != "full" else 70,
            marker="*" if fam == "full" else "o",
            facecolors="none" if hollow else color,
            edgecolors=color,
            linewidths=1.4,
            zorder=3,
            label=fam if fam not in seen_families else None,
        )
        if fam not in seen_families:
            seen_families.append(fam)

    front = pareto_front(points, x_col=x_col, y_col="ndcg10", group_cols=())
    if len(front) >= 2:
        ax.plot(front[x_col], front["ndcg10"], color=INK, linewidth=1.2,
                 linestyle="--", zorder=2, label="Pareto front")

    for _, r in baselines.iterrows():
        ax.axhline(r["ndcg10"], color=FAMILY_COLORS["baseline"], linewidth=1.4,
                    linestyle="-.", zorder=2, label=r["method"])

    if points.empty and baselines.empty:
        return
    ax.set_xscale("log")
    _style_axes(ax)
    ax.set_ylabel("nDCG@10", color=INK, fontsize=9)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))  # de-dup repeated family labels
    ax.legend(by_label.values(), by_label.keys(), fontsize=7, frameon=False, loc="lower right")


def plot_frontier(df: pd.DataFrame, x_col: str, xlabel: str, out_path: Path) -> bool:
    """One PDF page per (model, dataset, point) facet. Returns False (no file written,
    printed note) if no row has a usable value in x_col."""
    from matplotlib.backends.backend_pdf import PdfPages

    usable = df.dropna(subset=[x_col, "ndcg10"])
    usable = usable[usable[x_col] > 0]
    if usable.empty:
        print(f"[skip] {out_path.name}: no rows with usable '{x_col}' data")
        return False

    facets = sorted({_facet_key(r) for _, r in usable.iterrows()}, key=lambda k: (k[0], k[1], k[2]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        for model, dataset, _, point in facets:
            sub = df[(df["model"] == model) & (df["dataset"] == dataset) & (df["point"] == point)]
            fig, ax = plt.subplots(figsize=(5.5, 4))
            _plot_one_facet(ax, sub, x_col)
            ax.set_xlabel(xlabel, color=INK, fontsize=9)
            ax.set_title(f"{model} · {dataset} · point={point}", color=INK, fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"[ok] {out_path} ({len(facets)} facet page(s))")
    return True


def _model_dataset_colors(pairs) -> dict:
    palette = list(FAMILY_COLORS.values())
    return {p: palette[i % len(palette)] for i, p in enumerate(sorted(pairs))}


def plot_knee_vs_scale(df: pd.DataFrame, out_path: Path) -> bool:
    """x = point size (log2 scale), y = max compression ratio (full_bytes_page /
    method_bytes_page) at the knee, one line per (model, dataset) pair, max'd over seeds.
    Non-numeric points ("all") excluded.

    The knee is the LARGEST compression that is still certified NON-INFERIOR to full
    (positive evidence of safety, `noninferior == True`) -- this is the review-driven
    criterion. If the `noninferior` column is absent (older CSV / df without
    `mark_significance`'s new columns), it falls back to the legacy criterion (methods
    not significantly below full, `sig_below_full == False`) with a printed note, so old
    frontier CSVs still render."""
    use_noninf = "noninferior" in df.columns
    if use_noninf:
        keeper_mask = df["noninferior"].astype(bool)
        ylabel = "max compression ratio, non-inferior to full"
    else:
        print("[note] r1_knee_vs_scale: 'noninferior' column missing -- "
              "falling back to legacy 'not sig_below_full' knee criterion")
        keeper_mask = ~df["sig_below_full"].astype(bool)
        ylabel = "max compression ratio, n.s. vs full"
    df = df.assign(_keeper=keeper_mask)

    rows = []
    skipped_non_numeric = set()
    for (model, dataset, point, seed), g in df.groupby(["model", "dataset", "point", "seed"], sort=False):
        try:
            point_n = int(point)
        except (TypeError, ValueError):
            skipped_non_numeric.add(str(point))
            continue
        full = g[g["method"] == "full"]
        if full.empty:
            print(
                f"[warn] plot_knee_vs_scale: family (model={model}, dataset={dataset}, "
                f"point={point}, seed={seed}) has no 'full' run -- excluded from the envelope"
            )
            continue
        if pd.isna(full.iloc[0]["bytes_page"]) or full.iloc[0]["bytes_page"] <= 0:
            continue
        full_bytes = float(full.iloc[0]["bytes_page"])
        keepers = g[(g["method"] != "full") & g["_keeper"]]
        keepers = keepers.dropna(subset=["bytes_page"])
        keepers = keepers[keepers["bytes_page"] > 0]
        if keepers.empty:
            continue
        ratio = float((full_bytes / keepers["bytes_page"]).max())
        rows.append({"model": model, "dataset": dataset, "point": point_n, "seed": seed, "ratio": ratio})

    if skipped_non_numeric:
        print(f"[note] r1_knee_vs_scale: excluded non-numeric point(s) {sorted(skipped_non_numeric)}")
    if not rows:
        print(f"[skip] {out_path.name}: no (family, point) had a non-degraded compressed method")
        return False

    ratios = pd.DataFrame(rows)
    envelope = ratios.groupby(["model", "dataset", "point"], as_index=False)["ratio"].max()
    colors = _model_dataset_colors({(r["model"], r["dataset"]) for _, r in envelope.iterrows()})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for (model, dataset), grp in envelope.groupby(["model", "dataset"], sort=True):
        grp = grp.sort_values("point")
        ax.plot(grp["point"], grp["ratio"], marker="o", markersize=6, linewidth=1.6,
                 color=colors[(model, dataset)], label=f"{model} · {dataset}", zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    _style_axes(ax)
    ax.set_xlabel("corpus points (pages, log₂)", color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.set_title("Knee vs. corpus scale", color=INK, fontsize=11)
    ax.legend(fontsize=7, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[ok] {out_path}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(paths.RUNS_DIR))
    ap.add_argument("--latency-dir", default=None, help="default: <runs-dir>/r1_latency")
    ap.add_argument("--out-csv", default=None, help="default: <runs-dir>/r1_frontier.csv")
    ap.add_argument("--figs-dir", default=None, help="default: <runs-dir>/figs")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument(
        "--n-permutations", type=int, default=10_000,
        help="Fisher randomization permutations per pairwise comparison (pre-registered "
             "default; see bench.mvcomp.knee.fisher_knee)",
    )
    a = ap.parse_args()

    runs_dir = Path(a.runs_dir)
    latency_dir = Path(a.latency_dir) if a.latency_dir else runs_dir / "r1_latency"
    out_csv = Path(a.out_csv) if a.out_csv else runs_dir / "r1_frontier.csv"
    figs_dir = Path(a.figs_dir) if a.figs_dir else runs_dir / "figs"

    df = collect_runs(runs_dir)
    if df.empty:
        print(f"no '{RUN_GLOB}' run dirs with meta.json found under {runs_dir}; nothing to do")
        return

    df = mark_significance(df, runs_dir, alpha=a.alpha, n_permutations=a.n_permutations)
    latency_df = load_latency(latency_dir)
    if latency_df.empty:
        print(f"[note] no latency JSONs under {latency_dir}; median_ms_gpu/median_ms_cpu will be empty")
    df = join_latency(df, latency_df)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df[CSV_COLUMNS].to_csv(out_csv, index=False)
    print(f"wrote {len(df)} row(s) -> {out_csv}")

    plot_frontier(df, "bytes_page", "bytes / page (log scale)", figs_dir / "r1_frontier_bytes.pdf")
    plot_frontier(df, "median_ms_cpu", "median query latency, CPU (ms, log scale)",
                  figs_dir / "r1_frontier_latency.pdf")
    plot_knee_vs_scale(df, figs_dir / "r1_knee_vs_scale.pdf")


if __name__ == "__main__":
    main()
