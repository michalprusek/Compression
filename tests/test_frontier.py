import json

import numpy as np
import pandas as pd

from bench.mvcomp.offline import write_run
from scripts.r1_frontier import (
    CSV_COLUMNS,
    collect_runs,
    join_latency,
    load_latency,
    mark_significance,
    pareto_front,
    plot_frontier,
    plot_knee_vs_scale,
)
from tests.test_knee import degraded_method_run, perturbed_method_run, synthetic_qrels_and_full_run


def _write_family_run(runs_dir, ts, model, dataset, point, seed, method, run_dict, qrels_dict, bytes_page):
    """Build a run.parquet/qrels.json/meta.json dir via the real write_run helper (the
    same one scripts/r1_grid.py uses), from a query_uid -> doc_id -> score dict. All
    methods in a family share the same doc-id universe here (conftest's
    degraded/perturbed helpers only change scores, not doc ids), so one global
    doc_ids list built from `run_dict` covers ranking positions for every query."""
    query_uids = list(run_dict.keys())
    doc_ids: list = []
    doc_pos: dict = {}
    for q in query_uids:
        for d in run_dict[q]:
            if d not in doc_pos:
                doc_pos[d] = len(doc_ids)
                doc_ids.append(d)
    n = len(next(iter(run_dict.values())))
    scores = np.zeros((len(query_uids), n))
    idx = np.zeros((len(query_uids), n), dtype=np.int64)
    for qi, q in enumerate(query_uids):
        docs = list(run_dict[q].keys())
        vals = np.array([run_dict[q][d] for d in docs])
        order = np.argsort(-vals)
        for rank, o in enumerate(order):
            idx[qi, rank] = doc_pos[docs[o]]
            scores[qi, rank] = vals[o]
    run_name = f"{ts}_{model}_{dataset}_image_r1_{point}_{seed}_{method}"
    meta = {
        "method": method, "point": point, "seed": seed,
        "model": model, "dataset": dataset, "bytes_per_page": bytes_page,
    }
    return write_run(runs_dir, run_name, query_uids, doc_ids, scores, idx, qrels_dict, meta)


def _build_family(tmp_path):
    """One (model, dataset, point, seed) family with 3 run dirs: full, a clearly
    degraded method, and a tiny (non-systematic) perturbation of full -- mirrors
    test_knee.py's synthetic setup but written through actual run dirs on disk."""
    qrels, full_run = synthetic_qrels_and_full_run()
    method_a = degraded_method_run(full_run, seed=2)
    method_b = perturbed_method_run(full_run, seed=3)

    ts = "20260710-000000"
    kw = dict(runs_dir=tmp_path, ts=ts, model="modelA", dataset="dsA", point="500", seed="s0")
    _write_family_run(**kw, method="full", run_dict=full_run, qrels_dict=qrels, bytes_page=1000.0)
    _write_family_run(**kw, method="degraded", run_dict=method_a, qrels_dict=qrels, bytes_page=50.0)
    _write_family_run(**kw, method="close", run_dict=method_b, qrels_dict=qrels, bytes_page=900.0)
    return qrels, full_run


def test_collect_runs_produces_expected_columns_and_metrics(tmp_path):
    _build_family(tmp_path)
    df = collect_runs(tmp_path)

    # collect_runs produces the base metric columns; significance columns
    # (sig_below_full, noninferior, mean_diff, mde) are added later by mark_significance
    # and latency columns by join_latency, so they are excluded here.
    required = set(CSV_COLUMNS) - {
        "sig_below_full", "noninferior", "mean_diff", "mde",
        "median_ms_gpu", "median_ms_cpu",
    }
    assert required <= set(df.columns)
    assert set(df["method"]) == {"full", "degraded", "close"}
    assert (df["model"] == "modelA").all()
    assert (df["dataset"] == "dsA").all()
    assert (df["point"] == "500").all()
    assert (df["seed"] == "s0").all()

    by_method = df.set_index("method")
    assert by_method.loc["full", "bytes_page"] == 1000.0
    assert by_method.loc["full", "ndcg10"] > by_method.loc["degraded", "ndcg10"]


def test_mark_significance_flags_degraded_true_and_close_false(tmp_path):
    _build_family(tmp_path)
    df = collect_runs(tmp_path)
    df = mark_significance(df, tmp_path)

    flags = df.set_index("method")["sig_below_full"]
    assert flags["full"] is False or flags["full"] == False  # noqa: E712 (numpy bool)
    assert flags["degraded"] == True  # noqa: E712
    assert flags["close"] == False  # noqa: E712

    # review-driven columns: the close (lossy-but-parity) method is certified
    # non-inferior; the degraded method is not; every compared row carries an MDE.
    by_method = df.set_index("method")
    assert by_method.loc["close", "noninferior"] == True  # noqa: E712
    assert by_method.loc["degraded", "noninferior"] == False  # noqa: E712
    assert by_method.loc["degraded", "mean_diff"] > by_method.loc["close", "mean_diff"]
    assert by_method.loc["close", "mde"] > 0
    assert by_method.loc["degraded", "mde"] > 0


def test_pareto_front_drops_dominated_points():
    df = pd.DataFrame({
        "model": ["m"] * 4, "dataset": ["d"] * 4, "point": ["500"] * 4,
        "bytes_page": [1000, 500, 500, 100],
        "ndcg10": [0.9, 0.9, 0.5, 0.3],
    })
    front = pareto_front(df)
    assert set(zip(front["bytes_page"], front["ndcg10"])) == {(500, 0.9), (100, 0.3)}


def test_load_latency_missing_dir_returns_empty(tmp_path):
    df = load_latency(tmp_path / "nope")
    assert df.empty


def test_load_and_join_latency(tmp_path):
    lat_dir = tmp_path / "r1_latency"
    lat_dir.mkdir()
    records = [
        {"model": "modelA", "dataset": "dsA", "point": "500", "seed": "s0", "method": "full",
         "device": "cpu", "median_ms": 12.3, "p95_ms": 20.0},
        {"model": "modelA", "dataset": "dsA", "point": "500", "seed": "s0", "method": "full",
         "device": "gpu", "median_ms": 1.1, "p95_ms": 2.0},
    ]
    (lat_dir / "batch0.json").write_text(json.dumps(records))

    latency_df = load_latency(lat_dir)
    assert set(latency_df["device"]) == {"cpu", "gpu"}

    df = pd.DataFrame({"model": ["modelA"], "dataset": ["dsA"], "point": ["500"],
                        "seed": ["s0"], "method": ["full"]})
    joined = join_latency(df, latency_df)
    assert joined["median_ms_cpu"].iloc[0] == 12.3
    assert joined["median_ms_gpu"].iloc[0] == 1.1


def test_join_latency_all_nan_when_no_latency_data():
    df = pd.DataFrame({"model": ["modelA"], "dataset": ["dsA"], "point": ["500"],
                        "seed": ["s0"], "method": ["full"]})
    joined = join_latency(df, load_latency("/does/not/exist"))
    assert joined["median_ms_cpu"].isna().all()
    assert joined["median_ms_gpu"].isna().all()


def test_figures_smoke(tmp_path):
    """End-to-end: collect -> significance -> (empty) latency join -> figures. Bytes
    figure and knee-vs-scale figure must be written; the latency figure must be
    skipped gracefully (no latency JSONs supplied) without raising."""
    _build_family(tmp_path)
    df = collect_runs(tmp_path)
    df = mark_significance(df, tmp_path)
    df = join_latency(df, load_latency(tmp_path / "r1_latency"))  # no dir -> all-NaN

    figs_dir = tmp_path / "figs"
    assert plot_frontier(df, "bytes_page", "bytes / page", figs_dir / "bytes.pdf") is True
    assert (figs_dir / "bytes.pdf").exists()

    assert plot_frontier(df, "median_ms_cpu", "median ms", figs_dir / "latency.pdf") is False
    assert not (figs_dir / "latency.pdf").exists()

    assert plot_knee_vs_scale(df, figs_dir / "knee.pdf") is True
    assert (figs_dir / "knee.pdf").exists()
