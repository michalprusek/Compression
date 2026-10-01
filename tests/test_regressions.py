"""Regression tests for the four bugs that reached published artifacts.

Every test here corresponds to a defect that shipped, was found late, and produced a plausible
wrong number rather than an error. Each existed first as a paragraph of comment explaining the
invariant; a comment cannot fail a build.

All of these are pure-function tests: no GPU, no ranx, no data/index, milliseconds to run. That
matters, because the reason the previous coverage did not catch any of them is that reaching the
logic required the heavy path, so nobody wrote the assertion.

  1. mark_significance grouped families without tag_suffix, so language and ablation variants
     shared a family and the wrong `full` was chosen as the reference. 75 rows received a
     full-precision nDCG (0.5861) in their DEFICIT column. Found by an external reviewer.
  2. A `*<model>*` glob also matched -d128 and -fp16 sibling run dirs and the code took the
     newest, so one encoder's anchor silently became another's.
  3. A mis-ordered --cache-dir list scrambled a positional page index and reported nDCG 0.2355
     against a true 0.6354.
  4. Truncated caches were re-quantized per width, so at 2,048 only 51 of 255 int8 levels were
     used and that width's measured deficit INVERTED.
"""
import numpy as np
import pandas as pd
import pytest

from r1_cert_tests import noninferiority, per_query
from r1_ext_point import build_ext_indices
from r1_frontier import POINT_ALIAS, find_reference_run
from r1_make_trunc_cache import truncate_shard


# --------------------------------------------------------------------------- bug 1: family keys
def _ledger(rows):
    cols = ["model", "dataset", "point", "seed", "tag_suffix", "method"]
    return pd.DataFrame(rows, columns=cols)


def test_language_variant_full_is_never_the_reference_for_an_untagged_row():
    """The literal 0.5861 corruption: a French `full` served as reference for native-fit rows."""
    df = _ledger([
        ("m", "vidore_v3", "wide19k", "s0", "", "eq3"),
        ("m", "vidore_v3", "wide19k", "s0", "lfrench", "full"),
        ("m", "vidore_v3", "all", "s0", "", "full"),
    ])
    ref = find_reference_run(df, "m", "vidore_v3", "wide19k", "s0", "")
    assert len(ref) == 1
    assert ref.iloc[0]["tag_suffix"] == "", "picked a language variant as the reference"
    assert ref.iloc[0]["point"] == "all", "should resolve through POINT_ALIAS"


def test_point_alias_resolves_in_both_directions():
    """ColNomic's full sits at `all`, ColQwen's at `wide19k`; one direction is not enough."""
    fwd = _ledger([("cn", "vidore_v3", "wide19k", "s0", "", "eq3"),
                   ("cn", "vidore_v3", "all", "s0", "", "full")])
    assert find_reference_run(fwd, "cn", "vidore_v3", "wide19k", "s0", "").iloc[0]["point"] == "all"

    rev = _ledger([("cq", "vidore_v3", "all", "s0", "", "pca64"),
                   ("cq", "vidore_v3", "wide19k", "s0", "", "full")])
    got = find_reference_run(rev, "cq", "vidore_v3", "all", "s0", "")
    assert len(got) == 1 and got.iloc[0]["point"] == "wide19k", (
        "an `all`-labelled method with only a wide19k full got no reference")


def test_fit_dependent_ablation_falls_back_to_the_untagged_full():
    """ft-*/fs* rows have no `full` of their own and never will: `full` applies no basis."""
    df = _ledger([("m", "vidore_v3", "wide19k", "s0", "fs1r3", "eq3"),
                  ("m", "vidore_v3", "all", "s0", "", "full")])
    ref = find_reference_run(df, "m", "vidore_v3", "wide19k", "s0", "fs1r3")
    assert len(ref) == 1 and ref.iloc[0]["tag_suffix"] == ""


def test_exact_tag_match_wins_over_the_fallback():
    """A variant that DID re-run its own full must use it, not the untagged one."""
    df = _ledger([("m", "vidore_v3", "wide19k", "s0", "lgerman", "eq3"),
                  ("m", "vidore_v3", "wide19k", "s0", "lgerman", "full"),
                  ("m", "vidore_v3", "all", "s0", "", "full")])
    ref = find_reference_run(df, "m", "vidore_v3", "wide19k", "s0", "lgerman")
    assert ref.iloc[0]["tag_suffix"] == "lgerman"


def test_language_x_fitsize_variant_uses_its_language_full():
    """Audit F2: 'lfrenchfs1r0' fell back to the ENGLISH untagged full, zero-filled the
    non-overlapping uids and recorded mean_diff = the English mean (25 ledger rows)."""
    df = _ledger([("m", "vidore_v3", "wide19k", "s0", "lfrenchfs1r0", "eq3"),
                  ("m", "vidore_v3", "wide19k", "s0", "lfrench", "full"),
                  ("m", "vidore_v3", "all", "s0", "", "full")])
    ref = find_reference_run(df, "m", "vidore_v3", "wide19k", "s0", "lfrenchfs1r0")
    assert len(ref) == 1 and ref.iloc[0]["tag_suffix"] == "lfrench"


def test_language_variant_without_its_full_is_refused_not_given_english():
    df = _ledger([("m", "vidore_v3", "wide19k", "s0", "lspanishfs1r2", "eq3"),
                  ("m", "vidore_v3", "all", "s0", "", "full")])
    assert find_reference_run(df, "m", "vidore_v3", "wide19k", "s0", "lspanishfs1r2").empty


def test_none_tag_suffix_still_forms_a_family():
    """pandas groupby drops NaN keys by default, which deleted 24 dense-baseline rows AND
    suppressed the warning written to make that visible -- the family never formed."""
    keys = ["model", "dataset", "point", "seed", "tag_suffix"]
    df = _ledger([("m", "d", "p", "s0", None, "full"),
                  ("m", "d", "p", "s0", None, "dense")])
    dropped = sum(len(g) for _, g in df.groupby(keys, sort=False))
    assert dropped == 0, "sanity: default groupby is expected to drop the NaN-keyed family"

    df["tag_suffix"] = df["tag_suffix"].fillna("").astype(str)
    kept = sum(len(g) for _, g in df.groupby(keys, sort=False, dropna=False))
    assert kept == 2, "the fillna + dropna=False combination must keep the family reachable"


def test_alias_map_is_not_silently_empty():
    assert POINT_ALIAS, "an empty alias map would make every wide19k row uncomparable"


# ------------------------------------------------------------------ bug 2: ambiguous run globs
def test_ambiguous_glob_is_rejected_rather_than_resolved_by_recency(tmp_path, monkeypatch):
    """`*nemotron-colembed-v2-8b*` also matches -d128 and -fp16; hits[-1] picked the newest."""
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "runs"
    for name in ("20260715-081114_nemotron-colembed-v2-8b_vidore_v3_image_r1_all_s0_bin",
                 "20260728-103538_nemotron-colembed-v2-8b-fp16_vidore_v3_image_r1_all_s0_bin"):
        (runs / name).mkdir(parents=True)
    # Its own exception type, NOT AssertionError: `main` catches AssertionError to mean
    # "no such run" and skips, which used to swallow this guard and turn the one error it
    # exists to raise into a silent omission from the battery.
    from r1_cert_tests import AmbiguousRunPattern
    with pytest.raises(AmbiguousRunPattern, match="different configurations"):
        per_query("*nemotron-colembed-v2-8b*vidore_v3_image_r1_all_s0_bin")
    assert not issubclass(AmbiguousRunPattern, AssertionError)


def test_two_timestamps_of_one_config_are_not_ambiguous(tmp_path, monkeypatch):
    """Re-runs of one configuration are legitimate; taking the newest is intended."""
    monkeypatch.chdir(tmp_path)
    runs = tmp_path / "runs"
    for ts in ("20260715-081114", "20260728-103538"):
        (runs / f"{ts}_m_vidore_v3_image_r1_all_s0_bin").mkdir(parents=True)
    # gets past the ambiguity assert and fails later, on the missing parquet -- not on ambiguity
    with pytest.raises(Exception) as e:
        per_query("*_m_vidore_v3_image_r1_all_s0_bin")
    assert "different configurations" not in str(e.value)


# ----------------------------------------------------- degenerate pairings must not certify
def test_disjoint_query_sets_do_not_certify():
    """Empty intersection -> NaN mean -> p at the floor -> certified=True, from no evidence."""
    r = noninferiority({"qa": 0.5, "qb": 0.6}, {"qc": 0.1}, n_perm=1000)
    assert r["certified"] is False
    assert r["n"] == 0
    assert "refused" in r


def test_identical_runs_certify_and_a_large_deficit_does_not():
    """Direction sanity, both ways: pins the sign convention of the flip statistic."""
    rng = np.random.default_rng(0)
    full = {f"q{i}": 0.6 + rng.normal(0, 0.05) for i in range(200)}
    assert noninferiority(full, dict(full), n_perm=2000)["certified"] is True
    worse = {k: v - 0.05 for k, v in full.items()}
    assert noninferiority(full, worse, n_perm=2000)["certified"] is False


# ---------------------------------------------- bug 3 / dist_seed: positional cache alignment
def _corpora(n_vid=50, n_dist=40):
    vid = pd.DataFrame({"doc_id": [f"v{i}" for i in range(n_vid)]})
    dist = pd.DataFrame({"doc_id": [f"m{i}" for i in range(n_dist)]})
    return vid, dist


def test_dist_seed_zero_is_the_identity_permutation():
    """Every published extended point was produced at seed 0 and must reproduce exactly."""
    vid, dist = _corpora()
    docs = vid["doc_id"].tolist()[:30]
    for dc in (0, 10, 40):
        idx, ids = build_ext_indices(vid, docs, len(vid), dist, dist_count=dc, dist_seed=0)
        n = dc if dc else len(dist)
        assert ids[30:] == [f"dist/m{i}" for i in range(n)]
        assert idx[30:] == [len(vid) + i for i in range(n)]


@pytest.mark.parametrize("seed", [1, 2, 7])
def test_doc_ids_and_cache_rows_are_permuted_together(seed):
    """Stated as a property over the whole selection: a spot check on position 0 passes under
    several wrong implementations. Decoupling the two silently returns other pages' vectors."""
    vid, dist = _corpora()
    docs = vid["doc_id"].tolist()[:30]
    idx, ids = build_ext_indices(vid, docs, len(vid), dist, dist_count=0, dist_seed=seed)
    rows = np.array(idx[30:]) - len(vid)
    assert [i[len("dist/"):] for i in ids[30:]] == dist["doc_id"].to_numpy()[rows].tolist()
    assert len(set(rows.tolist())) == len(rows), "a cache row was used twice"


def test_points_nest_within_a_seed_and_differ_across_seeds():
    vid, dist = _corpora()
    docs = vid["doc_id"].tolist()[:30]
    _, small = build_ext_indices(vid, docs, len(vid), dist, dist_count=10, dist_seed=3)
    _, big = build_ext_indices(vid, docs, len(vid), dist, dist_count=25, dist_seed=3)
    assert small[30:] == big[30:30 + 10], "a smaller point must be a prefix of a larger one"
    _, other = build_ext_indices(vid, docs, len(vid), dist, dist_count=10, dist_seed=4)
    assert other[30:] != small[30:], "different seeds must give different draws"


# ------------------------------------------- bug 4: per-width re-quantization must not confound
def _shard(tmp_path, n_tok=64, d=512, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n_tok, d)).astype(np.float32)
    x[:, :8] *= 6.0                       # a few dominant coordinates, as real tokens have
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    s = np.abs(x).max(axis=-1, keepdims=True) / 127.0
    p = tmp_path / "mv_0.npz"
    np.savez(p, kind=np.array("mv"), q=np.round(x / s).astype(np.int8),
             scale=s.astype(np.float16))
    return p, x


@pytest.mark.parametrize("width", [64, 128, 256])
def test_scale_is_recomputed_after_the_slice(tmp_path, width):
    """Reusing the pre-slice scale keeps codes saturated at 127 -- invisible to a code-range
    check -- while fidelity collapses as the width narrows, which is what inverts a deficit."""
    src, _ = _shard(tmp_path)
    out = tmp_path / f"o{width}.npz"
    truncate_shard(src, out, width, store_fp16=False)
    z = np.load(out)
    assert np.abs(z["q"]).max(axis=-1).min() == 127, (
        "some token does not reach full scale: the scale was not recomputed per token")
    # Compare against the DEQUANTIZED SOURCE slice, not the pristine float. truncate_shard starts
    # from an int8 shard, so folding the source's own quantization error into the reference would
    # measure the fixture rather than the function.
    zs = np.load(src)
    src_deq = zs["q"].astype(np.float32) * zs["scale"].astype(np.float32)
    ref = src_deq[:, :width]
    ref = ref / np.linalg.norm(ref, axis=-1, keepdims=True)
    deq = z["q"].astype(np.float32) * z["scale"].astype(np.float32)
    cos = ((deq * ref).sum(axis=-1)
           / (np.linalg.norm(deq, axis=-1) * np.linalg.norm(ref, axis=-1)))
    assert cos.min() > 0.999, f"width {width}: fidelity {cos.min():.5f}"


def test_int8_cast_cannot_wrap(tmp_path):
    """np.round(200.).astype(np.int8) is -56. Per-token absmax bounds this today; the clip
    makes it structural rather than incidental."""
    src, _ = _shard(tmp_path)
    out = tmp_path / "o.npz"
    truncate_shard(src, out, 128, store_fp16=False)
    q = np.load(out)["q"]
    assert q.min() >= -127 and q.max() <= 127
    deq = q.astype(np.float32) * np.load(out)["scale"].astype(np.float32)
    assert np.all(np.sign(deq[q != 0]) == np.sign(q[q != 0])), "a code changed sign"


def test_fp16_path_stores_unit_scale_and_unit_norms(tmp_path):
    """The substrate the width ladder must use: no per-width quantization grid at all."""
    src, _ = _shard(tmp_path)
    out = tmp_path / "o.npz"
    truncate_shard(src, out, 128, store_fp16=True)
    z = np.load(out)
    assert z["q"].dtype == np.float16
    assert np.allclose(z["scale"].astype(np.float32), 1.0)
    deq = z["q"].astype(np.float32) * z["scale"].astype(np.float32)
    assert np.allclose(np.linalg.norm(deq, axis=-1), 1.0, atol=1e-3)
