"""Every dataset with a loader is released or withheld, AND every fit-tag shape the pipeline
writes for a released corpus passes the ledger's release check.

The ledger has two gates: the dataset allowlist and the fit-tag corpus token. The third corpus
was caught by both, one at a time, each after a 90-minute rebuild: first 98 grid runs
("dataset not in the released set"), then 42 spectral runs whose fit tag r1_spectral writes as
'<dataset>-spectail', whose token is the part before the first '_' or '-' -- 'realmmrag', not
'slides'. This test runs the REAL _release_reason on synthetic meta for every tag shape the
pipeline produces, so the next corpus is caught before any rebuild, not after two.
"""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("r1_frontier", REPO / "scripts" / "r1_frontier.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)

WITHHELD = frozenset()  # corpora with a loader that are deliberately NOT part of the released study

# (dataset, fit tag, tag suffix): every shape r1_grid / r1_spectral / the cross-fit modes write
# for a released corpus. Add a row when a new campaign script writes a new shape.
RELEASED_TAG_SHAPES = [
    ("vidore_v3", "vidore19000s0-colnomic", ""),
    ("vidore_v3", "vidore_v3-spectail", ""),
    ("mmdocir", "mmdocir-colpali", ""),
    ("mmdocir", "mmdocir-spectail", ""),
    ("realmmrag_slides", "slides-colnomic", ""),
    ("realmmrag_slides", "realmmrag_slides-spectail", ""),
    ("realmmrag_slides", "vidore19000s0-colnomic", "ft-vid19k"),   # ViDoRe basis -> slides
    ("vidore_v3", "slides-colnomic", "ft-slides"),                  # slides basis -> ViDoRe
    ("beir_nq", "beir_nq-text", ""),
]


def test_every_prepared_dataset_is_released_or_withheld():
    from bench.datasets import PREPARERS
    for name in PREPARERS:
        assert name in fr.RELEASED_DATASETS or name in WITHHELD, (
            f"dataset {name!r} has a loader but is neither in RELEASED_DATASETS nor WITHHELD; "
            "the ledger rebuild would drop every run on it")


@pytest.mark.parametrize("dataset,fit_tag,suffix", RELEASED_TAG_SHAPES)
def test_released_tag_shapes_pass_the_release_check(dataset, fit_tag, suffix):
    meta = {"method": "eq3", "dataset": dataset, "fit_tag": fit_tag, "tag_suffix": suffix}
    reason = fr._release_reason(meta, fr.RELEASED_DATASETS)
    assert reason is None, f"{dataset}/{fit_tag}/{suffix or '-'} would be dropped: {reason}"


def test_unreleased_corpus_is_still_refused():
    """The allowlist must keep failing closed: the unreleased corpus, scored or fitted."""
    assert fr._release_reason({"method": "bin", "dataset": "unreleased", "fit_tag": "unreleased-colembed",
                               "tag_suffix": ""}, fr.RELEASED_DATASETS)
    assert fr._release_reason({"method": "bin", "dataset": "vidore_v3", "fit_tag": "unreleased-colembed",
                               "tag_suffix": ""}, fr.RELEASED_DATASETS)
    assert fr._release_reason({"method": "eq2", "dataset": "mmdocir", "fit_tag": "mmdocir-spectail",
                               "tag_suffix": "ft-unreleased"}, fr.RELEASED_DATASETS)
