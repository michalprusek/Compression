"""Every dataset with a loader is either in the ledger's released set or named as withheld.

The ledger rebuild drops any run whose dataset is not in RELEASED_DATASETS. It does so loudly
(a counted exclusion line), which is how the third corpus was noticed missing -- after a
90-minute rebuild. This test moves that notice to the moment a loader is added: a new corpus
must be released here or listed as deliberately withheld, never merely forgotten.
"""
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("r1_frontier", REPO / "scripts" / "r1_frontier.py")
fr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fr)

# Corpora that have a loader but are intentionally NOT part of the released study.
WITHHELD = frozenset()


def test_every_prepared_dataset_is_released_or_withheld():
    from bench.datasets import PREPARERS
    for name in PREPARERS:
        assert name in fr.RELEASED_DATASETS or name in WITHHELD, (
            f"dataset {name!r} has a loader but is neither in r1_frontier.RELEASED_DATASETS nor "
            "in WITHHELD; the ledger rebuild would silently-but-loudly drop every run on it")


def test_slides_fit_tags_are_recognised():
    """Fit tags are 'slides-<enc>' and the reverse cross-fit suffix is 'ft-slides'; both must
    pass the tag-token allowlist or every slides run is dropped as 'fitted on an unreleased
    corpus' even though the corpus itself is released."""
    assert "slides" in fr.RELEASED_TAG_TOKENS
