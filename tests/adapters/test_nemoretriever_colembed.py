"""Guards around the llama-nemoretriever-colembed adapter.

Nothing here loads the checkpoint. What is tested is the machinery that decides whether a
loaded checkpoint may be used at all, plus the config invariants the campaign depends on --
because each of these has a failure mode that produces a plausible number rather than an
error, which is exactly the kind a unit test has to catch.
"""

import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from bench.adapters.nemoretriever_colembed import (
    _ALLOWED_ATTN,
    _BIDIRECTIONAL_MAX_COS,
    NemoRetrieverColEmbedAdapter,
    _assert_bidirectional,
)
from bench.adapters.nemotron_colembed import NemotronColEmbedAdapter
from bench.config import load_model_config
from bench.paths import CONFIGS_DIR

BASE = "nemoret-colembed-3b-v1"
FP16_TWIN = "nemoret-colembed-3b-v1-fp16"


class _FakeModel:
    """Stands in for the checkpoint: returns position-0 vectors we control.

    `causal=True` reproduces what a load under transformers>=4.53 does to this checkpoint -- the
    bidirectional override is never called, so the first token cannot see later tokens and
    its embedding is identical for a prompt and for that prompt extended.
    """

    def __init__(self, causal: bool):
        self.causal = causal
        self.calls = 0

    def forward_queries(self, prompts, batch_size=1):
        self.calls += 1
        g = torch.Generator().manual_seed(0 if self.causal else self.calls)
        # [1, tokens, dim]; only position 0 is read by the guard
        return torch.randn(1, 4, 8, generator=g)


def test_guard_accepts_a_bidirectional_model():
    cos = _assert_bidirectional(_FakeModel(causal=False))
    assert cos <= _BIDIRECTIONAL_MAX_COS


def test_guard_rejects_a_causal_model():
    """The mutation this whole adapter exists to catch: same weights, causal attention."""
    with pytest.raises(RuntimeError, match="running CAUSALLY"):
        _assert_bidirectional(_FakeModel(causal=True))


def test_guard_message_names_the_fix():
    """A guard that fires without saying what to do costs the next person an afternoon."""
    with pytest.raises(RuntimeError) as e:
        _assert_bidirectional(_FakeModel(causal=True))
    assert "transformers==4.49.0" in str(e.value)
    assert "_update_causal_mask" in str(e.value)


def test_guard_message_reports_the_installed_version(monkeypatch):
    """The version is the first thing to check when this fires. CI has no transformers, so the
    module is faked here; otherwise this branch would never run in the suite."""
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="9.9.9"))
    with pytest.raises(RuntimeError, match=r"transformers 9\.9\.9 is installed") as e:
        _assert_bidirectional(_FakeModel(causal=True))
    assert "transformers==4.49.0" in str(e.value)


@pytest.mark.parametrize(
    "broken", [None, SimpleNamespace()], ids=["import fails", "no __version__"]
)
def test_guard_verdict_survives_a_broken_transformers(monkeypatch, broken):
    """The version is only a hint, so failing to read it must not replace the guard's own error.
    CI has no transformers; None in sys.modules makes the import fail on any machine."""
    monkeypatch.setitem(sys.modules, "transformers", broken)
    with pytest.raises(RuntimeError, match="running CAUSALLY") as e:
        _assert_bidirectional(_FakeModel(causal=True))
    assert "transformers version is unknown" in str(e.value)
    assert "transformers==4.49.0" in str(e.value)


def test_guard_message_points_at_the_pinned_environment():
    """Following the advice must not downgrade an environment shared with other encoders."""
    with pytest.raises(RuntimeError) as e:
        _assert_bidirectional(_FakeModel(causal=True))
    assert "env/nemoret.txt" in str(e.value)
    assert "removed in transformers 4.53" in str(e.value)


class _ScriptedModel:
    """Returns one constant vector per call, so each prompt's output can be set separately."""

    def __init__(self, *values: float):
        self.values = iter(values)

    def forward_queries(self, prompts, batch_size=1):
        return torch.full((1, 4, 8), next(self.values))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0], ids=["nan", "inf", "zero"])
@pytest.mark.parametrize("bad_first", [True, False], ids=["short prompt", "extended prompt"])
def test_guard_refuses_output_that_measures_nothing(bad, bad_first):
    """A NaN cosine compares false against the bar, so either prompt going bad alone would
    otherwise be reported as verified bidirectional."""
    values = (bad, 1.0) if bad_first else (1.0, bad)
    with pytest.raises(RuntimeError, match="cannot be measured"):
        _assert_bidirectional(_ScriptedModel(*values))


@pytest.mark.parametrize("magnitude", [1e-30, 1e-12, 1e25, 1e30])
def test_guard_sees_a_causal_model_at_any_magnitude(magnitude):
    """Identical vectors are the causal signature however small or large they are. An eps
    clamp or a float32 norm would score these near 0 and call them verified."""
    with pytest.raises(RuntimeError, match="running CAUSALLY"):
        _assert_bidirectional(_ScriptedModel(magnitude, magnitude))


def _serve_fake_checkpoints(monkeypatch, *, causal=False, width=3072):
    """Make transformers.AutoModel hand out fakes; return the list of those it loaded."""
    loaded = []

    def from_pretrained(*args, **kwargs):
        model = _FakeModel(causal=causal)
        model.config = SimpleNamespace(llm_config=SimpleNamespace(hidden_size=width))
        model.eval = lambda: model
        loaded.append(model)
        return model

    fake = SimpleNamespace(
        __version__="9.9.9", AutoModel=SimpleNamespace(from_pretrained=from_pretrained)
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    return loaded


def test_accepted_checkpoint_is_loaded_once(monkeypatch):
    loaded = _serve_fake_checkpoints(monkeypatch)
    adapter = NemoRetrieverColEmbedAdapter(load_model_config(BASE))
    assert adapter.model is adapter.model
    assert len(loaded) == 1


@pytest.mark.parametrize(
    ("adapter_cls", "fake"),
    [
        (NemoRetrieverColEmbedAdapter, {"causal": True}),
        (NemoRetrieverColEmbedAdapter, {"width": 1}),
        (NemoRetrieverColEmbedAdapter, {"width": None}),
        (NemoRetrieverColEmbedAdapter, {"width": "not a number"}),
        (NemotronColEmbedAdapter, {"width": 1}),
        (NemotronColEmbedAdapter, {"width": "not a number"}),
    ],
    ids=[
        "causal",
        "wrong width",
        "unknown layout",
        "check crashes",
        "parent, wrong width",
        "parent, check crashes",
    ],
)
def test_rejected_checkpoint_is_not_cached(monkeypatch, adapter_cls, fake):
    """If a caller catches the failure and asks again, the checks must run again, whatever
    stopped them. A cached model would come back with no error and embed plausible but wrong
    vectors."""
    loaded = _serve_fake_checkpoints(monkeypatch, **fake)
    adapter = adapter_cls(load_model_config(BASE))
    for _ in range(2):
        with pytest.raises((RuntimeError, ValueError)):
            adapter.model
    assert len(loaded) == 2
    assert adapter._model is None


def test_sdpa_is_not_offered_as_an_option():
    """The checkpoint's own LlamaBidirectionalModel asserts on anything but these two, so a
    config that reaches for the usual exact-attention fallback must fail before the GPU."""
    assert set(_ALLOWED_ATTN) == {"flash_attention_2", "eager"}
    assert "sdpa" not in _ALLOWED_ATTN


def test_config_declares_the_native_width():
    """Every byte count, ratio and usable-width reading is keyed to 3,072; the adapter
    asserts the loaded model matches, which is worth nothing if the config omits it."""
    cfg = load_model_config(BASE)
    assert cfg.extra["native_dim"] == 3072
    assert cfg.adapter == "nemoretriever_colembed"
    assert cfg.attn_implementation in _ALLOWED_ATTN


def test_fp16_twin_differs_only_in_name():
    """The int8/fp16 pair is only evidence about the SUBSTRATE if nothing else varies. A
    settings drift between the two files would silently turn that comparison into a
    comparison of two different configurations."""
    base = yaml.safe_load((CONFIGS_DIR / "models" / f"{BASE}.yaml").read_text())
    twin = yaml.safe_load((CONFIGS_DIR / "models" / f"{FP16_TWIN}.yaml").read_text())
    assert twin.pop("name") == FP16_TWIN
    assert base.pop("name") == BASE
    assert base == twin, f"twin configs diverged: {base} != {twin}"


def test_grid_family_exists_for_the_native_width():
    """r1_grid picks its family by str(d_native) and exits if there is none; 3,072 is not a
    width any earlier encoder had."""
    grid = yaml.safe_load((CONFIGS_DIR / "r1_grid.yaml").read_text())
    assert "3072" in grid["families"]
    f = grid["families"]["3072"]
    # PCA-384 is exactly 8x at d=3072 -- the ratio ColEmbed's binarization certifies at --
    # so the two wide encoders meet at a matched ratio under a second operator too.
    assert 384 in f["pca_dims"]
    assert f["fde"] == [] and f["fde_rescore"] == []


def test_model_name_cannot_be_confused_with_an_existing_one():
    """Run dirs are matched by model name; a name that is a prefix of another config's name
    once cost this study four runs scored against the wrong index. The certification code
    anchors as `*_{model}_`, so what must hold is that no OTHER name contains this one in a
    way that survives that anchoring -- i.e. no name equals it with a suffix but no
    separator ambiguity. Check the plain containment too, since not every consumer anchors."""
    names = sorted(p.stem for p in (CONFIGS_DIR / "models").glob("*.yaml"))
    others = [n for n in names if n not in (BASE, FP16_TWIN)]
    assert not [n for n in others if BASE in n or n in BASE], \
        f"{BASE} collides with {[n for n in others if BASE in n or n in BASE]}"
