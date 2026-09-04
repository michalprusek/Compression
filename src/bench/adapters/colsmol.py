"""ColSmol-500M -- a fourth backbone family for the narrow bin (SmolVLM / Idefics3).

Every 128-dimensional checkpoint in the study is a fine-tune of Qwen2.5-VL (ColNomic, ColQwen),
PaliGemma (ColPali) or the ModernVBERT encoder; the wide bin is NVIDIA's Nemotron family. The
pre-registered descriptor test needs a checkpoint none of those lineages produced, whose regime
is PREDICTED from its cached token spectrum before any retrieval is scored. ColSmol-500M
(vidore/colSmol-500M, MIT) is a LoRA fine-tune of SmolVLM-500M-Instruct, an Idefics3
architecture: a SigLIP tower feeding a small SmolLM2 decoder with a 128-d projection head. It is
also the cheapest visual late-interaction checkpoint available, so the whole ladder costs a
fraction of a GPU-hour.

Load path: colpali-engine's ColIdefics3 (+ processor). The checkpoint is a PEFT adapter saved in
the sentence-transformers layout (adapter_model.safetensors plus a 1_Dense head), so the
inherited LoRA liveness guard applies: sum|lora_B| over the layer LoRA must be non-trivial after
load, or the adapter loaded dead under the transformers-5.x submodule rename that silently
zeroed ColNomic and ColPali (see colnomic.py). If the rename strands its keys, the
`_reinject_lora` assert reports how many mapped and `_lora_key_rewrites` below is where the
Idefics3-specific rule goes; it starts empty because the first load is the measurement.
"""
from bench.adapters.colnomic import ColNomicAdapter


class ColSmolAdapter(ColNomicAdapter):
    lora_expected = True

    def _model_classes(self):
        from colpali_engine.models import ColIdefics3, ColIdefics3Processor
        return ColIdefics3, ColIdefics3Processor

    def _lora_key_rewrites(self):
        """No rewrite until the liveness probe says one is needed. The Qwen rule inherited from
        ColNomicAdapter (`^model.layers` -> `language_model.layers`) does not describe an
        Idefics3 tree (`model.text_model.layers.N`), so inheriting it would be a wrong rule that
        the `copied == len(ckpt)` assert would catch, but an empty rule is the honest default."""
        return []
