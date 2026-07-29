"""ColPali (PaliGemma backbone) — the canonical visual late-interaction checkpoint.

Added for the generalization test: every other encoder in this study is either Qwen2.5-VL
(ColNomic, ColQwen) or Nemotron (ColEmbed), so a claim about "encoders" rests on two model
families. ColPali is a third, and the reference implementation of the paradigm.

Everything except the model classes is shared with ColNomicAdapter — including the LoRA
liveness probe and key remap, since ColPali v1.x checkpoints are LoRA adapters saved under
the same pre-5.x transformers naming (see colnomic.py for the full trap description). If the
PaliGemma submodule rename differs from the Qwen one, the inherited assert fails loudly
rather than silently shipping a dead adapter, which is the whole point of that guard.
"""

from bench.adapters.colnomic import ColNomicAdapter


class ColPaliAdapter(ColNomicAdapter):
    def _model_classes(self):
        from colpali_engine.models import ColPali, ColPaliProcessor

        return ColPali, ColPaliProcessor

    def _lora_key_rewrites(self):
        """PaliGemma nests the decoder differently from Qwen2.5-VL, so the 5.x rename lands
        elsewhere: the adapter stores ``model.language_model.model.layers.N.*`` while the live
        tree is ``model.model.language_model.layers.N.*``. Same trap, different path."""
        return [(r"^model\.language_model\.model\.layers",
                 "model.model.language_model.layers")]
