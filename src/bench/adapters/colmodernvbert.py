"""ColModernVBERT — a 250M bidirectional non-LLM late-interaction encoder.

Added to widen the narrow bin. Every 128-dimensional checkpoint in the study so far is a
LoRA fine-tune of a multi-billion-parameter decoder LLM (Qwen2.5-VL for ColNomic and ColQwen,
PaliGemma for ColPali), so "narrow encoders behave alike" could be a fact about that family
rather than about width. ColModernVBERT emits the same 128 dimensions per token from a 250M
bidirectional encoder with no LLM decoder at all, which is the cheapest available way to find
out. It is also MIT-licensed, making it the second permissively licensed visual
late-interaction checkpoint in the table.

Two differences from its siblings on this load path:

* Its processor is not a Qwen image processor, so the `processor_max_pixels` override that
  raises ColNomic's resolution cap does not apply and is left unset in the config.
* Its LoRA lives at `model.text_model.layers.N.attn.*`, so if the transformers-5.x rename ever
  strands these keys the rewrite rule below is where it gets fixed.

A note on how that was established, because it nearly went the other way. The model card
presents a plain `from_pretrained` on full weights, so this adapter was first written with
`lora_expected = False`. The mirror-image assertion that turning the guard off requires --
assert the ABSENCE rather than assume it -- fired on the first smoke run and found 178 live
LoRA parameters. Had the guard simply been skipped, this encoder would have run with whatever
those modules held, including a possible dead `lora_B = 0`, and nothing downstream would have
said so. The checkpoint is a LoRA fine-tune and takes the ordinary liveness path.
"""

from bench.adapters.colnomic import ColNomicAdapter


class ColModernVBertAdapter(ColNomicAdapter):
    # A LoRA fine-tune like its siblings (178 lora_* parameters, confirmed by the mirror-image
    # assertion), so it keeps the inherited liveness guard: sum|lora_B| must be non-trivial or
    # the adapter loaded dead.
    lora_expected = True

    def _model_classes(self):
        from colpali_engine.models import ColModernVBert, ColModernVBertProcessor

        return ColModernVBert, ColModernVBertProcessor
