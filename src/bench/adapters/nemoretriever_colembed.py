"""NVIDIA llama-nemoretriever-colembed (Eagle2: SigLIP2-giant tower + bidirectional Llama-3.2).

Exposes the same trust_remote_code late-interaction API as ColEmbed v2
(forward_queries / forward_images / forward_documents / get_scores), so everything the
ColEmbed adapter does with reductions and doc-side compression is inherited unchanged. What
differs is how the checkpoint must be LOADED, and it differs in a way that fails silently:

  * The checkpoint's own code was written against transformers 4.49 and obtains bidirectional
    attention by overriding ``LlamaModel._update_causal_mask``, a private hook that
    transformers 5.x replaced with ``masking_utils.create_causal_mask``. Under 5.x the
    override is never called, the encoder runs CAUSALLY, no exception is raised, and the
    embeddings are quietly wrong -- the same class of trap as the LoRA-key rename this study
    documents elsewhere. Run this adapter from a transformers-4.49 environment.
  * Its Llama backbone accepts only ``flash_attention_2`` or ``eager``; ``sdpa`` trips an
    assertion inside the checkpoint's code.

Neither hazard is left to a version string. ``_assert_bidirectional`` measures the property
itself, once per process, before any page is embedded: under causal attention the first
token's hidden state cannot depend on later tokens, so appending text to a prompt must leave
position 0 bit-identical. If it does, the model is causal and we refuse to embed with it.
"""

import logging

from bench.adapters.nemotron_colembed import NemotronColEmbedAdapter

log = logging.getLogger(__name__)

_ALLOWED_ATTN = ("flash_attention_2", "eager")

# Cosine similarity between position 0 of a prompt and of that prompt extended with more
# text. Causal attention pins it at exactly 1.0; bidirectional attention moves it far below.
# The bar sits just under 1.0 so bf16 nondeterminism cannot trip it, and so far above the
# observed bidirectional value that a causal regression cannot hide beneath it.
_BIDIRECTIONAL_MAX_COS = 0.999


def _assert_bidirectional(model) -> float:
    """Refuse a checkpoint whose bidirectional-attention override is not on the live path.

    Returns the measured position-0 cosine (for logging); raises RuntimeError if the model
    is behaving causally. Cheap: two single-prompt forwards, no images.
    """
    import torch

    short = "alpha"
    extended = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    with torch.inference_mode():
        emb_short = model.forward_queries([short], batch_size=1)
        emb_extended = model.forward_queries([extended], batch_size=1)
    # forward_queries left-pads within a batch, but each batch here holds one prompt, so
    # index 0 is the first real token of that prompt in both cases.
    a = emb_short[0, 0].to(torch.float32)
    b = emb_extended[0, 0].to(torch.float32)
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    if cos > _BIDIRECTIONAL_MAX_COS:
        # The verdict above needs only torch; the version is a hint for the reader. CI has no
        # transformers by design, and a hint must never replace the guard's own error.
        try:
            import transformers

            installed = f"transformers {transformers.__version__} is installed"
        except Exception as e:  # noqa: BLE001 - whatever failed, the verdict must still be raised
            installed = f"the transformers version is unknown ({type(e).__name__}: {e})"

        raise RuntimeError(
            "llama-nemoretriever-colembed is running CAUSALLY: the first token's embedding "
            f"is unchanged (cos={cos:.6f} > {_BIDIRECTIONAL_MAX_COS}) when later tokens are "
            "added, which cannot happen under the bidirectional attention this checkpoint "
            "is trained with.\n"
            f"{installed}; the checkpoint overrides "
            "LlamaModel._update_causal_mask, a private hook that exists only up to "
            "transformers 4.x. Install transformers==4.49.0 (the version the model card "
            "pins) and re-run. Embedding under a causal encoder would produce plausible but "
            "silently degraded vectors."
        )
    return cos


class NemoRetrieverColEmbedAdapter(NemotronColEmbedAdapter):
    scoring = "maxsim"

    @property
    def model(self):
        if self._model is None:
            import torch
            from transformers import AutoModel

            attn = self.cfg.attn_implementation or "flash_attention_2"
            if attn not in _ALLOWED_ATTN:
                raise ValueError(
                    f"attn_implementation={attn!r} is rejected by this checkpoint's own "
                    f"LlamaBidirectionalModel assertion; use one of {_ALLOWED_ATTN}. "
                    "(sdpa in particular is NOT supported, despite being exact.)"
                )
            log.info("loading %s (attn=%s)", self.cfg.hf_id, attn)
            self._model = AutoModel.from_pretrained(
                self.cfg.hf_id,
                device_map="cuda",
                trust_remote_code=True,
                torch_dtype=getattr(torch, self.cfg.dtype),
                attn_implementation=attn,
            ).eval()

            cos = _assert_bidirectional(self._model)
            expected_d = self.cfg.extra.get("native_dim")
            if expected_d is not None:
                got_d = int(self._model.config.llm_config.hidden_size)
                if got_d != int(expected_d):
                    raise RuntimeError(
                        f"{self.cfg.hf_id} emits {got_d}-dimensional tokens but the config "
                        f"declares native_dim={expected_d}. Every byte count, ratio and "
                        "usable-width reading downstream is keyed to that width, so this is "
                        "refused rather than recorded."
                    )
            log.info(
                "bidirectionality verified (position-0 cos=%.4f), native token dim=%s",
                cos, self._model.config.llm_config.hidden_size,
            )
        return self._model
