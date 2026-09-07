"""Nomic ColNomic-embed-multimodal (Apache-2.0 late interaction, ColQwen2.5 architecture).

Deployable (Apache-2.0) alternative to the CC-BY-NC nemotron-colembed: same multi-vector
MaxSim late-interaction idea, loaded via colpali-engine. Multi-vector page embeddings are
streamed through the late-interaction engine and only ever persisted as int8 cache.

Requires colpali-engine (not in the main .venv — run from /data/prusek/venvs/colnomic with
PYTHONPATH=src, so the transformers 5.x of the Qwen3-VL env stays untouched).

LoRA / transformers-version trap (confirmed 2026-07-11)
-------------------------------------------------------
These checkpoints (colnomic-embed-multimodal-7b and vidore/colqwen2.5-v0.2) are LoRA adapters
saved under transformers 4.49, which named the Qwen2.5-VL decoder submodule ``model``
(keys ``model.layers.N.*``). transformers >= 5.x renamed that submodule ``model`` ->
``language_model`` (``language_model.layers.N.*``). Loading the adapter under transformers 5.x
therefore makes EVERY trained key UNEXPECTED (discarded) while every live module is MISSING and
PEFT re-initialises it from ``init_lora_weights: gaussian`` -> ``lora_A`` random, **``lora_B`` =
0** -> delta-W = B @ A = 0, so the trained adapter never applies and the model silently degrades
to the bare, late-interaction-untrained base (near-random ranking, nDCG ~0.0-0.31).

The earlier belief that only the *direct* ``from_pretrained`` path zeroed the LoRA (and that
base + ``load_adapter`` avoided it) was WRONG for transformers 5.x: BOTH paths hit the identical
rename mismatch and both end up with a dead ``lora_B``=0 LoRA. The load path is not the issue;
the transformers-version key rename is. The fix here re-injects the trained weights with keys
remapped to the live module tree (see ``_reinject_lora``) whenever a liveness probe finds the
layer LoRA inert, then ALWAYS asserts the LoRA is live so this silent failure can never recur
unnoticed. Alternative (not used): pin transformers to 4.49.x in the dedicated colnomic venv,
under which the adapter keys match the module tree natively and no remap is needed.
"""

import logging

from bench.adapters.base import EmbeddingAdapter, load_rgb

log = logging.getLogger(__name__)


class ColNomicAdapter(EmbeddingAdapter):
    scoring = "maxsim"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._model = None
        self._proc = None

    def _model_classes(self):
        """(model_cls, processor_cls) from colpali-engine. Overridden by sibling adapters that
        share this load path and LoRA guard but a different backbone (see colpali.py)."""
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

        return ColQwen2_5, ColQwen2_5_Processor

    def _load(self):
        if self._model is None:
            import torch

            model_cls, proc_cls = self._model_classes()
            base_id = self.cfg.extra.get("base_model")
            if base_id:
                # ColNomic-style: trained LoRA adapter on a full colpali base — load the base,
                # then load+activate the adapter.
                log.info("loading base %s + adapter %s", base_id, self.cfg.hf_id)
                self._model = model_cls.from_pretrained(
                    base_id,
                    torch_dtype=getattr(torch, self.cfg.dtype),
                    device_map="cuda:0",
                    attn_implementation=self.cfg.attn_implementation or "sdpa",
                ).eval()
                self._model.load_adapter(self.cfg.hf_id)
            else:
                # canonical colpali load (e.g. vidore/colqwen2.5-v0.2) — from_pretrained resolves
                # the base + adapter internally.
                log.info("loading %s (direct)", self.cfg.hf_id)
                self._model = model_cls.from_pretrained(
                    self.cfg.hf_id,
                    torch_dtype=getattr(torch, self.cfg.dtype),
                    device_map="cuda:0",
                    attn_implementation=self.cfg.attn_implementation or "sdpa",
                ).eval()

            # LoRA liveness guard (see module docstring). Under transformers 5.x the decoder
            # submodule was renamed model->language_model, so BOTH load paths above discard the
            # trained keys and leave a zero (lora_B=0) no-op LoRA. Probe the layer LoRA; if it
            # is inert, re-inject the trained weights with remapped keys. This is a no-op if a
            # future transformers pin makes the native keys match (norm already live). The final
            # assert makes the silent zero-lora_B failure impossible to ship unnoticed.
            #
            # `lora_expected` exists because not every checkpoint on this load path IS a LoRA:
            # ColModernVBERT ships full weights, so the probe would read 0 and the assert would
            # fire on a perfectly healthy model. It defaults to True, so every encoder that
            # carried this guard before still carries it; a subclass that turns it off asserts
            # the OPPOSITE instead (see colmodernvbert.py), so neither kind of checkpoint can
            # load silently wrong.
            if self.lora_expected:
                lora_b_norm = self._lora_b_norm()
                if lora_b_norm < 1.0:
                    self._reinject_lora()
                    lora_b_norm = self._lora_b_norm()
                    log.info("LoRA re-injected (remapped keys for transformers-5.x); sum|lora_B|=%.4f", lora_b_norm)
                else:
                    log.info("LoRA native-ok (keys matched); sum|lora_B|=%.4f", lora_b_norm)
                assert lora_b_norm > 1.0, "LoRA adapter failed to apply (transformers version key mismatch?)"
            else:
                self._assert_no_lora()

            self._proc = proc_cls.from_pretrained(self.cfg.hf_id)
            # ColNomic's default 602K-px cap (~736 visual tokens) blurs dense document text;
            # bump it (ColEmbed uses ~1.8M px / ~1855 tokens) so the text stays legible.
            mp = self.cfg.extra.get("processor_max_pixels")
            if mp:
                ip = self._proc.image_processor
                se = int(ip.size.get("shortest_edge", 3136))  # keep the min, raise the max (area)
                ip.size = {"shortest_edge": se, "longest_edge": int(mp)}
                log.info("processor resolution -> longest_edge=%d (was 602112)", int(mp))
        return self._model, self._proc

    # Whether this checkpoint is a LoRA adapter whose liveness must be probed. True for every
    # encoder that existed when the guard was written; see the guard in _load.
    lora_expected = True

    def _assert_no_lora(self) -> None:
        """The mirror image of the liveness guard, for full-weight checkpoints.

        A checkpoint declared LoRA-free that turns out to carry LoRA modules would be running
        with whatever those modules hold -- including a dead lora_B=0 -- and nothing downstream
        would say so. Assert the absence rather than assume it."""
        found = [n for n, _ in self._model.named_parameters() if "lora_" in n]
        assert not found, (
            f"{self.cfg.name} declares lora_expected=False but carries {len(found)} LoRA "
            f"parameters (e.g. {found[0]}); the liveness guard applies after all."
        )
        log.info("no LoRA modules present, as declared (lora_expected=False)")

    def _lora_b_norm(self) -> float:
        """sum|lora_B| over the transformer-layer LoRA modules, excluding custom_text_proj.

        custom_text_proj is the one head whose key path is stable across transformers versions,
        so it always maps and contributes a small residue (~0.2) even when every layer LoRA is
        dead; excluding it makes the probe a clean live/inert signal for the layer LoRA. ~0 when
        the trained adapter failed to apply (lora_B re-init to 0), ~223 when it is live.
        """
        total = 0.0
        for name, p in self._model.named_parameters():
            if "lora_B" in name and "custom_text_proj" not in name:
                total += p.detach().abs().sum().item()
        return total

    def _lora_key_rewrites(self):
        """(regex, replacement) pairs turning saved adapter keys into live module paths.

        Backbone-specific: transformers 5.x renamed decoder submodules, but not identically
        across architectures, so each backbone needs its own rule (ColPali overrides this).
        The `copied == len(ckpt)` assert in _reinject_lora is what catches a wrong rule.
        """
        return [(r"^model\.layers", "language_model.layers")]

    def _reinject_lora(self):
        """Re-inject the trained LoRA weights with keys remapped to the transformers-5.x tree.

        The adapter was saved under transformers 4.49 (decoder submodule `model`); under 5.x it
        is `language_model`, so the plain load discards every trained key and PEFT re-inits a
        zero (lora_B=0) LoRA. Remap: strip the PEFT `base_model.model.` prefix, rename
        `^model.layers` -> `language_model.layers` (custom_text_proj.* is left untouched), and
        insert the active adapter name (`.lora_{A,B}.weight` -> `.lora_{A,B}.default.weight`),
        then copy the trained tensors in place. See module docstring for the full rationale.
        """
        import re

        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        ckpt = load_file(hf_hub_download(self.cfg.hf_id, "adapter_model.safetensors"))
        params = dict(self._model.named_parameters())
        copied = 0
        for k, v in ckpt.items():
            pk = k.replace("base_model.model.", "", 1)
            for pattern, repl in self._lora_key_rewrites():
                pk = re.sub(pattern, repl, pk)
            pk = pk.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                ".lora_B.weight", ".lora_B.default.weight"
            )
            p = params.get(pk)
            if p is not None and p.shape == v.shape:
                with torch.no_grad():
                    p.copy_(v.to(p.dtype).to(p.device))
                copied += 1
        assert copied == len(ckpt), f"ColNomic LoRA remap incomplete: {copied}/{len(ckpt)}"

    # ---- the widening manipulation: emit what the head projects FROM -------------------------
    #
    # Every checkpoint on this load path carries a trained linear head that projects the
    # backbone's hidden states down to 128 dimensions, and the paper's claim is that the head
    # is what sets compression tolerance. The truncation manipulation tests that in one
    # direction (give a head-less wide checkpoint a projection, and it becomes narrow). This is
    # the converse: REMOVE a narrow checkpoint's projection by scoring the hidden states the
    # head reads, and ask whether the wide regime comes back.
    #
    # It is a hook rather than a re-implementation of the forward pass on purpose: reproducing
    # colpali-engine's forward would silently drift from the library's (padding, dtype, the
    # order of the final norm), and the whole value of the manipulation is that NOTHING changes
    # except the projection. `extra.head_module` names the module explicitly rather than
    # guessing by name -- ColSmol's head is called `linear`, which would match half a dozen
    # modules in any tree -- and everything about it is asserted, once, on the first batch.

    def _head(self, model):
        """The module named by extra.head_module, refusing anything ambiguous."""
        want = self.cfg.extra["head_module"]
        hits = [(n, m) for n, m in model.named_modules() if n == want or n.endswith("." + want)]
        assert len(hits) == 1, (
            f"extra.head_module='{want}' matched {len(hits)} modules "
            f"({[n for n, _ in hits][:4]}); name it unambiguously")
        return hits[0]

    def _forward_preproj(self, process_fn, items, batch_size):
        """Return the head's INPUT instead of the model's output, L2-normalized and masked.

        The normalization and the padding mask are applied here because the library applies them
        after the projection, so a hidden state taken from before it would otherwise be the one
        tensor in the pipeline that is not unit-norm -- and MaxSim rewards a larger norm, so the
        error would inflate every score instead of raising.
        """
        import torch

        model, _ = self._load()
        name, head = self._head(model)
        cap = {}

        def hook(_mod, inp, out):
            cap["in"], cap["out"] = inp[0].detach(), out.detach()

        handle = head.register_forward_hook(hook)
        expect_in = self.cfg.extra.get("pre_dim")
        checked = False
        out_list = []
        try:
            for i in range(0, len(items), batch_size):
                batch = process_fn(items[i : i + batch_size]).to(model.device)
                with torch.no_grad():
                    emb = model(**batch)
                assert cap, f"the forward hook on '{name}' never fired; it is not on the live path"
                h = cap["in"].to(torch.float32)
                if not checked:
                    # (a) the captured width is the backbone's, not the head's
                    assert h.shape[-1] == expect_in, (
                        f"{self.cfg.name}: '{name}' reads {h.shape[-1]}-d states, config declares "
                        f"pre_dim={expect_in}")
                    # (b) THE hook is on the right module: normalizing what the head returned
                    #     must reproduce the embedding the model returned. If the library does
                    #     anything else after the projection, this fires instead of shipping a
                    #     manipulation that silently is not one.
                    o = cap["out"].to(torch.float32)
                    ref = emb.to(torch.float32)
                    live = ref.norm(dim=-1) > 0
                    on = o / o.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    assert torch.allclose(on[live], ref[live], atol=1e-2), (
                        f"{self.cfg.name}: normalizing '{name}' output does not reproduce the "
                        f"model's embedding; the head is not the last step before normalization")
                    log.info("pre-projection capture verified on '%s': %d -> %d dims",
                             name, h.shape[-1], ref.shape[-1])
                    checked = True
                # the library masks padding AFTER projecting; mirror it from the returned tensor
                # so the two paths agree row for row rather than by a re-derived mask.
                mask = (emb.to(torch.float32).norm(dim=-1, keepdim=True) > 0).to(h.dtype)
                h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12) * mask
                out_list.extend(list(torch.unbind(h.cpu())))
        finally:
            handle.remove()
        return out_list

    def _forward(self, process_fn, items, batch_size):
        import torch

        if self.cfg.extra.get("head_module"):
            return self._forward_preproj(process_fn, items, batch_size)

        model, _ = self._load()
        out = []
        for i in range(0, len(items), batch_size):
            batch = process_fn(items[i : i + batch_size]).to(model.device)
            with torch.no_grad():
                emb = model(**batch)  # [b, T, D] padded multi-vector
            # keep the FULL padded per-item embeddings (colpali score_multi_vector handles
            # padding itself; pre-trimming by attention_mask silently corrupts the scores).
            out.extend(list(torch.unbind(emb.to(torch.float32).cpu())))
        return out

    def embed_images(self, image_paths: list[str]):
        _, proc = self._load()
        imgs = [load_rgb(p, self.cfg.max_pixels) for p in image_paths]
        try:
            return self._forward(proc.process_images, imgs, self.cfg.batch_size_image)
        finally:
            for im in imgs:
                im.close()

    def embed_texts(self, texts: list[str], is_query: bool = False):
        # ColQwen has no separate document-text path; queries and any text go through
        # process_queries. (We only use the image arm + query side here.)
        _, proc = self._load()
        texts = [t if (t and t.strip()) else " " for t in texts]
        return self._forward(proc.process_queries, texts, self.cfg.batch_size_text)

    def score(self, query_embeddings, doc_embeddings):
        import torch

        model, proc = self._load()
        dev = model.device
        q = [t.to(dev) for t in query_embeddings]
        d = [t.to(dev) for t in doc_embeddings]
        qb = int(self.cfg.extra.get("score_query_batch", 16))
        outs = [proc.score_multi_vector(q[i : i + qb], d).to("cpu") for i in range(0, len(q), qb)]
        return torch.cat(outs, dim=0)
