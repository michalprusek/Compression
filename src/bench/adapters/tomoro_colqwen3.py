"""TomoroAI ColQwen3-embed (4B and 8B): a 320-d late-interaction head on the SAME Qwen3-VL
backbones NVIDIA's 4b-v2 and ColEmbed 8B are built on, from a different vendor, Apache-2.0.

Why it is here. The paper's "checkpoint, not backbone" rests on a manipulation inside ColEmbed
(prefix truncation). These two checkpoints put a natively trained narrow-ish head beside a
natively trained wide one on one backbone, so the comparison no longer needs the truncation:
ColEmbed 8B (4,096-d, NVIDIA) against Tomoro 8B (320-d, Apache) on Qwen3-VL-8B, and 4b-v2
(2,560-d) against Tomoro 4B (320-d) on Qwen3-VL-4B. Both descriptors are filed before scoring
(runs/r1_cert/PREREGISTRATION_tomoro_RULE.md).

Load path: full weights, custom code (modeling_colqwen3.py via trust_remote_code), processor
with process_images / process_texts, model(**batch).embeddings -> [b, T, 320] already
attention-masked to zero on padding rows (CorpusCache strips zero rows downstream). No LoRA, so
the mirror-image guard applies: assert no lora_* parameter exists. The card's demo passes
max_num_visual_tokens=1280 to the processor; we leave the processor at its own default so the
page geometry is the checkpoint's, as for every other encoder here.
"""
import logging

from bench.adapters.base import EmbeddingAdapter, load_rgb

log = logging.getLogger(__name__)


class TomoroColQwen3Adapter(EmbeddingAdapter):
    scoring = "maxsim"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._model = None
        self._proc = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel, AutoProcessor
            attn = self.cfg.attn_implementation or "sdpa"
            log.info("loading %s (attn=%s)", self.cfg.hf_id, attn)
            self._model = AutoModel.from_pretrained(
                self.cfg.hf_id, trust_remote_code=True,
                dtype=getattr(torch, self.cfg.dtype), attn_implementation=attn,
                device_map="cuda:0",
            ).eval()
            found = [n for n, _ in self._model.named_parameters() if "lora_" in n]
            assert not found, f"{self.cfg.name} declares full weights but carries LoRA modules: {found[:2]}"
            expected_d = self.cfg.extra.get("native_dim")
            got_d = int(getattr(self._model, "embedding_dim", self._model.config.embed_dim))
            if expected_d is not None and got_d != int(expected_d):
                raise RuntimeError(f"{self.cfg.hf_id} emits {got_d}-d tokens; config declares {expected_d}")
            self._proc = AutoProcessor.from_pretrained(self.cfg.hf_id, trust_remote_code=True)
            log.info("native token dim=%d, no LoRA present", got_d)
        return self._model, self._proc

    def _forward(self, batch):
        import torch
        model, _ = self._load()
        batch = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        with torch.inference_mode():
            out = model(**batch)
        emb = out.embeddings.to(torch.float32).cpu()   # [b, T, D], padding rows zeroed by the model
        return list(torch.unbind(emb))

    def embed_images(self, image_paths: list[str]):
        _, proc = self._load()
        imgs = [load_rgb(p, self.cfg.max_pixels) for p in image_paths]
        try:
            out = []
            bs = self.cfg.batch_size_image
            for i in range(0, len(imgs), bs):
                out.extend(self._forward(proc.process_images(images=imgs[i:i + bs])))
            return out
        finally:
            for im in imgs:
                im.close()

    def embed_texts(self, texts: list[str], is_query: bool = False):
        _, proc = self._load()
        texts = [t if (t and t.strip()) else " " for t in texts]
        out = []
        bs = self.cfg.batch_size_text
        for i in range(0, len(texts), bs):
            out.extend(self._forward(proc.process_texts(texts=texts[i:i + bs])))
        return out

    def score(self, query_embeddings, doc_embeddings):
        import torch
        model, proc = self._load()
        dev = model.device
        q = [t.to(dev) for t in query_embeddings]
        d = [t.to(dev) for t in doc_embeddings]
        qb = int(self.cfg.extra.get("score_query_batch", 16))
        outs = [proc.score_multi_vector(q[i:i + qb], d).to("cpu") for i in range(0, len(q), qb)]
        return torch.cat(outs, dim=0)
