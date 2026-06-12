"""NVIDIA Nemotron ColEmbed V2 (late interaction, MaxSim) via transformers trust_remote_code.

The model's own forward_queries / forward_images / get_scores API is used directly;
multi-vector embeddings are NEVER persisted (~19 MB/page) - the late-interaction
retrieval engine streams document chunks through this adapter instead.
"""

import logging

from bench.adapters.base import EmbeddingAdapter, load_rgb

log = logging.getLogger(__name__)


class NemotronColEmbedAdapter(EmbeddingAdapter):
    scoring = "maxsim"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import torch
            from transformers import AutoModel

            log.info("loading %s", self.cfg.hf_id)
            self._model = AutoModel.from_pretrained(
                self.cfg.hf_id,
                device_map="cuda",
                trust_remote_code=True,
                torch_dtype=getattr(torch, self.cfg.dtype),
                attn_implementation=self.cfg.attn_implementation or "flash_attention_2",
            ).eval()
        return self._model

    def embed_texts(self, texts: list[str], is_query: bool = False):
        if not is_query:
            # the document prompt is always [image, text] (image mandatory in the chat
            # template); a small blank canvas makes this the model's native image+text
            # path with zero visual signal -> usable as the text arm
            from PIL import Image as PILImage

            blank = PILImage.new("RGB", (112, 112), "white")
            corpus = [{"image": blank, "text": t if t.strip() else " "} for t in texts]
            return self.model.forward_documents(corpus, batch_size=self.cfg.batch_size_text)
        return self.model.forward_queries(texts, batch_size=self.cfg.batch_size_text)

    def embed_images(self, image_paths: list[str]):
        images = [load_rgb(p, self.cfg.max_pixels) for p in image_paths]
        try:
            return self.model.forward_images(images, batch_size=self.cfg.batch_size_image)
        finally:
            for img in images:
                img.close()

    def score(self, query_embeddings, doc_embeddings):
        import torch

        # get_scores batches passages but NOT queries; the MaxSim einsum is
        # [n_q, n_docs, q_tokens, d_tokens] so long text documents (~2300 tokens)
        # blow up VRAM unless we batch the query side ourselves
        qb = int(self.cfg.extra.get("score_query_batch", 64))
        outs = [
            self.model.get_scores(query_embeddings[i : i + qb], doc_embeddings)
            for i in range(0, len(query_embeddings), qb)
        ]
        return torch.cat([o if o.dim() > 1 else o.unsqueeze(0) for o in outs], dim=0)
