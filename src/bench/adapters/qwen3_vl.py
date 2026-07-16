"""Qwen3-VL-Embedding via sentence-transformers (official integration on the model card).

Single dense vector for text and images in one shared space -> the controlled
OCR-text-vs-page-image comparison uses this one model for both arms.
"""

import logging

import numpy as np

from bench.adapters.base import EmbeddingAdapter, load_rgb

log = logging.getLogger(__name__)

# Default per the model card; instructions for queries come from the YAML config.
_DOC_PROMPT = None  # documents use the model's default "Represent the user's input."


class Qwen3VLAdapter(EmbeddingAdapter):
    scoring = "cosine"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            log.info("loading %s", self.cfg.hf_id)
            self._model = SentenceTransformer(
                self.cfg.hf_id,
                device="cuda" if torch.cuda.is_available() else "cpu",
                trust_remote_code=True,
                truncate_dim=self.cfg.embedding_dim,
                model_kwargs={
                    "torch_dtype": getattr(torch, self.cfg.dtype),
                    "attn_implementation": self.cfg.attn_implementation or "sdpa",
                },
            )
            max_seq = self.cfg.extra.get("max_seq_length")
            if max_seq:
                # long OCR markdown (big tables) otherwise blows up attention memory
                self._model.max_seq_length = int(max_seq)
        return self._model

    def _encode(self, inputs, prompt: str | None, batch_size: int) -> np.ndarray:
        emb = self.model.encode(
            inputs,
            prompt=prompt,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float16)

    def embed_texts(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        prompt = self.cfg.query_instruction if is_query else _DOC_PROMPT
        # empty strings (e.g. OCR of a pure-image page) would break tokenization batches
        texts = [t if t.strip() else " " for t in texts]
        return self._encode(texts, prompt, self.cfg.batch_size_text)

    def embed_images(self, image_paths: list[str]) -> np.ndarray:
        out = []
        bs = self.cfg.batch_size_image
        for i in range(0, len(image_paths), bs):
            batch = [load_rgb(p, self.cfg.max_pixels) for p in image_paths[i : i + bs]]
            out.append(self._encode(batch, _DOC_PROMPT, bs))
            for img in batch:
                img.close()
        return np.concatenate(out, axis=0)

    def score(self, query_embeddings: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        return query_embeddings.astype(np.float32) @ doc_embeddings.astype(np.float32).T
