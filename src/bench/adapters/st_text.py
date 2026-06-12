"""Generic text-only dense encoder via sentence-transformers (e.g. Qwen3-Embedding-8B).

Query instruction conventions differ per model — for the Qwen3-Embedding family the
query gets a plain prefix "Instruct: <task>\\nQuery: " and documents get no prompt;
put the full prefix in the YAML query_instruction.
"""

import logging

import numpy as np

from bench.adapters.base import EmbeddingAdapter

log = logging.getLogger(__name__)


class STTextAdapter(EmbeddingAdapter):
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
                self._model.max_seq_length = int(max_seq)
        return self._model

    def embed_texts(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        texts = [t if t.strip() else " " for t in texts]
        emb = self.model.encode(
            texts,
            prompt=self.cfg.query_instruction if is_query else None,
            batch_size=self.cfg.batch_size_text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float16)

    def embed_images(self, image_paths: list[str]):
        raise NotImplementedError(f"{self.cfg.name} is a text-only encoder (no image arm)")

    def score(self, query_embeddings: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        return query_embeddings.astype(np.float32) @ doc_embeddings.astype(np.float32).T
