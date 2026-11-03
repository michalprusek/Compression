"""NVIDIA Nemotron ColEmbed V2 (late interaction, MaxSim) via transformers trust_remote_code.

The model's own forward_queries / forward_images / get_scores API is used directly;
multi-vector embeddings are NEVER persisted (~19 MB/page) - the late-interaction
retrieval engine streams document chunks through this adapter instead.
"""

import logging
from pathlib import Path

from bench.adapters.base import EmbeddingAdapter, load_rgb
from bench.mvcomp.transforms import (  # noqa: F401 — re-exported, configs/scripts import from here
    _renorm,
    pool_tokens,
    pq_reconstruct,
    project_multivectors,
    truncate_multivectors,
)
from bench.paths import REPO_ROOT

log = logging.getLogger(__name__)


class NemotronColEmbedAdapter(EmbeddingAdapter):
    scoring = "maxsim"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._model = None
        self._pca = None  # (mean[D], components[D, max_k]) loaded lazily
        self._pq = None  # PQ centroids [M, C, dsub] loaded lazily

    def _load_pca(self, pca_path: str):
        if self._pca is None:
            import numpy as np
            import torch

            p = Path(pca_path)
            if not p.is_absolute():
                p = REPO_ROOT / pca_path
            z = np.load(p)
            dev = next(self.model.parameters()).device
            self._pca = (
                torch.from_numpy(z["mean"]).to(dev, torch.float32),
                torch.from_numpy(z["components"]).to(dev, torch.float32),
            )
        return self._pca

    def _reduce(self, out):
        """Apply the configured dimensionality reduction: PCA if extra.pca_path is set,
        else Matryoshka prefix-truncation; both to embedding_dim. No-op if unset."""
        k = self.cfg.embedding_dim
        if not k:
            return out
        pca_path = self.cfg.extra.get("pca_path")
        if pca_path:
            mean, components = self._load_pca(pca_path)
            return project_multivectors(out, mean, components[:, :k])
        return truncate_multivectors(out, k)

    def _load_pq(self, pq_path: str):
        if self._pq is None:
            import numpy as np
            import torch

            p = Path(pq_path)
            if not p.is_absolute():
                p = REPO_ROOT / pq_path
            dev = next(self.model.parameters()).device
            self._pq = torch.from_numpy(np.load(p)["centroids"]).to(dev, torch.float32)
        return self._pq

    def _doc_compress(self, out):
        """Doc-side-only compression (queries stay full): token pooling then PQ, if configured."""
        out = pool_tokens(out, self.cfg.extra.get("pool_ratio"))
        pq_path = self.cfg.extra.get("pq_path")
        if pq_path:
            out = pq_reconstruct(out, self._load_pq(pq_path))
        return out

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
            try:
                self._assert_native_dim()
            except RuntimeError:
                # Left cached, a rejected model would pass every later `.model` unchecked.
                self._model = None
                raise
        return self._model

    def _assert_native_dim(self) -> None:
        """Refuse a checkpoint whose token width is not the one the config declares.

        Every byte count, compression ratio and usable-width reading downstream is keyed to
        this number, and nothing recomputes it from the weights. The v2 family now spans two
        widths (8b-v2 at 4,096, 4b-v2 at 2,560), so a config pointed at the wrong hf_id would
        otherwise produce a complete, plausible and wrong set of ratios. The sibling
        NemoRetriever adapter has carried this guard since it was the only multi-width one.
        """
        expected = self.cfg.extra.get("native_dim")
        if expected is None:
            return
        cfg = self._model.config
        # Where the token width lives moved between the two family members: 8b-v2 exposes
        # llm_config, 4b-v2 a Qwen3VLTextConfig under text_config. Look in both, and NEVER at
        # vision_config, which sits right beside them and holds the vision tower's width
        # (1,024 on 4b-v2) -- picking it would produce exactly the plausible wrong number this
        # guard exists to catch. Refuse when no candidate is found rather than skipping the
        # check, so a third layout cannot silently disable it.
        got = None
        for holder in ("llm_config", "text_config"):
            sub = getattr(cfg, holder, None)
            if sub is not None and getattr(sub, "hidden_size", None) is not None:
                got = int(sub.hidden_size)
                break
        if got is None:
            got = getattr(cfg, "hidden_size", None)
        if got is None or int(got) != int(expected):
            raise RuntimeError(
                f"{self.cfg.hf_id} emits {got}-dimensional tokens but the config declares "
                f"native_dim={expected}. Every byte count, ratio and usable-width reading "
                "downstream is keyed to that width, so this is refused rather than recorded."
            )
        log.info("native token dim verified: %s", got)

    def embed_texts(self, texts: list[str], is_query: bool = False):
        if not is_query:
            # the document prompt is always [image, text] (image mandatory in the chat
            # template); a small blank canvas makes this the model's native image+text
            # path with zero visual signal -> usable as the text arm
            from PIL import Image as PILImage

            blank = PILImage.new("RGB", (112, 112), "white")
            corpus = [{"image": blank, "text": t if t.strip() else " "} for t in texts]
            out = self.model.forward_documents(corpus, batch_size=self.cfg.batch_size_text)
        else:
            out = self.model.forward_queries(texts, batch_size=self.cfg.batch_size_text)
        return self._reduce(out)

    def embed_images(self, image_paths: list[str]):
        images = [load_rgb(p, self.cfg.max_pixels) for p in image_paths]
        try:
            out = self.model.forward_images(images, batch_size=self.cfg.batch_size_image)
            return self._doc_compress(self._reduce(out))
        finally:
            for img in images:
                img.close()

    def score(self, query_embeddings, doc_embeddings):
        import torch

        # get_scores batches passages but NOT queries; the MaxSim einsum is
        # [n_q, n_docs, q_tokens, d_tokens] so long text documents (~2300 tokens)
        # blow up VRAM unless we batch the query side ourselves
        qb = int(self.cfg.extra.get("score_query_batch", 16))
        outs = [
            self.model.get_scores(query_embeddings[i : i + qb], doc_embeddings)
            for i in range(0, len(query_embeddings), qb)
        ]
        return torch.cat([o if o.dim() > 1 else o.unsqueeze(0) for o in outs], dim=0)
