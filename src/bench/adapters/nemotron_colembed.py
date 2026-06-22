"""NVIDIA Nemotron ColEmbed V2 (late interaction, MaxSim) via transformers trust_remote_code.

The model's own forward_queries / forward_images / get_scores API is used directly;
multi-vector embeddings are NEVER persisted (~19 MB/page) - the late-interaction
retrieval engine streams document chunks through this adapter instead.
"""

import logging
from pathlib import Path

from bench.adapters.base import EmbeddingAdapter, load_rgb
from bench.paths import REPO_ROOT

log = logging.getLogger(__name__)


def _renorm(t):
    import torch

    n = t.norm(dim=-1, keepdim=True)
    return t / torch.where(n > 0, n, torch.ones_like(n))


def truncate_multivectors(embs, k: int | None):
    """Matryoshka truncation of per-patch vectors: keep the first ``k`` dims and
    L2-renormalize each patch (so MaxSim stays a cosine of unit vectors). No-op if
    ``k`` is falsy. Zero/padding rows stay zero. Accepts a padded ``[.., tok, dim]``
    tensor or a list of ``[tok_i, dim]`` tensors (the two forms the model returns)."""
    if not k:
        return embs

    def fix(t):
        return _renorm(t[..., :k])

    import torch

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


def project_multivectors(embs, mean, components):
    """Unsupervised PCA reduction: center each patch vector by ``mean`` ([D]) and
    project onto ``components`` ([D, k]), then L2-renormalize. ColEmbed is NOT
    Matryoshka-trained, so PCA (max-variance axes fit on the corpus, no labels)
    keeps far more signal than prefix-truncation at the same k. Padding rows
    (zero in, near-`-mean@components` out) are renormalized like any other; in
    practice padded tokens still lose the MaxSim to real ones."""
    import torch

    def fix(t):
        tt = t.to(torch.float32)
        m = mean.to(tt.device)
        c = components.to(tt.device)
        return _renorm((tt - m) @ c)

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


class NemotronColEmbedAdapter(EmbeddingAdapter):
    scoring = "maxsim"

    def __init__(self, cfg):
        super().__init__(cfg)
        self._model = None
        self._pca = None  # (mean[D], components[D, max_k]) loaded lazily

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
            out = self.model.forward_documents(corpus, batch_size=self.cfg.batch_size_text)
        else:
            out = self.model.forward_queries(texts, batch_size=self.cfg.batch_size_text)
        return self._reduce(out)

    def embed_images(self, image_paths: list[str]):
        images = [load_rgb(p, self.cfg.max_pixels) for p in image_paths]
        try:
            out = self.model.forward_images(images, batch_size=self.cfg.batch_size_image)
            return self._reduce(out)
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
