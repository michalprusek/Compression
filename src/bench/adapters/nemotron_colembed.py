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


def pool_tokens(embs, ratio: float | None):
    """Doc-side token pooling: agglomeratively cluster each item's patch vectors
    (training-free, average linkage on cosine) and mean-pool to keep ~``ratio`` of
    them, L2-renormalized. Reduces the *number* of vectors; returns a re-padded
    ``[B, k_max, D]`` tensor. No-op if ratio is falsy or >= 1."""
    if not ratio or ratio >= 1.0:
        return embs
    import numpy as np
    import torch
    from scipy.cluster.hierarchy import fcluster, linkage

    items = list(embs)  # padded [B,T,D] iterates B rows of [T,D]; list iterates items
    pooled = []
    for t in items:
        p = t.detach().to(torch.float32).cpu().numpy()
        p = p[np.linalg.norm(p, axis=1) > 1e-6]  # real patches only
        n = len(p)
        k = max(1, int(np.ceil(n * ratio)))
        if k >= n:
            pooled.append(p)
            continue
        labels = fcluster(linkage(p, method="average", metric="cosine"), t=k, criterion="maxclust")
        cents = np.stack([p[labels == c].mean(0) for c in np.unique(labels)])
        cents /= np.clip(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12, None)
        pooled.append(cents.astype(np.float32))
    kmax = max(len(p) for p in pooled)
    dev = (embs if isinstance(embs, torch.Tensor) else embs[0]).device
    out = torch.zeros(len(pooled), kmax, pooled[0].shape[1], dtype=torch.float32)
    for i, p in enumerate(pooled):
        out[i, : len(p)] = torch.from_numpy(p)
    return out.to(dev)


def pq_reconstruct(embs, centroids):
    """Doc-side product quantization: replace each patch by its PQ reconstruction
    (nearest centroid per subspace). ``centroids``: ``[M, C, dsub]``. For inner-product
    MaxSim, reconstruct-then-dot equals asymmetric distance computation, so this gives
    exact PQ retrieval quality; deployable storage = M bytes/patch. Zero rows preserved."""
    import torch

    M, C, dsub = centroids.shape

    def fix(t):
        tt = t.to(torch.float32)
        cen = centroids.to(tt.device)
        x = tt.reshape(-1, M, dsub)  # [N, M, dsub]
        d2 = (cen**2).sum(-1).unsqueeze(0) - 2 * torch.einsum("nmd,mcd->nmc", x, cen)  # [N,M,C]
        code = d2.argmin(-1)  # [N, M]
        m_idx = torch.arange(M, device=tt.device).unsqueeze(0).expand(code.shape[0], M)
        rec = cen[m_idx, code].reshape(tt.shape)  # [N, M, dsub] -> [.., D]
        # renormalize the reconstruction (the docs were unit; removes PQ norm bias) then
        # restore zero/padding rows
        return _renorm(rec) * (tt.norm(dim=-1, keepdim=True) > 0)

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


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
