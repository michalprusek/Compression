"""Doc-side multi-vector compression transforms (training-free), shared by all
late-interaction adapters and the offline rescoring engine (bench.mvcomp.offline).

All functions accept a padded [B, T, D] tensor or a list of [T_i, D] tensors,
treat zero rows as padding (preserved as zeros), and L2-renormalize outputs so
MaxSim stays a cosine of unit vectors."""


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


def binarize_multivectors(embs, renorm: bool = True):
    """Doc-side binary quantization: sign(x) in {-1,+1} scaled to unit norm (1/sqrt(D)).
    Fp emulation of 1-bit storage — deployable size = D/8 bytes/patch; MaxSim over these
    equals the asymmetric (query-fp x doc-binary) scheme up to a per-corpus constant.
    Apply to queries too for the symmetric (Hamming) variant. Zero/padding rows stay zero."""
    import torch

    def fix(t):
        tt = t.to(torch.float32)
        mask = tt.norm(dim=-1, keepdim=True) > 0
        b = torch.where(tt >= 0, 1.0, -1.0)
        if renorm:
            b = b / (b.shape[-1] ** 0.5)
        return b * mask

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


def spectral_split_multivectors(embs, components, head: int):
    """Doc-side spectral head--tail quantization: rotate each patch into the
    checkpoint's uncentered eigenbasis ``components`` ([D, D], descending eigenvalue
    order), keep the top-``head`` coordinates at int8 (per-token absmax scale) and
    only the sign of the rest (per-token mean-|tail| scale), rotate back and
    L2-renormalize. Fp emulation of the storage format --- deployable size =
    head + (D-head)/8 + 4 bytes/patch (two fp16 scales). Spends bits where the
    anisotropic spectrum carries scoring signal (the same signal uncentered PCA
    preserves and plain sign-binarization destroys). Zero/padding rows stay zero."""
    import torch

    def fix(t):
        tt = t.to(torch.float32)
        mask = tt.norm(dim=-1, keepdim=True) > 0
        v = components.to(tt.device)
        y = tt @ v
        yh, yt = y[..., :head], y[..., head:]
        s_h = yh.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
        qh = torch.round(yh / s_h).clamp(-127, 127) * s_h
        s_t = yt.abs().mean(dim=-1, keepdim=True)
        qt = torch.where(yt >= 0, 1.0, -1.0) * s_t
        return _renorm(torch.cat([qh, qt], dim=-1) @ v.T) * mask

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


def eigen_quantize_multivectors(embs, components, eigenvalues, bits: int = 2):
    """Doc-side scalar quantization in the checkpoint's eigenbasis: rotate, divide each
    coordinate by its spectral scale sqrt(lambda_i), quantize with the Lloyd--Max grid
    for a unit Gaussian (2 bits: levels {+-0.4528, +-1.5104}), rescale, rotate back,
    L2-renormalize. Keeps per-coordinate magnitudes that pure sign codes discard, at
    the same budget (bits*D/8 bytes/patch; the decode renormalizes, so no per-token
    scale is stored). Zero/padding rows stay zero."""
    import torch

    grids = {1: [-0.7979, 0.7979],
             2: [-1.5104, -0.4528, 0.4528, 1.5104],
             3: [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519]}
    grid = torch.tensor(grids[bits])

    def fix(t):
        tt = t.to(torch.float32)
        mask = tt.norm(dim=-1, keepdim=True) > 0
        v = components.to(tt.device)
        s = eigenvalues.clamp_min(1e-12).sqrt().to(tt.device)
        y = (tt @ v) / s
        g = grid.to(tt.device)
        q = g[torch.argmin((y.unsqueeze(-1) - g).abs(), dim=-1)]
        return _renorm((q * s) @ v.T) * mask

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


def residual_quantize_multivectors(embs, centroids, cutoffs, weights):
    """Doc-side residual quantization, the ColBERTv2/PLAID codec applied to a full scan.

    Each patch is assigned to its nearest of ``centroids`` [K, D] and only the RESIDUAL
    x - c is stored, scalar-quantized with a single shared grid: ``cutoffs`` [2**b - 1] are
    quantiles of the residual distribution and ``weights`` [2**b] the value each bucket decodes
    to. Decoding adds the centroid back and L2-renormalizes, exactly as PQ decoding does here,
    because MaxSim (Eq. 1) rewards any reconstruction with an inflated norm.

    This is separable from the inverted lists PLAID ships it inside: the centroid assignment is
    a code, not a candidate generator, and an exhaustive scan simply decodes every page. Stored
    size is ceil(log2 K)/8 bytes for the centroid id plus b*D/8 for the residual, which
    ``bytes_per_page`` computes and this function is the fp emulation of.

    Zero/padding rows stay zero. They are not excluded from the centroid assignment -- they go
    through it and land on whichever centroid is nearest the origin -- but the mask applied at
    the end writes them back as exact zeros, so nothing a padded row decoded to can score.
    """
    import torch

    def fix(t):
        tt = t.to(torch.float32)
        if centroids.shape[1] != tt.shape[-1]:
            # Without this the mismatch surfaces as a matmul shape error naming neither the
            # codec nor the checkpoint, halfway through a corpus pass.
            raise ValueError(
                f"residual codec is {centroids.shape[1]}-dimensional, these tokens are "
                f"{tt.shape[-1]}-dimensional")
        mask = (tt.norm(dim=-1, keepdim=True) > 0)
        c = centroids.to(tt.device)
        cut = cutoffs.to(tt.device)
        w = weights.to(tt.device)
        flat = tt.reshape(-1, tt.shape[-1])
        # nearest centroid by squared distance; ||x||^2 is constant per row so it drops out
        assign = (flat @ c.T - 0.5 * (c * c).sum(dim=-1)).argmax(dim=-1)
        resid = flat - c[assign]
        idx = torch.bucketize(resid, cut)
        out = (c[assign] + w[idx]).reshape(tt.shape)
        return _renorm(out) * mask

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


def expand_binarize_multivectors(embs, expansion, decode=None, renorm: bool = True):
    """Doc-side expanded binarization: project each patch onto ``expansion`` ([D, m],
    m sign directions), keep sign bits, decode with ``decode`` ([D, m]; default
    ``expansion`` itself, exact up to scale when the directions tile orthogonal bases,
    least-squares pseudo-inverse otherwise) and L2-renormalize. Deployable size =
    m/8 + 2 bytes/patch. With anisotropy-matched directions (sampled from the
    checkpoint's eigen-spectrum) this allocates angle bits where the token
    distribution actually lives. Zero/padding rows stay zero."""
    import torch

    def fix(t):
        tt = t.to(torch.float32)
        mask = tt.norm(dim=-1, keepdim=True) > 0
        e = expansion.to(tt.device)
        dec = (decode if decode is not None else expansion).to(tt.device)
        b = torch.where(tt @ e >= 0, 1.0, -1.0)
        out = b @ dec.T
        return (_renorm(out) if renorm else out) * mask

    if isinstance(embs, torch.Tensor):
        return fix(embs)
    return [fix(t) for t in embs]


def pool_tokens_hierarchical(embs, ratios):
    """Multi-level token pooling: each level runs agglomerative pooling on the previous
    level's centroids. (0.5, 0.5) ~= 25% of tokens, but linkage cost per level is
    quadratic in the *current* count and coarse merges act on already-denoised
    centroids — the hierarchical variant of the R1 grid. No-op on empty/falsy ratios."""
    out = embs
    for r in ratios or ():
        out = pool_tokens(out, r)
    return out
