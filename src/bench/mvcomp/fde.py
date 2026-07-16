"""MUVERA fixed-dimensional encodings (Dhulipala et al., NeurIPS 2024).

Maps a variable-size set of unit token vectors to ONE fixed vector such that
<fde_query(Q), fde_doc(D)> approximates Chamfer(Q, D) = sum_{q in Q} max_{d in D} <q, d>
(the MaxSim total). SimHash space partitioning (ksim random hyperplanes -> B = 2**ksim
buckets); per-bucket aggregation: SUM on the query side, MEAN on the doc side with empty
doc buckets filled from the Hamming-nearest non-empty bucket; optional per-bucket random
projection to dproj dims; `reps` independent repetitions concatenated, query side scaled
1/reps so the dot product averages over repetitions. All randomness derives from
(seed, rep) — encodings are deterministic and query/doc sides share partitions."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class FDEConfig:
    reps: int = 8
    ksim: int = 4
    dproj: int | None = 32
    seed: int = 0

    def dim(self, d_token: int) -> int:
        return self.reps * (2**self.ksim) * (self.dproj or d_token)


def _planes(cfg: FDEConfig, d: int, rep: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(cfg.seed * 100_003 + rep)
    return torch.randn(d, cfg.ksim, generator=g)


def _proj(cfg: FDEConfig, d: int, rep: int) -> torch.Tensor | None:
    if not cfg.dproj or cfg.dproj >= d:
        return None
    g = torch.Generator().manual_seed(cfg.seed * 100_003 + 50_021 + rep)
    return torch.randn(d, cfg.dproj, generator=g) / cfg.dproj**0.5


def _bucket_ids(x: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
    bits = (x @ planes.to(x.device, x.dtype)) > 0  # [N, ksim]
    weights = 2 ** torch.arange(planes.shape[1], device=x.device)
    return (bits.long() * weights).sum(-1)  # [N]


def _popcount_table(B: int, device) -> torch.Tensor:
    return torch.tensor([bin(i).count("1") for i in range(B)], device=device)


def _encode(tokens: torch.Tensor, cfg: FDEConfig, is_query: bool) -> torch.Tensor:
    t = tokens.to(torch.float32)
    d, B = t.shape[-1], 2**cfg.ksim
    blocks = []
    for rep in range(cfg.reps):
        ids = _bucket_ids(t, _planes(cfg, d, rep))
        agg = torch.zeros(B, d, device=t.device)
        cnt = torch.zeros(B, device=t.device)
        agg.index_add_(0, ids, t)
        cnt.index_add_(0, ids, torch.ones(len(ids), device=t.device))
        filled = cnt > 0
        if not is_query:
            agg[filled] /= cnt[filled].unsqueeze(-1)  # mean
            if (~filled).any():  # fill empties from Hamming-nearest non-empty bucket
                pop = _popcount_table(B, t.device)
                all_ids = torch.arange(B, device=t.device)
                ham = pop[all_ids.unsqueeze(1) ^ all_ids.unsqueeze(0)].float()  # [B, B]
                ham[:, ~filled] = float("inf")
                agg[~filled] = agg[ham[~filled].argmin(dim=1)]
        P = _proj(cfg, d, rep)
        blocks.append((agg @ P.to(t.device) if P is not None else agg).reshape(-1))
    out = torch.cat(blocks)
    return out / cfg.reps if is_query else out


def fde_doc(tokens: torch.Tensor, cfg: FDEConfig) -> torch.Tensor:
    """[T, D] real (non-padding) tokens -> [cfg.dim(D)] document encoding."""
    return _encode(tokens, cfg, is_query=False)


def fde_query(tokens: torch.Tensor, cfg: FDEConfig) -> torch.Tensor:
    """[T, D] query tokens -> [cfg.dim(D)] query encoding (scaled 1/reps)."""
    return _encode(tokens, cfg, is_query=True)
