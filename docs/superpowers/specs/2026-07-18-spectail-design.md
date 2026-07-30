# SpecTail: anisotropy-aligned head–tail quantization for visual late-interaction indexes

**Goal** (user, 2026-07-18): a maximally novel, purely post-hoc compression method that
beats the R1 study's tested frontier, primarily giving 128-d ColNomic (the Apache,
deployable encoder) a certifiable path beyond pool50's 2×. Destination: the ECIR 2027
paper (deadline Oct 5), if and only if it certifies.

## Motivation from the paper's own findings

1. Uncentered PCA wins because the anisotropic patches' *shared-mean / top-spectrum*
   component carries scoring signal (composition rule i; centering costs up to 10 pts).
2. Plain binarization keeps only `sign(x)` — it throws away exactly the head-spectrum
   magnitudes that finding (1) proves are load-bearing. Hypothesis: that is why ColNomic
   binary misses the margin (deficit 0.011) while retaining 97–98%.
3. The compression basis is checkpoint-intrinsic (RQ4) and ships with the checkpoint —
   so a *spectrum-aware bit allocation* inherits the same fit-free deployment story.

## Method

Per checkpoint, fit the full uncentered orthogonal basis V ∈ R^{d×d} (eigvecs of the
token second-moment matrix, descending eigenvalue order) on cached document tokens —
the same artifact family as the paper's PCA. Per document token x:

- rotate y = V^T x;
- **head** y[:h]: int8 with per-token absmax scale (2 B) — where the spectrum
  concentrates signal, keep magnitudes;
- **tail** y[h:]: 1-bit signs with one per-token mean-|·| scale (2 B) — where signal is
  isotropic, direction bits suffice;
- decode: concat, rotate back (V is orthogonal), ℓ2-renormalize; exact MaxSim as usual.

Bytes/token = h + (d−h)/8 + 4. For d=128: h=8 → 27 B (4.8×), h=16 → 34 B (3.8×),
h=32 → 48 B (2.7×) vs 130 B int8 full. Composes with pooling (pool50→ss16 ≈ 7.6×).

## Alternatives considered

- Centroid+residual coding (ColBERTv2-style): weaker novelty, more moving parts.
- Expanded binarization xb2 (rotate to 2d via two stacked orthogonal bases, 2d sign
  bits, decode E⁺ = Eᵀ/2): classic LSH flavor; **kept as a bake-off competitor** at the
  ss16 byte point (34 B), not as the headline.

## Evaluation plan (harness = existing offline engine, new MethodSpec fields)

1. the proprietary corpus in-domain grid, ColNomic: ss8/ss16/ss32, xb2, pool50→ss16 vs ledger baselines
   (full 0.866, pool50 0.860, binary 0.844, PCA64→PQ32 4×).
2. If ss{h} beats the byte-matched baselines: ViDoRe wide-19k certification run
   (2,419 q, δ=0.01 non-inferiority) + deep-ladder point + MMDocIR; ColEmbed variant
   (h=256 over PCA-256?) as generality check.
3. Inclusion bar for the paper: certifies ≥ ~4× on the wide tier (deficit < 0.01 at
   p=1e-4) — i.e. strictly extends ColNomic's certificate beyond 2×.

## Implementation

- `transforms.spectral_split_multivectors(embs, components, head)` (doc-side, fp
  emulation of the storage format, zero rows preserved — mirrors binarize/pq idiom).
- `MethodSpec.ss_path/ss_head` + `apply_doc_pipeline` branch (after pool, exclusive
  with pq/binary) + `bytes_per_page` case.
- `scripts/r1_spectral.py`: fits/caches the basis npz, builds specs, reuses
  `r1_grid.run_grid` verbatim. Runs on kajman (cuda), run dirs collector-compatible.

## Risks

- Head int8 may not be the binary-loss locus (hypothesis could fail) → bake-off decides.
- Page budget: adding a method to the paper costs ~12-15 lines; only pay if certified.


## Bake-off verdicts (2026-07-18, the proprietary corpus/ColNomic; full 0.866)

- Spectral head--tail (ss8/16/32): 0.852--0.857 — head-int8 loses to expansion at equal bytes.
- Anisotropy-matched directions HURT (a05 0.796, a10 0.139): sign bits need uniform
  angular coverage; orthogonal tiling is worth +1.8 pts over iid Gaussian.
- xb2 (fit-free, 34 B/token, 3.8x): 0.857; corpus-stable deficit ~0.008
  (the proprietary corpus/wide/MMDocIR 0.0085/0.0077/0.0080) — inside margin everywhere, certifies
  nowhere (wide p=0.095). Pareto-dominates pool50 on MMDocIR, PCA-64 on the proprietary corpus.
  Integrated into the paper as the design-space operator + §5.1 passage.

## Round 2: eigen-scaled Lloyd--Max scalar quantization (eq family)

eq{b} = b-bit Lloyd--Max per coordinate in the checkpoint eigenbasis, per-dim scale
sqrt(lambda_i) (checkpoint-intrinsic, ships with the basis), decode renormalizes so
NO per-token scale is stored: bytes = b*d/8 exactly.

the proprietary corpus r1: eq1 (16 B = binary's exact budget) 0.853 vs binary 0.844 — STRICT WIN at
equal bytes; eq2 (32 B) 0.857 = xb2 quality at fewer bytes; eq3 (48 B) 0.863,
deficit 0.0031 < pool50's 0.0056 at 3x fewer... at 48 vs 66 B — DOMINATES pool50.
Certification chain (wide19k + MMDocIR + 12 ladder points) running (eq_cert tmux).
