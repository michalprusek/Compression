# Project notes — everything the paper does not carry

`PAPER_LOG.md` is the narrative of the ECIR submission: what it claims, every round of revision,
and where each number comes from. **This file is its complement.** It records the decisions and
verdicts from the wider project — the retrieval-stack study the compression paper grew out of —
plus the operating rules that are not derivable from the code.

Written 2026-09-09 by reconciling the assistant's durable memory against the tree. Append rather
than rewrite; the trail is the value.

The proprietary in-domain corpus that motivated the original study is referred to throughout as
*the in-domain corpus* and is never named. Its runs and reports are not in this repo and no
result here depends on it.

---

## 1. Two phases, one repo

| phase | question | where the evidence lives |
|---|---|---|
| **Retrieval stack** (2026-06 → 07) | what should a production visual-document RAG actually run? | `runs/` (pre-`r1_` directories), this file |
| **Compression paper** (2026-07 → ) | how far can a late-interaction index be compressed, and is that a fact about the corpus or the checkpoint? | `PAPER_LOG.md`, `runs/r1_*`, `paper/` |

The second grew out of the first: the stack study picked a multi-vector retriever, which made its
index size the operational problem, which became the paper.

---

## 2. Retrieval-stack verdicts (settled — do not re-open without new evidence)

**Images beat text for retrieval, everywhere, by 5–7 nDCG points.** Rendering parsed text back to
an image recovers about 70% of the gap, which says the gain is largely layout, not pixels as such.
The best dedicated text encoder (Qwen3-Embedding-8B, 0.489) loses to the same VL model reading text
(0.538), which in turn loses to it reading images (0.585).

**The reranker is the single biggest lever, not the retriever.** VL-image + reranker reaches 0.653,
+5.4 over the retriever alone, and beats the strongest late-interaction checkpoint while staying
Apache-2.0. The reranker reads text and images equivalently, so rerank the *parsed text* — it is
far cheaper per pair.

**Late interaction and reranking are complementary axes, not substitutes.** Under a 4-second
latency budget the hybrid wins at every matched depth: late-interaction → rerank at depth 10
(0.488, 3.2 s) beats bi-encoder → rerank at depth 14 (0.471, 3.5 s) on quality, recall and latency
together. The reranker gains more on the richer shortlist.

**Generation is the exception: text context beats image context** (1.287 vs 1.182, p = 0.022, at a
fixed top-5). The mechanism is comprehension, not caution — the confidently-wrong rate splits 9.5%
for images against 4.2% for text (McNemar p = 0.002) while abstention rates are statistically equal
(p = 0.63). A hybrid image+text context scored best in absolute terms (1.348) but only +0.058 over
text at p = 0.066, which does not justify 3.5× the tokens. **Production is text-only context.**
This is consistent with the literature but condition-dependent; see the deep-research note.

**Parsers, at full corpus scale:** NV-Ingest 0.538 > Unstructured hi-res 0.530 (significant second)
> Docling 0.509 > MinerU 0.466. An earlier finance-only result that put Unstructured first did
*not* generalize — it was domain-specific, and that is the lesson worth keeping. Use Unstructured
hi-res as the best self-run parser, Docling-fast when speed matters.

**Adaptive K: adapt on the reranker, never on the cosine.** No shape-only method (Otsu, gap,
Adaptive-k, TAA-k) beats a fixed k at matched mean-k on cosine scores; where they look better they
are simply choosing a larger k while precision collapses. Otsu on cosine is pool-dependent
(k ∝ pool size). The reranker's scores are bimodal, which is what makes a cutoff meaningful there.
For the cosine shortlist use a z-threshold at mean + 2σ, or just fixed top-50 for the same recall.

**No chunking, and no BM25 hybrid.** Page-level benchmarks are validated unchunked (ViDoRe v3's own
paper says chunking within pages did not help), MaxSim already performs implicit sub-page matching,
and a BM25 hybrid measured *negative* on the in-domain corpus.

---

## 3. Things that were tried and did not work

Recorded so nobody spends the compute twice.

- **MUVERA fixed-dimensional encodings** were cut from the paper. They fail or survive *by encoder*:
  total collapse for the 4096-dimensional wide checkpoint (0.82 at 500 pages to 0.07 at 19k, even
  with 20 re-scored candidates), graceful for a 128-dimensional one. The mechanism is
  candidate-window starvation — gold-in-top-100 falls from 0.96 to under 0.1 by 8k pages.
- **Centering the PCA basis** costs up to ten nDCG points. These patch vectors share a large mean
  component that carries scoring signal. Centering is the trap; Matryoshka-style truncation is not.
- **"The basis fit saturates at about two pages"** was wrong and was corrected. The default is 200
  pages, and the fit unit is *tokens*, not pages — one page certifies for only 7 of 10 draws on the
  weakest checkpoint.
- **A LoRA adapter can be silently inert.** `transformers` 5.x renamed the Qwen2.5-VL decoder
  `model` → `language_model`, so every adapter key saved under 4.49 naming landed unexpected and
  PEFT re-initialised `lora_B = 0`, making ΔW zero. Every run before the fix measured the *base*
  model while reporting the adapter. The fix re-injects the checkpoint with remapped keys and
  asserts `sum|lora_B| > 1` permanently. **Any adapter path needs a liveness assertion, not a
  successful load.**

---

## 4. Licensing, which drove model choice

Most state-of-the-art visual retrievers are non-commercial: the strongest wide checkpoint is
CC-BY-NC-4.0, ColQwen2.5 and jina-v4 inherit the Qwen Research License. **ColNomic-embed-multimodal
is the only Apache-2.0 late-interaction model found**, which is why it is the production pick and
why the paper takes care to span licences. Qwen3-VL-Embedding and -Reranker are Apache-2.0.

---

## 5. Operating rules

**The GPU host.** `/home` is NFS and shared — never put a venv, a cache or a dataset there. Envs
live on the machine's local disk behind the `act` helper, and `UV_CACHE_DIR` must sit on the *same*
filesystem as the envs or `uv` silently copies instead of hard-linking. Big data goes to the local
disks. Before computing, check `nvidia-smi` and `who`.

**Liveness by recorded pid, never by process name.** `pgrep -f <name>` sent through an SSH command
matches *its own command line*, so it reports a job as running that never started — and a `pkill`
built the same way kills the remote shell before the launcher runs. This project has been bitten in
both directions. Write a pidfile, check `kill -0`, and if a pattern is unavoidable bracket it
(`[_]c40`).

**After any Overleaf pull, diff LaTeX construct counts before trusting the file.** One co-author
round-trip silently stripped the backslash from seven `\,` thin spaces, reduced two opening quotes
to single backticks, and replaced three `numbers.tex` macros with hand-typed literals. None of that
changes a macro name, so nothing goes undefined and the page gate stays quiet. Count `\,`,
`` `` ``/`` '' ``, `$`, `\cite`, `\cref`, `{,}`, and **which macros are still referenced** — three
macros leaving the used-set is what exposed the literals. Expect the page budget to move too: in
LNCS, fragmentation costs far more than prose (twelve added paragraph breaks cost about a page,
while 623 added characters cost a fifth of one).

**Never delete scripts by reference count.** `_c37_widening.sh` produces the converse manipulation,
which is the paper's claim (i), and nothing in the tree names the file — `PAPER_LOG.md` calls it
"C37". Validate any such detector against a known positive before it removes anything.

**What may be deleted, and when.** The HuggingFace cache went on 2026-09-09 (164 GB, every byte
re-downloadable). Everything else stays until the **2026-12-07 notification**, because the review
round and a possible rebuttal are still ahead and the battery, the ledger and the per-query exports
are all rebuilt from `runs/`. One item never comes back at any price: the ColEmbed
flash-attention index, which the paper itself states cannot be reproduced — its SDPA twin scores
0.6348 against the published 0.6349, so it is a different substrate, not a replacement. The
distractor pool (459 GB) is the only large item that could be recomputed, at about a GPU day, and
it is the substrate of every 40k and 150k number. A request to "clear everything, we're done" is
worth checking against the calendar before acting on it.

**Every reported number is regenerated by a script from one clean tree.** A fit file was overwritten
once here and cost a published row its reproducibility, which is why fitted codecs now carry their
provenance *inside* the npz rather than in the filename or a sidecar.

---

## 6. Where things are

| what | where |
|---|---|
| paper narrative, every round, every number's origin | `docs/PAPER_LOG.md` |
| deep-research notes (parsers, novelty, mock reviews) | `docs/research/` |
| design specs for the compression study | `docs/superpowers/specs/` |
| the result ledger | `runs/r1_frontier.csv` |
| the certification battery and its per-query exports | `runs/r1_cert/` |
| pre-registrations with OpenTimestamps proofs | `runs/r1_cert/PREREGISTRATION_*.md{,.ots}` |
| reviewer-facing reproduction map | `README.md` |
| the anonymous artifact builder and its refuse-list | `scripts/make_anon_artifact.sh` |
