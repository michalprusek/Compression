## Readability review: "Already Compressed" (ECIR 2027), merged from 2 near-outsider readers × 6 sections

Source line numbers refer to `main.tex`. Macros are shown with their values where that helps.

> **Page budget, measured first.** `check_pages.sh` reports 12 body pages out of a limit of 12. Page 12 carries only about 24 lines of body text before the References heading (line 27 of about 46 non-empty lines), and references may run onto page 13. So the body is **not** full to the last line: there are roughly **15–18 lines of slack** on p.12, provided floats do not reflow. The plan below is still kept at net ≤ 0 using the cuts in §3C, so that slack stays in reserve. Run `check_pages.sh` after each batch, because the naive count has been wrong before.

---

## 1. Readability scores and the five worst places

The input does not state the scale; the scores below are as given, and higher means easier to read.

| Section | ir-phd | ml-eng | Mean |
|---|---|---|---|
| Abstract + Introduction | 2 | 2 | **2.0** |
| 2 Background | 2.5 | 2.5 | **2.5** |
| 3 Experimental Design | 2 | 2 | **2.0** |
| 4 Does the Head Spend the Budget? | 2 | 2.5 | **2.25** |
| 5 Stronger Codecs and Bytes per Page | 2 | 2 | **2.0** |
| 6–7 Transfer, Discussion, Conclusion | 2 | 2.5 | **2.25** |

**Where both readers got lost worst (both flagged each one as high severity):**

1. **The projection head is not defined until Sec. 3 (l.298).** The abstract (l.170), the intro (l.187, "head-less checkpoints") and Sec. 2 (l.277) all lean on it. Every reader met "head", "head-less" and "projected" dozens of times before learning what a head is. The title metaphors "spend the budget" and "headroom" are also never defined.
2. **Intro l.190–193: "Untested is where shipped visual late-interaction heads leave their checkpoints and whether it can be undone: …".** Neither reader could parse it. It also mixes the research gap with three findings and two undefined terms ("base layer", "directions kept").
3. **"What we find" (l.201–204) points to Fig. 1 but quotes all-corpus numbers.** The 0.048 does not appear in the figure, whose maximum is 0.038. The 0.01 margin and the word "certify" are defined only in the intro's last sentence (l.233).
4. **The Sec. 3 certification and family block (l.374–421).**
   - The calibration sentence uses "the corrected threshold 1.45×10⁻⁴" a paragraph before Bonferroni is defined.
   - "Certification" is used at l.322 before it is defined at l.376.
   - "Filed", "ledger", "probe cells", "hits", "unreleasable corpus" and "substrate-scoped" read like a lab notebook.
   - For "refuses 895", the reader cannot tell 895 of which total.
5. **Sec. 4 "Imposing a bottleneck" / "Trained or not?" (l.470–505).**
   - "Prefix ladders", "rung", "common crossing band, stated in usable-width units": the usable-width column was *removed* from Table 1, so this term now refers to nothing in the paper.
   - "At the test's 10⁻⁵ floor" attaches to the wrong noun.
   - The heading asks about trained vs untrained, but the paragraph argues width vs head.

Close runners-up: the Sec. 5 "The class is no buying guide" sentence (l.549–554: six models and six numbers in one sentence), and Sec. 6 l.585–589 ("Certificates at the margin turn on query count…"), which reads as if it contradicts the clean separation claimed just before it.

---

## 2. Glossary

"Def?" means defined at first use. Line numbers are first appearances. The last column is the one-line plain definition to place at first use.

| Term | First use | Def? | Plain definition to use there |
|---|---|---|---|
| late interaction | l.170 (abstract), l.179 | partly (l.179) | The retriever keeps one vector per token (for page images, one per image patch) and scores a page by matching each query token to its best patch. |
| patch vector | l.170 | no (l.180 partly) | The vector the model stores for one vision-transformer patch of a page image. |
| dense retriever / bi-encoder | l.170 / l.184 | no | Stores one vector per page and scores it with one dot product (about 8 KB per page here). |
| single-stage | l.181 | no | Retrieval with no second reranking pass; cut it, or say "without a reranker". |
| MaxSim | l.245 | formula only | Sum, over query tokens, of each token's best similarity to any patch of the page. |
| checkpoint | l.170 | no | One released set of model weights. Use this word only; not encoder, model or retriever. |
| backbone / hidden state | l.170 | no | The pretrained vision-language transformer / the vector it outputs for each token before any head. |
| **projection head** | l.170 | **no (l.298)** | A linear layer that maps each backbone hidden state (768–4,096 dims) to the shorter vector that is stored (128 or 320 dims). |
| **head-less** | l.187 | **no (l.302 as "backbone state")** | Stores the backbone hidden state itself; no head (Table 1 "1×"). Three checkpoints, all NVIDIA's. |
| projected | l.170 | no | Stores a head's narrower output. Eight checkpoints. |
| head reduction / fan-in | l.289, l.303 | yes, with jargon | How many times the head narrows the vector: input width ÷ stored width (ColNomic 3,584→128 = 28×). |
| stored width *d* | l.247 | yes | Number of dimensions in each stored vector. |
| post hoc | l.170 | **never** | Applied to the vectors after encoding, with no retraining. |
| compression budget / headroom | l.170 (title) | **never** | Budget: how much post-hoc compression a representation tolerates without losing quality. Headroom: what is left of it. |
| spend the budget | title, l.170 | no | The head's narrowing already uses up compression that post-hoc methods could otherwise have taken. |
| residual compressibility | l.207 | yes (dense) | How much further a checkpoint's own index can shrink; what a compression ratio measures. |
| storage efficiency | l.208 | yes (dense) | Bytes per page at a given quality. |
| int8 index / native index | l.170 / l.362 | l.363 | The uncompressed reference: one byte per dimension. It is the baseline for both size and quality. |
| deficit | l.289 (Table 1) | **no (l.432)** | nDCG@10 lost to compression (uncompressed minus compressed); negative means the compressed index scored higher. Use "loss" in prose. |
| nDCG@10 | l.170 | **never** | A 0–1 ranking-quality score that rewards putting relevant pages high in the top 10. |
| nDCG point | l.324 | no ("one point" l.380) | 0.01 nDCG@10. Define once and use consistently. |
| binarization / 8× | l.170 / l.202 | l.333 | Keep only each coordinate's sign: 1 bit instead of the int8 byte, so the index is 8× smaller. Queries stay at full precision ("asymmetric"). |
| sign code | l.189 | never | Replace with "binarized vector". |
| probe | l.230 | l.449 | The one fixed test applied to every checkpoint: 8× binarization. |
| operator / codec / recipe | l.186 / l.229 / l.170 | l.329 / never / l.360 | Operator: one compression method. Codec: say "stronger method". Recipe: one method (or composition) applied to one checkpoint. |
| token pooling (pool-*p*) | l.329 | yes | Merge similar patch vectors, keeping *p*% of them. |
| PCA-*k* (uncentered) | l.330 / l.356 | yes, too late | Keep *k* directions from PCA fitted without subtracting the mean. Centering removes a shared component that carries signal (up to −10 points). |
| eigen-coordinates / eigenbasis, λᵢ | l.334 | **forward ref (l.356)** | Coordinates in the uncentered PCA basis; λᵢ is the energy of direction *i*. |
| PQ | l.332 | yes | Split each vector into *M* pieces and store each piece as a 1-byte codebook index. |
| bin+*h* | l.334 | yes (uses eigen-coords) | Keep the *h* leading PCA coordinates at int8 and binarize the rest (Tomoro-8B bin+8 = 6.3×). |
| ResQ-*b* | l.338 | yes | Store the nearest of 1,024 centroids plus the residual at *b* bits per coordinate. The 10-bit centroid ID costs relatively more on narrow vectors. |
| EigQ-*b* | l.346 | yes, dense | Rotate into the eigenbasis, rescale each coordinate to equal spread, then store *b* bits per coordinate (8/*b*× smaller). |
| Lloyd–Max grid | l.348 | no | The quantization levels that minimize squared error for a unit Gaussian. |
| magnitude bits | l.527 | **never** | Bits beyond the sign that record how large a coordinate is. |
| rotated scalar quantizer / random rotation | l.279 | no | Rotate vectors so every coordinate looks alike (near-Gaussian), then round each coordinate. |
| prefix truncation / slice / ColEmbed-d128 | l.472 / l.473 / Table 2 | yes; **4 names** | ColEmbed with only its first 128 coordinates kept, then re-normalized. Call it **ColEmbed-d128** everywhere. |
| prefix ladder / rung | l.477 | **never** | A series of ever-shorter prefixes of one checkpoint / one width in that series. |
| crossing band / usable width | l.479 | **never; concept removed from Table 1** | Delete both terms (see P16). |
| bypass / bypassed index | l.193 / l.485 | l.484 | Re-embed while storing the hidden state the head reads instead of the head's output. |
| distractors | l.316 | yes | Pages added to grow the collection; judged for no sweep query, so presumed (not verified) irrelevant. |
| 92-query sweep | l.315 | **named at l.317 before introduction** | 92 fixed queries scored as the collection grows from 500 to 150k pages. Too few to certify. |
| nested (samples / ladder) | l.319 / l.325 | no | Each larger collection contains the smaller one. |
| minimum detectable effect / power | l.323 / l.323 | no | The smallest loss the query set can reliably detect: 2.6 points on the sweep, far above the 1-point margin. |
| non-inferiority certificate / certified | l.170 / l.376 | l.376 (dense) | Evidence that the mean loss is below the margin, not merely a failure to find a loss. |
| margin δ | l.170 | l.377 | 0.01 nDCG@10 (one point), fixed in advance. |
| sign flips | l.384 | yes, with metaphor | Subtract δ from each query's loss, flip signs at random 10⁵ times; *p* is the share of flipped means at least as low as ours. |
| hits | l.409 | no | Flips at least as extreme as the observed mean. |
| test family / Bonferroni family | footnote l.198 | l.407 (terse) | All 344 certification tests, corrected together at α = 0.05/344 ≈ 1.45×10⁻⁴. |
| certified under correction vs nominal | l.256 ("certified") | l.408, in parentheses | Under correction: passes at 1.45×10⁻⁴. Nominal: passes only at 0.05. |
| upper / lower bound, adj. | l.394 / Table 2 | l.394 ("inverting the test") | Upper bound: the smallest margin the recipe would pass (below δ = certified). Lower bound above δ: shown to lose more ($^{>}$ inferior). Adj. = Bonferroni-adjusted. |
| inconclusive / $^\dagger$ "ledger aggregate" | Table 2 caption | no | Unmarked: neither shown below nor above δ. †: loss logged but never tested. |
| ledger / filed / pre-registered | footnote / l.226 / l.369 | **never** | Filed *before* scoring = pre-registered; bare "filed" = recorded with a date in the artifact. 152 tests were filed *after* scoring, so do not replace globally. |
| p floor 10⁻⁵ | l.474 | no | The smallest *p* that 10⁵ flips can return. |
| Monte-Carlo resolution | l.420 | no | "the number of random flips". |
| clustered flips | l.521 | **never under that name** (l.419) | Flipping signs per slide deck or per source document instead of per query. |
| Holm | l.397 | no | A step-down multiple-testing correction; keep it in the supplement. |
| exchangeable labels, 1/165 | l.454 | no | If the three head-less labels fell at random on 11 checkpoints: 1/C(11,3). |
| matched backbones | l.226 | no | Checkpoint pairs on the same backbone, with vs without a head, from different vendors. |
| substrate / substrate-scoped / headline certificate / headline cell | l.368 / l.371 / l.370 / l.400 | **never** | Delete; say "on the int8 index only" and name the cell. |
| drift / doublings | l.611 | no | Growth of the loss with collection size / ≈3 halvings from 19k to 150k. |
| frontier | l.544 | **never** | Certified indexes that no other certified index beats on both bytes and quality. |
| class / group / split / divide | l.170 / l.466 / l.225 / l.575 | no | Use **head-less vs projected** only. |
| gold slide | l.312 | no | The slide a query was generated from; the only one counted as relevant. |
| candidate generation / rescoring | l.254 | no | A shortlist step followed by exact re-scoring; out of scope here. |

---

## 3. Merged rewrite plan

Items are ranked by readability gain within each batch. Δ is estimated in LNCS body lines (about 12–13 words per line, ±0.5). **Batch A (must-do)** is designed so it can be applied alone and stay page-neutral. Apply it, run `check_pages.sh`, then Batch B, then recheck.

### 3A. Batch A: must-do

**P1 · Abstract s2–s3 (l.170)** · Δ +1
Current: "We show that a projection head spends this budget before the index is built, by narrowing the stored vector, so headroom can be read off the checkpoint: whether it stores a head's output, and at what width. Every claim of harmlessness is a non-inferiority certificate at a margin of 0.01 nDCG@10 fixed in advance."
Rewrite:
> Many checkpoints end in a projection head, a linear layer that narrows the backbone's hidden state to a shorter stored vector. We show that this narrowing spends, before the index is built, room for post-hoc compression that the index would otherwise have, so the remaining headroom can be read off the checkpoint: does it store a head's output, and how wide is it? We call a compression harmless only if a one-sided non-inferiority test shows its mean loss is below 0.01 nDCG@10, a margin fixed in advance.

**P2 · Abstract s4 (l.170)** · Δ +0.5
Current: "Across eleven checkpoints … the three checkpoints that store their backbone's hidden state without a head lose at most 0.004 nDCG@10 under one-bit binarization, an eighth of their int8 index's bytes; the eight whose head … certify only 2.7–6.3× beyond their shipped index."
Rewrite:
> Across eleven checkpoints from six backbone families and three public corpora, the three that store their backbone's hidden state without a head lose at most 0.004 nDCG@10 when binarized to one bit per dimension, an eighth of their int8 index. The eight whose head has already narrowed that state lose 0.007 to 0.048, and no recipe we tested certifies them beyond 2.7–6.3× their shipped index.

**P3 · Abstract s5–s7 (l.170)** · Δ −0.5
Current: "Moving the bottleneck moves the tolerance: imposing one … on both size and quality. The binarization loss separates … up to 150k pages. The head predicts the class; only a certificate on the target corpus fixes the recipe."
Rewrite:
> Moving the bottleneck moves the tolerance. Cutting a head-less checkpoint to 128 dimensions removes its headroom. Bypassing the heads of three projected checkpoints restores it on ViDoRe, and in two cases the binarized head-free index is both smaller and better than the shipped uncompressed one. On every corpus, and up to 150k pages where tested, each head-less checkpoint loses less to binarization than any projected one. The head predicts the headroom; only a certificate on the target corpus picks the recipe.

**P4 · Intro: define the head once, and cut the gap sentence to the gap alone (l.186–193)** · Δ 0 (+2 for the definition, −2 for the removed findings)
Current: "NVIDIA, which ships all three head-less checkpoints, leaves part of this open: … still to be tested at 128~\cite{…}. That a sign code loses more on fewer dimensions is expected, its similarity error shrinking roughly as $1/\sqrt{d}$~\cite{…}. Untested is where shipped visual late-interaction heads leave their checkpoints … and bypassing three heads restores the headroom."
Rewrite:
> In eight of our eleven checkpoints a linear \emph{projection head} maps each backbone hidden state (768--4{,}096 dimensions) to the stored 128- or 320-dimensional vector; the other three are \emph{head-less} and store the hidden state itself. NVIDIA, which ships all three head-less checkpoints, reports from single-vector retrievers that binary quantization ``performs poorly when the embedding dimensionality is too small''~\cite{nemoretriever2025,colembed2026}, but did not test the 128 dimensions that six of our heads store. That is expected: binarization keeps only each coordinate's sign, and the error of the similarity it estimates shrinks roughly as $1/\sqrt{d}$~\cite{gao2024rabitq,bordes2023expand}. Untested is how much of the loss the heads of visual late-interaction checkpoints cause, and whether removing a head undoes it.

The three findings removed here (heads barely trained, the threefold direction effect, bypass restores) remain in Sec. 3, Sec. 4 and "One claim".

**P5 · Move the certificate definition up (to open "What we find", l.201; delete l.233–235 "Every test is a non-inferiority certificate … (\cref{sec:setup}).")** · Δ +1
Rewrite:
> Every test here is a non-inferiority certificate~\cite{sakai2025equiv,schuirmann1987tost} (\cref{sec:setup}): a \emph{recipe}, one compression method applied to one checkpoint, counts as \emph{certified} only when a one-sided test shows its mean nDCG@10 loss is below a margin $\delta=0.01$ fixed in advance, because failing to find a significant loss is not evidence of no loss.

**P6 · "What we find" claim, fixing the figure mismatch (l.201–204)** · Δ +0.5
Current: "A projection head spends … (\cref{fig:claim}, ViDoRe at 19k pages), through the width it leaves and the directions it keeps: the three head-less checkpoints lose at most \probeWideSlHi{} … and no 128-dimensional one loses less than 0.01."
Rewrite:
> A projection head spends a checkpoint's post-hoc compression budget before the index is built, through the width it leaves and the directions it keeps. Under $8\times$ binarization, one bit per dimension instead of the int8 byte, the three head-less checkpoints lose at most \probeWideSlHi{} nDCG@10 on any corpus and the eight projected ones \probeNarrowVidLo{} to \probeNarrowSlHi{}; no 128-dimensional one loses less than the margin. \Cref{fig:claim} shows ViDoRe at 19k pages.

**P7 · "Hence residual compressibility" (l.207–213)** · Δ 0
Rewrite:
> Less room to compress need not mean a larger index, because the head has already made the index small. We therefore keep apart \emph{residual compressibility}, how much further a checkpoint's own index can shrink (what a compression ratio measures), and \emph{storage efficiency}, the bytes per page at a given quality. The projected checkpoints certify less further compression, yet end at a fraction of the head-less checkpoints' bytes (\cref{sec:practical}). The first matters when the checkpoint is fixed (by quality, licence, or a collection already encoded with it) and to a provider deciding whether to ship a head; the second matters when choosing a checkpoint.

**P8 · "One claim, tested where it could fail" (l.225–233)** · Δ −0.5 (net of the sentence P5 deletes)
Current: "A split that follows the head could also follow … filed as predictions … width they cannot separate … for two of three small checkpoints (\cref{sec:practical})."
Rewrite:
> The gap between head-less and projected checkpoints could instead come from the backbone, the vendor, the width, the compression methods or the corpus. Pairs sharing a backbone rule out the backbone. Two interventions whose outcomes we pre-registered, cutting a head-less checkpoint to 128 dimensions and removing the heads of projected ones, rule out the vendor. Width cannot be separated from the head, because in released checkpoints the head is what narrows the vector (\cref{sec:checkpoint}). Stronger methods test whether the limit lies only in the standard ones (\cref{sec:practical}), and the same binarization test on three corpora and up to 150k pages tests the corpus (\cref{sec:corpus}). A practical consequence, so far on ViDoRe only: for two of the three checkpoints whose head we removed, the binarized hidden state is both smaller and better than the shipped index (\cref{sec:practical}).

**P9 · Sec. 2: split MaxSim from the byte formula, and gloss "post hoc" (l.243–250)** · Δ +1
Rewrite:
> A dense retriever stores one vector per page; a late-interaction retriever stores one per token, for page images one per patch. MaxSim lets each $\ell_2$-normalized query term vector $\mathbf{q}_i$ pick its best-matching patch vector $\mathbf{d}_j$ and sums these best matches, $S(Q,D)=\sum_{i}\max_{j}\langle\mathbf{q}_i,\mathbf{d}_j\rangle$. Every patch vector must therefore be stored: a page of $n_d$ patches of width $d$ at $b$ bytes per coordinate ($b=1$ for int8, $1/8$ for one bit) costs $n_d\cdot d\cdot b$ bytes. Width alone does not set size: the six 128-dimensional checkpoints differ more than twofold in patches per page (\cref{tab:models}). We keep tokenizer and resolution as shipped and compress only \emph{post hoc}, after encoding and without retraining.

**P10 · Sec. 2 deployment (l.253–258)** · Δ −0.5
Rewrite:
> We study collections of $10^2$ to $10^5$ pages, small enough to score every page exactly with MaxSim, so approximate search and reranking are out of scope. Compression here saves storage, which already matters at 150k pages, where ColEmbed's int8 index takes \gbWide\,GB and its binarized one 58\,GB. We score the compressed vectors directly: rescoring with full-precision vectors would mean keeping them, which saves none of these bytes (timings and a reranking baseline: artifact).

**P11 · Sec. 2 related-work paragraph (l.263–282)** · Δ 0 (this includes cut C8, the rotated-quantizer sentence moved to P21)
Rewrite:
> Index size has been the cost of late interaction since ColBERT~\cite{khattab2020colbert}. Text retrieval reduces it with residual quantization, pruning and bit-vector indexes~\cite{…}, or trains the model to retrieve from token matches alone~\cite{lee2023xtr}. ColPali brought late interaction to document images~\cite{…}; later models store 128 to 4{,}096 dimensions per vector~\cite{…}, and current benchmarks~\cite{…} evaluate them only at fixed corpus sizes. Post-hoc compression shrinks one factor of $n_d\cdot d\cdot b$: fewer vectors per page by pooling or pruning~\cite{…}, fewer dimensions~\cite{…}, or fewer bits per coordinate by scalar or vector quantization~\cite{…}. We do not vary bottlenecks trained into the encoder~\cite{…}. The closest studies report little or no loss at high compression ratios~\cite{…} but neither vary corpus size nor test \emph{non-inferiority}, that is, show that the loss stays below a margin fixed in advance. Two findings from self-supervised vision point our way, though neither was tested on a retrieval index: the representation before a projection head classifies better than the one after it~\cite{chen2020simclr}, and wider representations binarize nearly losslessly~\cite{bordes2023expand}.

Also rename the heading "Visual late interaction and its indexes" to **"Compressing late-interaction indexes"**.

**P12 · Sec. 3 Checkpoints + Table 1 caption (l.289, l.298–305)** · Δ +0.5 (the caption absorbs the "Its deficit column" sentence)
Paragraph rewrite:
> In \cref{tab:models} the \emph{head} is the linear projection from backbone hidden state to stored vector, read off the published weights. A \emph{head-less} checkpoint stores the hidden state itself (head reduction $1\times$); a \emph{projected} one stores the head's narrower output. \emph{Head reduction} is the head's input width over the stored width $d$ (ColNomic: 3{,}584 to 128, $28\times$). Most heads are barely trained. Only Tomoro's two are trained in full. Five are a base matrix, documented as a random initialization for four of them, plus a trained rank-32 update whose norm is 3--16\% of the base's. ColSmol's shipped head equals its random initialization (artifact). All eleven checkpoints run on ViDoRe and the slide corpus, eight on MMDocIR (\cref{tab:probe}), five at more than one size (\cref{tab:scale}).

Caption rewrite:
> Checkpoints by backbone family. $d$: stored width, also bytes per vector in the int8 index. Head reduction: head input width over $d$ ($1\times$: no head). $8\times$ bin deficit: ViDoRe nDCG@10 lost when each int8 coordinate is cut to its sign bit (as in \cref{tab:probe}). Patches: mean vectors per page. Below the rule: the interventions of \cref{sec:checkpoint}, ColEmbed-d128 and three heads bypassed. Checkpoints and licenses: artifact.

**P13 · Sec. 3 corpora and query sets (l.308–326)** · Δ +0.5 (with cut C7)
Rewrite:
> All data are public. ViDoRe~v3~\cite{vidore3}, the main corpus, has 2{,}419 human-judged English queries over 19k pages; MMDocIR~\cite{mmdocir2025} has 1{,}658 queries over 20{,}395 pages. The third corpus changes layout: \slidesPages{} slides from \slidesDecks{} financial and technical decks~\cite{realmmrag2025}. A VLM generated each of its \slidesQueries{} queries from one \emph{gold} slide and an LLM filtered them; they are not human-judged. Decks hold near-duplicate slides, yet only the gold slide counts as a hit. We use two query sets for two jobs. The \emph{sweep} isolates collection size: 92 queries and their relevant pages stay fixed while we add \emph{distractors}, pages judged for none of them and presumed, not verified, irrelevant (as in CoRECT~\cite{caspari2026corect}). Its seven sizes run from 500 to 150k pages. The four smallest are nested samples of ViDoRe's unjudged pages, each containing the previous one. The three largest, from 39k up, add MMDocIR and then US-government documents (govdocs1~\cite{garfinkel2009govdocs}) and are not nested. With 92 queries the sweep cannot certify: its median minimum detectable effect is 2.6 nDCG points (one point is 0.01 nDCG@10), far above the margin. Every certificate therefore uses the full query sets: all 2{,}419 ViDoRe queries at 19k, 40k and 150k pages, and all MMDocIR and slide queries. A separate, strictly nested 19k--150k ladder on the same queries gives the slope estimate of \cref{sec:corpus}.

**P14 · Sec. 3: define the eigenbasis before bin+h and EigQ use it (move l.356–358 to open "Compression operators", l.329–335)** · Δ 0
Rewrite:
> We evaluate four standard post-hoc operators, each shrinking one factor of $n_d\cdot d\cdot b$. Token pooling (pool-$p$)~\cite{…} merges similar patch vectors and keeps $p\%$ of them. PCA-$k$~\cite{…} projects each vector onto $k$ directions. We fit it \emph{uncentered}, on the eigenvectors of $\sum_j\mathbf{d}_j\mathbf{d}_j^{\top}$ (eigenvalues $\lambda_i$), because patch vectors share a large mean component that carries scoring signal; centering costs up to ten nDCG points. Product quantization (PQ)~\cite{…} splits a vector into $M$ subvectors and stores each as a one-byte codebook index. One-bit binarization keeps only each page coordinate's sign, while queries stay at full precision. Its variant bin+$h$ keeps the $h$ leading eigen-coordinates at int8 and binarizes the rest.

**P15 · Sec. 3: merge the two int8-reference statements, remove "substrate" (l.360–371)** · Δ −1
Rewrite:
> Operators compose in the order pool, project, quantize, and PQ tokens are re-normalized after decoding, because MaxSim scores are dot products and inflated norms would win. We cache embeddings in int8, not the fp16 the encoders emit, because the sweep holds up to 150{,}000 pages per checkpoint. This int8 \emph{native index} is the reference for both size and quality. A \emph{compression ratio} is native over compressed bytes, a conservative choice: against fp16 every ratio would double with no quality gained. Every \emph{deficit} compares a compressed index with the same checkpoint's native one. We report nDCG@10; recall@10 and MRR@10 agree (artifact). Does int8 change rankings? Per query, the Spearman correlation of page scores between int8 and full precision clears the pre-registered 0.999 for nine checkpoints but reaches only \parityQwen{} for ColEmbed and 4b-v2. Their ViDoRe binarization certificates at 19k also hold on fp16; their MMDocIR and ${\geq}40$k certificates rest on int8 alone.

**P16 · Sec. 3 criterion (l.374–393)** · Δ +0.5 (includes cut C1: calibration numbers condensed)
Rewrite:
> A usual test asks whether compression significantly hurts. With few queries it can find nothing even when the loss is real, so non-significance is not evidence of no loss. We therefore reverse the burden with a non-inferiority test~\cite{…}. Let $d_q$ be query $q$'s nDCG@10 loss from compression, positive when compression hurts. A recipe is \emph{certified} only if the data show its mean loss is below a margin $\delta=0.01$ (one nDCG point): we reject $H_0:\ \mathbb{E}[d_q]\ge\delta$ only when the observed mean is so far below $\delta$ that a true loss of $\delta$ would rarely produce it. We fixed the margin in advance. One point is small beside the spread of native quality across checkpoints (\cref{tab:storage}), but larger than the 0.3--1.2-point gaps between some of them, so a certified recipe can flip the order of two close checkpoints. Another margin would change how many recipes certify, not the head-less/projected split, which needs no margin: head-less checkpoints lose at most 0.004, projected ones at least 0.007. To compute $p$ we subtract $\delta$ from every query's loss, flip the signs at random $\battNperm{}$ times, and take the share of flipped means at least as low as ours~\cite{smucker2007significance}. The test is exact only for losses symmetric about zero~\cite{…}, which per-query nDCG differences are not. Simulating from the observed losses shows it wrongly certifies close to the intended rate, and a paired $t$-test and a studentized bootstrap agree except at the margin. At 92 queries the far tail is not calibrated, so the sweep never carries a corrected certificate (supplement).

**P17 · Sec. 3 bounds, sweep comparison, tail (l.394–404)** · Δ 0 (includes cut C2)
Rewrite:
> Each upper confidence bound in \cref{tab:probe} is the smallest margin the test would still pass; a bound below $\delta$ is a certificate at that bound's level. The mirror test, of $H_0:\ \mathbb{E}[d_q]\le\delta$, gives lower bounds, and one above $\delta$ shows the loss exceeds the margin ($^{>}$, inferior). On the 92-query sweep a conventional two-sided test finds no significant loss in \biteDeepNS{} of \biteDeepN{} compressed evaluations, yet the certificate refuses \biteDeepRef{} of those \biteDeepNS{}; the worst one the conventional test passes loses \biteWorst{} points (supplement). A certificate bounds the mean loss, not every query's. Binarized ColEmbed on ViDoRe is certified, yet \tailCeHurt\% of its 2{,}419 queries lose \tailCeMean{} on average while about as many gain \tailCeGain{} (supplement). Conversely, a refused certificate is not evidence of harm, only that the data cannot bound the mean loss below the margin.

**P18 · Sec. 3 family (l.407–421)** · Δ −1 (includes cuts C3, C4, C5)
Rewrite:
> Running many tests lets some certify by luck, so we correct all \battN{} tests of the \emph{family} jointly by Bonferroni. A recipe passing $\alpha=0.05/\battN{}\approx1.45\times10^{-4}$ is \emph{certified under correction}; one passing only $\alpha=0.05$ is \emph{nominally} certified. Each $p=(\text{hits}+1)/(B+1)$ over $B=\battNperm{}$ sign flips~\cite{phipson2010permutation}, so no $p$ falls below about $10^{-5}$. Margin and test were fixed after the sweep was first scored but before any family run. \regBefore{} tests were pre-registered before scoring (50 certify under correction) and \regAfter{} added after, among them EigQ, chosen from seventeen candidates on three checkpoints and held out on the other eight. Each added test tightens the threshold for all, so additions can only demote; the artifact dates each one. Outside the family are the three head-bypass tests, the sweep, and three losses logged without a test ($\dagger$ in \cref{tab:probe}), each above $\delta$. Flipping signs per slide deck or source document (\emph{clustered flips}) changes only verdicts at the margin (supplement), so \cref{tab:probe} prints the bounds, to four decimals where three would hide the decision.

**P19 · Sec. 4 opening + probe + results (l.431–458)** · Δ +0.5
Rewrite:
> Unless stated otherwise, numbers here are \emph{deficits} on ViDoRe at 19k pages (2{,}419 queries): uncompressed minus compressed nDCG@10, averaged over queries, where a negative value means the compressed index scored higher.
>
> \textbf{One test for every checkpoint.} The eight projected checkpoints of \cref{tab:models} have a head mapping 768--4{,}096 hidden dimensions to 128 or 320; the three head-less ones store the $\ell_2$-normalized hidden state itself. The \emph{probe} is $8\times$ binarization: each stored coordinate keeps only its sign. The claim fails if a projected checkpoint loses as little as a head-less one, or if two checkpoints sharing a backbone but not a head lose alike. The three head-less checkpoints lose $-0.001$ to $+0.002$ and are certified even after correction. The eight projected ones lose 0.007 to 0.038, and none is certified after correction (\cref{tab:models,tab:probe}). The evidence counts checkpoints, not queries: if the head-less label fell on three of eleven checkpoints at random, it would land on the three smallest losses with probability $1/\tbinom{11}{3}=1/165$ on ViDoRe and slides ($1/\tbinom{8}{3}=1/56$ on MMDocIR). This ranking alone is not causal, because all three head-less checkpoints are NVIDIA's and the corpora re-test the same models. The causal evidence is the two interventions below.

**P20 · Sec. 4 backbone contrast; delete the spectral-descriptor sentence (l.457–467)** · Δ −2
Rewrite (replaces l.457–464; delete l.465–467, which P31 keeps in Sec. 7):
> Backbone does not explain the split. ColEmbed and Tomoro-8B share the Qwen3-VL backbone; only Tomoro-8B adds a 320-dimensional head. ColEmbed is certified for $8\times$ binarization at $-0.001$. Tomoro-8B loses \tsEightBin{}, is not certified, and its largest certified reduction is $\tsEightHead\times$ (\cref{tab:storage}). The 4B pair, head-less 4b-v2 against Tomoro-4B, repeats the contrast. Both 320-dimensional heads land in between: after correction neither is shown below the margin nor above it (Tomoro-4B passes only nominally). Size does not explain it either: ColNomic-3B loses \cnbBin{}, in the projected range with its 7B sibling. Each pair was trained by different vendors, so these are matched comparisons, not interventions.

**P21 · Sec. 4 imposing a bottleneck (l.470–481)** · Δ −0.5
Rewrite:
> If the head spends the budget, a bottleneck imposed on a head-less representation must spend it too; the claim fails if the narrowed representation keeps its tolerance. We keep ColEmbed's first 128 coordinates and re-normalize, a bottleneck with no training (ColEmbed-d128). As predicted, the tolerance disappears. ColEmbed-d128 loses 0.047 under binarization, and the loss is shown to exceed the margin. Full ColEmbed loses $-0.001$, certified at $p\approx10^{-5}$, the smallest value $10^5$ flips can return. On MMDocIR the gap reappears (0.062 against 0.002). Only the kept coordinates changed. The loss grows gradually: on four truncation series cut ever shorter from fp16 embeddings (artifact), each shorter prefix loses more, apart from two dips of at most 0.0014 inside a 0.002 tolerance set in advance. Each series stays within the margin down to 640--1{,}024 dimensions and exceeds it at 320--512. A pre-registered prediction of where the series would cross the margin failed (artifact).

Author-verify: name the four series. There are only three head-less checkpoints, so readers cannot tell what the fourth is.

**P22 · Sec. 4 removing the head (l.483–493)** · Δ 0
Rewrite:
> The converse test removes a head. For ColModernVBERT, ColPali and ColSmol, three backbone families, we re-embedded queries and pages while storing the hidden state the head reads instead of its output, and changed nothing else. We pre-registered that each such \emph{bypassed} index would lose less to binarization than the shipped checkpoint; the claim fails if it does not. All three do, by more than required. Under $8\times$ binarization the loss falls from \preCmvbPar{} to \preCmvbPre{} (ColModernVBERT), \preCpPar{} to \preCpPre{} (ColPali) and \preCsPar{} to \preCsPre{} (ColSmol). The first two now lose less than any released head-less checkpoint. All three are certified at $\delta=0.01$ on 2{,}419 queries: they were tested outside the family, yet each $p$ clears its Bonferroni cutoff. Even uncompressed, the bypassed index scores \preQualLo--\preQualHi\% of the shipped index's nDCG@10, as late interaction over a frozen embedder's hidden states does~\cite{zhang2026smart}.

**P23 · Sec. 4 "Trained or not?" (l.495–505)** · Δ +0.5
Rewrite:
> \textbf{Head or width?} In released checkpoints a head always comes with a narrower vector, and often with its own backbone and vendor. Matched backbones rule out the backbone, and the interventions rule out the vendor, since each changes only what one checkpoint stores. That leaves width. At similar widths, head-less and bypassed vectors lose alike: ColEmbed reduced by PCA to 1{,}024 or 512 dimensions loses \pcaBinKilo{} and \pcaBinHalfKilo{}, and the 768- and 960-dimensional bypassed states lose \preCmvbPre{} and \preCsPre{}. What acts directly is width; the head matters because it is where released checkpoints lose width. Width is not the whole story. At $d=128$, ColEmbed-d128 loses 0.047, three times ColEmbed's top 128 PCA directions (0.015), which are fitted but not trained for retrieval. The six shipped 128-dimensional heads lose 0.011--0.038, ColSmol's random-initialization head among them at \preCsPar{}. Whether a trained head spends more than an untrained bottleneck of equal width on the same backbone remains open.

**P24 · Table 2 caption (l.437)** · Δ +1
Rewrite:
> Mean nDCG@10 lost to $8\times$ binarization (negative: the compressed index scored higher), with one-sided upper bounds, 95\% and Bonferroni-adjusted (adj.). A bound below $\delta=0.01$ certifies at that level. \textbf{Bold}: adj.\ below $\delta$, certified under correction; $^{n}$: only the 95\% bound below $\delta$ (nominal); $^{>}$: shown under correction to exceed $\delta$ (inferior); unmarked: inconclusive; $^{\dagger}$: loss logged, not tested; --: not run. Head: width after the head (none: head-less; prefix: ColEmbed-d128).

**P25 · Sec. 5 "Stronger codecs": result first, delete the closing duplicate (l.513–533)** · Δ −0.5
Rewrite (replaces l.513–533 entirely, including the section intro):
> \Cref{sec:checkpoint} found that a head spends much of the budget before any codec runs. This section asks whether a stronger codec wins it back, and how many bytes per page each final index takes.
>
> \textbf{Stronger codecs.} Projected vectors might only look hard to compress because the standard operators are weak. EigQ and residual quantization (ResQ) test this; the claim fails if either certifies $8\times$ under correction on a projected checkpoint. Neither does: extra bits per remaining dimension buy back part of the budget, not the dimensions the head removed. EigQ-3 ($2.7\times$), chosen on three of the eleven checkpoints and held out on the other eight, certifies under correction on all eight projected checkpoints, beyond the $2\times$ that pooling reaches. ColModernVBERT's EigQ-3 certificate holds on the pre-registered test but lapses under clustered flips. ResQ beats EigQ at equal bytes on \resqNarrowN{} of the eight, so part of the limit lay in the operators. But ResQ-1, its setting closest to $8\times$ ($\resqOneRatio\times$), certifies on none. Across all recipes the largest certified reduction is $4\times$ at width 128 on any corpus, and $\tsEightHead\times$ at width 320 (Tomoro-8B's bin+8). The controls (artifact) trace EigQ's gain to its magnitude bits, the bits beyond the sign that record each coordinate's size, and not to the eigenbasis. A random rotation certifies wherever EigQ-$b$ does, as expected once rotation makes every coordinate near-Gaussian~\cite{turboquant2025,rht2026}. On head-less checkpoints magnitude bits do not help: ResQ-1 loses \resqWideLo--\resqWideHi{} \emph{more} than plain binarization at nearly the same bytes.

**P26 · Table 3 caption (l.537)** · Δ +1.5
Rewrite:
> Index size and quality on ViDoRe at 19k pages (2{,}419 queries). Native: the checkpoint's uncompressed int8 index. Certified: the smallest tested index certified under correction against it ($\delta=0.01$). Deficit: native minus certified nDCG@10. Ratio: native over certified bytes. bin: sign bits; bin+8: 8 leading eigen-coordinates at int8, the rest binarized; EigQ-$b$: $b$ bits per rotated, rescaled coordinate. Bypassed rows: Native is the hidden state the head reads, not the shipped index; *: certified outside the test family.

**P27 · Sec. 5 final bytes (l.543–556)** · Δ −1.5 (includes cut C11, the ColPali 128-d sentence that repeats Table 2 and Fig. 1)
Rewrite:
> \textbf{Final bytes and quality.} A certified index lies on the bytes--quality \emph{frontier} if no other certified index at 19k is both smaller and better (plotted in the artifact). The projected checkpoints arrive already compressed by their head, so post-hoc codecs shrink them only \storNarrowRatioLo--\storNarrowRatioHi$\times$ further, to \storNarrowFinalLo--\storNarrowFinalHi\,KB per page (\cref{tab:storage}). The head-less ones shrink the full $8\times$ and still end larger, at \storWideFinalLo--\storWideFinalHi\,KB. So having a head or not does not pick a checkpoint. Of the head-less three, only ColEmbed's binarized index (\storCeBinKB\,KB) is on the frontier. NemoRet's and 4b-v2's are larger and worse than Tomoro-8B's bin+8 index (\storTsEightKB\,KB, \parTsHeadNdcg{}), which even beats ColNomic's \emph{uncompressed} index (\parCnFullNdcg{} at \parCnFullKB\,KB). A dense bi-encoder, Qwen3-VL-Embedding-8B~\cite{qwen3vlembed}, scores \denseWide{} with one 8-KB vector per page. That matches or beats the certified indexes of four projected checkpoints (ColQwen, ColPali, ColModernVBERT, ColSmol) with 6--13$\times$ fewer bytes.

**P28 · Sec. 5 bypass trade-off (l.558–570)** · Δ −0.5 (includes cut C20)
Rewrite:
> \textbf{The head-bypass trade-off.} A binarized $d$-wide hidden state costs $d/8$ bytes per token, fewer than the 128 of a 128-dimensional int8 vector whenever $d<1{,}024$. Against each shipped index, the bypassed binary index takes 75\% of the bytes and scores \headlessCmvbGain{} higher for ColModernVBERT, and \headlessCsPct\% of the bytes and \headlessCsGain{} higher for ColSmol. ColPali's scores \headlessCpGain{} higher at twice the bytes. Each gain is significant in a one-sided superiority test ($p\le2\times10^{-5}$, outside the family). Two limits apply. This beats the shipped heads, not learned compression in general. And the bypass is not strictly better: the certified projected index is smaller still, 40--50\% of the bypassed bytes on ColModernVBERT and ColSmol (19\% on ColPali), at lower quality.

**P29 · Sec. 6 new corpora (l.574–591)** · Δ 0
Rewrite:
> \textbf{New corpora.} If compression tolerance belongs to the checkpoint, a new corpus should not move a checkpoint from head-less to projected behaviour; the claim fails if a head-less checkpoint loses as much as a projected one on another corpus or at another size. Under $8\times$ binarization the two never overlap (\cref{tab:probe}): no head-less checkpoint loses more than \probeWideSlHi{}, and no projected one less than \probeNarrowVidLo{}. On MMDocIR, head-less checkpoints lose \probeWideMMLo--\probeWideMMHi{} and projected ones \probeNarrowMMLo--\probeNarrowMMHi{}; on slides, \probeWideSlLo--\probeWideSlHi{} and \probeNarrowSlLo--\probeNarrowSlHi. Every slide verdict was pre-registered before any slide was embedded (head-less certify $8\times$ under correction, projected do not), and every one came out as predicted. 4b-v2's has since dropped to nominal, because each added test tightens the threshold. A second prediction, that every projected checkpoint would certify EigQ-3 on slides, held only in part (supplement). Losing a certificate need not mean losing quality. On MMDocIR the head-less checkpoints stay nominally certified, but with 1{,}658 queries their adjusted bounds reach the margin (0.0100--0.0102), so none keeps its corrected certificate. Ten recipes on released checkpoints lose even a nominal certificate between ViDoRe and MMDocIR. Apart from pooling, though, every recipe certified at 19k with a deficit of at most \bufferB{} stays at least nominally certified on MMDocIR and at 150k.

**P30 · Sec. 6 larger collections (l.604–615)** · Δ −1.5 (includes cuts C14 and C15, the sweep drift bound and the distractor sentence)
Rewrite:
> \textbf{Larger collections.} To see whether the loss grows with collection size, we keep all 2{,}419 ViDoRe queries and add distractors, to 150k pages for three checkpoints and to 40k for two more (\cref{tab:scale}). Each size is compared with its own uncompressed int8 index. From 19k to 150k the task gets slightly harder: uncompressed nDCG@10 of ColEmbed, ColNomic and ColQwen falls by 0.007--0.009, and ColQwen's 0.010 in \cref{tab:scale} is rounding. Their loss under binarization moves by less than 0.003. No recipe tested at every size its checkpoint reached changes its corrected verdict. The one change is uncorrected: ColNomic's EigQ-1 loses its nominal certificate at 150k, still inside the margin (supplement). Seeing no trend does not show there is none, so we bound it. We regress each query's deficit on $\log_2$ size along the nested 19k--150k ladder; the one-sided 95\% upper bound on the slope, times the ${\approx}3$ doublings, caps the growth at \driftCeil{} nDCG points (0.0032 nDCG@10) for the worst of eleven recipes over three checkpoints (supplement; the 92-query sweep bounds it only loosely).

**P31 · Sec. 7 practitioner + mechanism (l.625–646)** · Δ 0
Rewrite:
> \textbf{For the practitioner.} First check the published weights for a projection head (\cref{tab:models}). A head-less checkpoint's index can be binarized to an eighth of its int8 bytes. This is certified under correction on ViDoRe and slides (4b-v2 only nominally), and nominally on MMDocIR. A projected checkpoint certified at most \storNarrowRatioLo--\storNarrowRatioHi$\times$ further, and only with EigQ, ResQ or bin+$h$, not with pooling, PCA or PQ. Re-embedding it without the head and binarizing is worth a trial (\cref{sec:practical}). Then compare candidates by quality at their final bytes per page (\cref{tab:storage}), with the 8-KB dense index as the baseline to beat. Always certify the choice on the target corpus, because our predictions of where tolerance ends failed. The rest are heuristics from our settings: re-certify after moving to a new corpus or growing tenfold, first for pooling and for any recipe that lost more than \bufferB{}. \textbf{For the provider}, a head is a compression decision made for the user: release the hidden state the head reads beside the projected output, and report bytes per page next to quality.
>
> \textbf{A tentative mechanism.} Binarization keeps one sign per coordinate, so each coordinate adds a noisy vote to the similarity. After a random rotation the error of that similarity shrinks roughly as $1/\sqrt{d}$~\cite{gao2024rabitq}, because more coordinates give more votes to average. If our unrotated codes behave alike, a head that keeps 128 or 320 dimensions leaves few votes, and a hidden state of hundreds to thousands leaves many. Width alone does not explain why the six 128-dimensional heads lose 0.011--0.038 (\cref{sec:checkpoint}), so how many dimensions actually carry signal likely matters too, as for dense embedders~\cite{…}. This is a hypothesis, not a tested mechanism. Our pre-registered spectral descriptor, the share of eigendirections holding 90\% of token energy, did not separate head-less from projected checkpoints (it failed on a checkpoint added later; artifact). We also do not isolate the mechanism, for example by removing the mean direction before binarizing.

**P32 · Conclusion: fix the fidelity problem (l.665–668)** · Δ +1
Current: "The width a head leaves, and the directions it keeps, predict how far a checkpoint can be compressed". This overclaims, because the pre-registered directional predictor failed.
Rewrite:
> A projection head narrows the stored vector and so spends compression headroom before the index is built. Head-less checkpoints lose at most \probeWideSlHi{} nDCG@10 when binarized to an eighth of their bytes, while projected ones certify at most \storNarrowRatioLo--\storNarrowRatioHi$\times$ under any recipe tested. Cutting a head-less checkpoint to 128 dimensions removed its headroom, and bypassing three heads restored it on ViDoRe. The loss varies less across corpora and collection sizes than across checkpoints. Whether a checkpoint stores a head's output, and at what width, predicts its headroom; which directions it keeps changes the loss but yielded no predictor, so only a certificate on the target corpus selects the recipe.

**P33 · Naming consistency (global)** · Δ 0
- Use **checkpoint**, not encoder, model or retriever.
- Use **loss** in prose; keep Deficit as the column name, defined once as the same thing.
- Use **ColEmbed-d128**, not slice, the prefix or prefix-truncated.
- Use **head-less / projected**, not class, group, split or divide.
- Replace "filed" per instance: "pre-registered" only where it happened before scoring.
- Use **under correction / nominal**, glossed again in every table caption.

**Layout fixes (Δ 0):**
- In Fig. 1 the Tomoro-8B label overprints the dashed margin line, and the margin annotation runs to the plot edge.
- The footnote has a double space before "are at" (visible on p.2).
- Table 4 floats into the middle of the l.589–591 sentence on p.10–11; use `[t]` or move the table.

### 3B. Batch B: optional (do after the A check)

| ID | Where | Change | Δ |
|---|---|---|---|
| B1 | Fig. 1 caption l.218 | "One dot per released checkpoint (ViDoRe, 19k pages): nDCG@10 lost when its int8 index is binarized to one bit per dimension ($8\times$ smaller), against stored width $d$. Blue: no projection head; orange: with one; dashed: margin $\delta=0.01$. Every orange dot lies above every blue one." | +1 |
| B2 | Sec. 2 CoRECT l.284 | "…but it compares methods rather than certifying how far one checkpoint can be compressed, and it calls a method safe when no significant difference is found, a bar that a small or noisy query set clears easily. Other efficiency comparisons run no test and call small average losses near-lossless~\cite{…}. IR work on power, multiple testing and equivalence testing~\cite{…} supplies the alternative, showing the loss is below a margin; the closest design applies a two-sided $\pm0.05$ equivalence test to pruned text ColBERT~\cite{…}, and ours is one-sided at 0.01." Also change "bite harder" → "hurt more: in larger collections more wrong pages can outscore the right one by chance". | +1 |
| B3 | Sec. 3 ResQ l.340–343 | "The centroid only helps reconstruct the vector; it does not pre-select pages. Its 10-bit index is a fixed overhead that matters only for narrow vectors: at $K=1024$ a vector costs $\lceil\log_2K\rceil/8+bd/8$ bytes, so at $d=128$ ResQ-2 compresses $\resqRatio\times$ and ResQ-1 $\resqOneRatio\times$, against $4\times$ and $8\times$ at $d=4{,}096$." | 0 |
| B4 | Sec. 3 EigQ l.346–353 | "…divides coordinate $i$ by $\sqrt{\lambda_i}$, its root-mean-square size, so all coordinates share one scale, then stores each in $b$ bits on the Lloyd--Max grid~\cite{…}, the mean-squared-error-optimal levels for a unit Gaussian. … EigQ-$b$ compresses $8/b\times$: EigQ-1 $8\times$ (as binarization), EigQ-2 $4\times$, EigQ-3 $\approx2.7\times$." | 0 |
| B5 | Sec. 7 limitations l.652–662 | Split the semicolon chains. Replace "changes distractor domain" with "its distractors switch to MMDocIR and government documents". Replace "conditional on the judgments available" with "distractors are presumed irrelevant without judgment and slide queries are machine-generated". Replace "only shipped heads" with "so our comparison is with the shipped heads, not learned projections in general". | +0.5 |
| B6 | Intro footnote l.197 | "Code, a log of every run, pre-registration files, all \battN{} tests with per-query scores, table scripts and a statistical supplement…" | 0 |

### 3C. Line ledger

The totals are estimates. Only `check_pages.sh` decides.

| Batch A additions | Δ | Cuts that pay (inside Batch A) | Δ |
|---|---|---|---|
| P1 +1, P2 +0.5, P5 +1, P6 +0.5, P9 +1, P12 +0.5, P13 +0.5, P16 +0.5, P19 +0.5, P23 +0.5, P24 +1, P26 +1.5, P32 +1 | **+10** | P3 −0.5, P8 −0.5, P10 −0.5, P15 −1 (C6: duplicate int8 reference), P18 −1 (C3–C5), P20 −2 (duplicate spectral sentence), P21 −0.5, P25 −0.5 (duplicate closer), P27 −1.5 (C11: duplicate of Table 2), P28 −0.5, P30 −1.5 (C14, C15: duplicates) | **−10** |
| (P4, P7, P11, P14, P17, P22, P29, P31: 0) | | **C25: Fig. 1 `0.93\linewidth`→`0.85\linewidth`** (the plot has vertical whitespace) | **−2** |
| **Batch A net** | | | **≈ −2** |
| Batch B | **+3.5** | Existing slack on p.12 (measured, §0) | **≈ −15** |

Fallback if a batch overflows: drop B1 and B2 first, then the calibration sentence in P16 (move it to the supplement, −1). Do not cut P5, P24 or P26, because those are what let a reader decode every later number.

**Author-verify before applying (not resolvable from the sources):**
- "the 8-KB dense index being the floor" (l.631): does it mean a floor on bytes, or a quality baseline to beat? P31 assumes a baseline.
- The EigQ control "spend the bytes on more sign bits" (l.352): the two readers read it differently (extra sign bits of more coordinates, or sign bits instead of magnitude levels).
- "four prefix ladders" (l.477): name the four.
- ColSmol bypass gain: `\headlessCsGain` = 0.014, but Table 3 gives 0.479 − 0.464 = 0.015. This is probably rounding of unrounded values; state it or align.

---

## 4. Style rules for this paper

1. **Sentence length:** at most 25 words (hard ceiling 30). If a sentence needs a colon and a semicolon, split it.
2. **One claim per sentence.** A result, its mechanism, and its caveat go in three sentences, in that order.
3. **At most two numeric quantities per sentence.** A range counts as one. More than that goes in a table, or into parallel short sentences ("On MMDocIR … ; on slides …") with every range labelled.
4. **At most one semicolon per sentence**, and never to chain a new subject.
5. **Define at first use, in the same sentence or the one before.** Plain words first, symbol second. No forward references for definitions (eigenbasis, certified, Bonferroni, deficit, sweep).
6. **One name per object** (see P33). Metaphors ("budget", "headroom", "spend") are defined once in the intro and never extended ("divide", "class", "buying guide", "frontier" without a gloss).
7. **Caveats after the claim, as their own sentence.** Never put a caveat in parentheses in the middle of a claim. Provenance tags (artifact) and (supplement) go only at the end of a sentence.
8. **Paragraph openers state the question in plain words.** A sentence like "The claim fails if …" follows the question; it does not replace it.
9. **Banned lab-notebook words in the body:** filed (unless it means pre-registered before scoring), ledger, probe cell, refuses, waves through, reads … as, substrate(-scoped), headline cell/certificate, crossing band, usable width, lapse, rung, lineage, binds, Monte-Carlo resolution.
10. **Units:** write losses as nDCG@10 decimals. When "points" is used, give the conversion at first use per section (one point = 0.01).
11. **Every caption stands alone:** corpus, collection size, query count, the reading rule (bound below δ = certified), and every symbol and abbreviation used in the table.
12. **Tense:** present tense for results and definitions; past tense only for what was done (re-embedded, pre-registered).
13. **Prefer verbs over noun piles.** Write "the Spearman correlation between int8 and full-precision page scores", not "per-query page-score Spearman of int8 against full precision".