# Item I — literature verification (2026-09-30)

Every candidate was checked against retrieved full text (Asta snippet search, the Semantic Scholar
batch lookup) or the live page (WebFetch). Bib entries are in `refs_add.bib`, in refs.bib's style.
The body is at 12/12 pages, so only four new entries are marked must-add.

## Verdicts

| # | Source | Verdict | Exact evidence (location) | Decision |
|---|---|---|---|---|
| 1 | Bordes et al. 2023, arXiv:2304.05369 | **VERIFIED** | §"Wider representations are binarizable": "when using a representation size of 2048, the performances decrease significantly when binarizing the representation. In contrast, when using a wider representation, the performances between the binarized and continuous representation are extremely close." SimCLR, 2048 vs 32768; SSL classification probes only. | **MUST** `bordes2023expand` |
| 2 | SimCLR, arXiv:2002.05709 (ICML 2020) | **VERIFIED** | §4.2: "the layer before the projection head, h, is still much better (>10%) than the layer after, z = g(h), which shows that the hidden layer before the projection head is a better representation than the layer after." | **MUST** `chen2020simclr` |
| 3 | HF blog, Shakir/Aarsen/Lee, 2024-03-22 | **VERIFIED** | Binary retention: e5-base-v2 (768-d) "74.77%", mxbai-embed-large-v1 (1024) "96.45%", all-MiniLM-L6-v2 (384) "93.79%". "On e5-base-v2, we observe the effect of dimension collapse, which causes the model to only use a subspace of the latent space; when performing the quantization, the whole space collapses further, leading to high performance losses." | **MUST** `shakir2024binaryquant` |
| 4 | jina-embeddings-v5-text, arXiv:2602.15547 | **VERIFIED** | §5.3.4 "GOR Loss and Quantization Robustness": "Without L_GOR, performance degrades over 50% more on both MTEB and RTEB benchmarks, from -1.90 to -3.08 on MTEB and from -2.51 to -3.92 on RTEB. This robustness was the goal of GOR regularization: Ensuring fuller use of the available dimensions in embedding space". | **MUST** `akram2026jinav5` |
| 5 | HAKARI-Bench (in bib: `hakaribench2026`) | **VERIFIED** | App. F.4: "the correlation between binary degradation and dimension is weak (+0.32), and at the same 384 dimensions mE5-small is −35.8 vs … all-MiniLM-L6-v2 −4.4 … That is, binary robustness is determined by training characteristics, not size or dimension." | **MUST re-use** (already in bib; add to the mechanism sentence) |
| 6 | RaBitQ (in bib: `gao2024rabitq`) | **VERIFIED** | §3.2.2: "it guarantees an error bound of O(1/√D) … it is impossible in theory for a method to provide a bound which is tighter than O(1/√D) … RaBitQ's error bound is sharp". | Already cited in the new mechanism paragraph (main.tex ~l.611); no new entry |
| 7 | BGE-M3, arXiv:2402.03216 (Findings ACL 2024) | **VERIFIED, and it does not contradict the paper** | §3.1 "Multi-Vector Retrieval": "utilizes the entire output embeddings … where W_mul ∈ R^{d×d} is the learnable projection matrix." BGE-M3 therefore HAS a trained head. It is square (no width reduction) and text-only. | **REJECT** as a Limitations change. "The only vendor we know shipping head-less ones" stands, because BGE-M3 is not head-less. It is a candidate future control: a head with 1× reduction. |
| 8 | Vespa ColPali blog, Bergum 2024-09-20 | **PARTLY VERIFIED; the earlier summary was wrong** | DocVQA nDCG@5: float-float 52.4, binary-binary (hamming) 49.5, binary + float re-ranking 51.6; "The drop from 52.4 to 51.6 is a small price to pay". The 51.6 **includes float re-ranking**. Pure binary is −2.9. Neither setting is our asymmetric scoring. | NICE `bergum2024vespacolpali`, only if the related-work sentence says "with float re-ranking" |
| 9 | SMART, arXiv:2605.24938 | **VERIFIED** | Late interaction over a frozen Qwen3-VL-Embedding's hidden states improves visual-document retrieval; a linear readout adds ~1 pt. Quality only; no compression. | NICE `zhang2026smart`, in the §4 "Removing the head" paragraph |
| 10 | Guillotine Regularization, arXiv:2206.13378 (TMLR 2023) | **VERIFIED** | Abstract: "using this network on downstream tasks but with its last few projector layers entirely removed … more than 30 percentage points can be gained that way." | NICE `bordes2023guillotine` (redundant with SimCLR if space is short) |
| 11 | Jing et al., arXiv:2110.09348 (ICLR 2022) | **VERIFIED** | "The dimensional collapse in representation space happens when the model is trained without a projector. Thus, the projector prevents the collapse in the representation space." | REJECT for space. The HF blog already cites it for the collapse mechanism. |
| 12 | Xue et al., arXiv:2403.11391 (ICLR 2024) | **VERIFIED** | "lower layers tend to have more normalized and less specialized representations … lower layers learn features that are completely absent in higher layers." | REJECT for space (theory for SSL classification) |
| 13 | Charikar SimHash, STOC 2002, DOI 10.1145/509907.509965 | Metadata verified (pp. 380–388); no snippet needed | — | REJECT: RaBitQ already carries the O(1/√D) argument |
| 14 | Lakens 2017, SPPS 8(4):355–362, DOI 10.1177/1948550617697177 | Metadata verified | — | REJECT: the paper already cites Schuirmann, Wellek and Sakai for equivalence testing |
| 15 | Bi-ColBERT, AACL 2022, DOI 10.18653/v1/2022.aacl-short.14 (pp. 102–108) | **VERIFIED, but mis-described earlier** | Binarization of pretrained ColBERT with "semantic diffusion" and a gradient estimator for the sign function. This is **learned** binarization on MS MARCO, not training-free post-hoc binarization. | REJECT (a different setting; the related work already covers bit-vector indexes) |

## Proposed sentences (≤ 25 words each)

**S1 — MUST. Location: §2 "Visual late interaction and its indexes", after the sentence ending "…do not sweep corpus size or test non-inferiority."**
> In self-supervised vision the pre-projection layer is the better representation~\cite{chen2020simclr}, and wider representations binarize nearly losslessly~\cite{bordes2023expand}; neither was tested on retrieval indexes.

(24 words.) Positions the novelty: the mechanism is anticipated for SSL probes and untested in retrieval.

**S2 — MUST. Location: the new mechanism paragraph ("A tentative mechanism", ~l.605–615), after the RaBitQ sentence.**
> Dense text embedders show the converse caveat: collapse into a subspace hurts binarization~\cite{shakir2024binaryquant,akram2026jinav5}, and robustness tracks training more than dimension~\cite{hakaribench2026}.

(25 words.) Pre-empts the reviewer who knows that "anisotropy helps binarization" runs against the dense-embedder evidence. Keeps the hypothesis hedged: what matters is the effective count of directions, not their concentration.

**S3 — NICE. Location: §4 "Removing the head", after "Quality rises to … of the projected parent's".**
> Late interaction over a frozen embedder's final hidden states likewise improves visual-document retrieval~\cite{zhang2026smart}.

(14 words.) Gives the 103–107% quality rise an independent precedent.

**S4 — NICE, only if space allows. Location: §2 Scale-and-statistical-evidence sentence "other efficiency comparisons use no test and call small point estimates near-lossless".**
Add `bergum2024vespacolpali` to that cite list. Do not quote its numbers without "with float re-ranking".

## Notes for the parent

- The earlier literature summary said Vespa showed "52.4 → 51.6 with binarized documents". That is wrong: 51.6 is with float re-ranking, and pure binary is 49.5. Do not reuse that number.
- The earlier summary called Bi-ColBERT "post-training binarization of ColBERT". It is learned (gradient-estimated) binarization, so do not cite it as a post-hoc precedent.
- BGE-M3 does not undercut the Limitations "only NVIDIA ships head-less" sentence, because its multi-vector mode has a trained d×d head.
