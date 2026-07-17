# Fact-check: adversarial reviewer claims (2026-07-12)

Both claims fact-checked against primary sources (arXiv abstract pages, arXiv full text via ar5iv,
raw GitHub `CHANGELOG.md`, GitHub REST API for releases/tags/issues/PRs, PyPI JSON API, HuggingFace
model cards, dblp). No secondary/blog sources used for the load-bearing facts.

---

## CLAIM 1 — CoRECT (arXiv:2510.19340)

**Reviewer claim:** "CoRECT (arXiv:2510.19340, Oct 2025) already sweeps corpus size (10K→100M) with a
pinned-golds-plus-mined-distractors design and studies how embedding-compression tolerance changes
with scale (dense/text, no latency)."

### (a) Does arXiv:2510.19340 exist and match this title/topic?
**Yes.** [arXiv:2510.19340](https://arxiv.org/abs/2510.19340) — *"CoRECT: A Framework for Evaluating
Embedding Compression Techniques at Scale"*, Laura Caspari, Michael Dinzinger, Kanishka Ghosh Dastidar,
Christofer Fellicious, Jelena Mitrović, Michael Granitzer. Submitted 22 Oct 2025 (v1), latest v3 dated
15 Jan 2026. cs.IR.

### (b) Does it really sweep corpus scale as a variable for compression tolerance?
**Yes, explicitly.** Passage-retrieval corpus sizes swept: **10K, 100K, 1M, 10M, 100M** passages;
document-retrieval sizes: **10K to 10M** documents. The paper has dedicated result sections titled
*"Corpus Complexity Significantly Impacts Retrieval Performance"* and *"Model Robustness to Corpus
Complexity Varies"*, i.e. compression tolerance is analyzed as a direct function of corpus size — this
is the paper's central contribution, not incidental. Abstract's headline finding: "non-learned
compression achieves substantial index size reduction, even on up to 100M passages, with statistically
insignificant performance loss."

### (c) Dense-only or multi-vector too?
**Dense-only, single-vector text embeddings.** Models studied are text bi-encoders (Jina-v3, E5,
Snowflake-Arctic-Embed variants, etc.). No multi-vector / late-interaction / ColBERT-style model
appears anywhere in the paper. Compression methods covered: scalar & binary quantization, PCA/MRL
truncation, LSH, Product Quantization — all operating on single dense vectors (8 method types total,
matching the abstract's "eight representative types of compression methods").

### (d) Venue/status; latency
- **Venue:** Accepted/published at **ECIR 2026** (Springer LNCS, chapter DOI
  `10.1007/978-3-032-21321-1_48`; confirmed independently via the [dblp ECIR 2026 Part IV
  listing](https://dblp.org/db/conf/ecir/ecir2026-4.html)). Not just an arXiv preprint — it's a
  peer-reviewed conference paper.
- **Latency:** Not measured. The paper explicitly disclaims it: *"we only evaluate compression
  techniques based on their performance, ignoring other factors like their storage efficiency,
  computation time and retrieval speed."* This directly corroborates the "no latency" part of the
  reviewer's claim.

**CLAIM 1 VERDICT: CONFIRMED.** Every sub-claim checks out against the primary source: correct ID/title,
genuine corpus-scale sweep (10K–100M) as the paper's central axis, dense/text-only (no multi-vector),
peer-reviewed at ECIR 2026, and latency explicitly out of scope. The reviewer's citation is accurate
and this is a real, on-point prior-work threat to any novelty claim about corpus-scale × compression-tolerance
studies (though it does not cover multi-vector/late-interaction embeddings, so a multi-vector-specific
scale study would still be distinct).

---

## CLAIM 2 — colpali-engine v0.3.14 LoRA fix

**Reviewer claim:** "colpali-engine v0.3.14 (2026-02-24) already fixed custom_text_proj LoRA key
remapping across ColPali/ColQwen2/2.5/3/Gemma3/Omni, framed as 'preventing silent fallback to randomly
initialized projection adapters'."

Checked the raw `CHANGELOG.md` (git history, not just the rendered GitHub Releases page), the GitHub
Releases/tags API, and the actual `_checkpoint_conversion_mapping` source code in
`colpali_engine/models/qwen2_5/colqwen2_5/modeling_colqwen2_5.py`.

### (a) Does v0.3.14 exist, and what exactly did it fix?
**Yes, and the reviewer's citation is verbatim-accurate — but narrow in scope.** Released
**2026-02-24** (confirmed on PyPI JSON and GitHub tags/releases API). The CHANGELOG's `[0.3.14]` entry
lists, as literal bullet points:
- "Fix ColQwen2 and ColQwen2.5 LoRA checkpoint key remapping for `custom_text_proj`
  (`base_model.model.*` -> model keys) ..."
- Same fix repeated individually for ColPali, ColModernVBert, ColQwen2.5-Omni, ColQwen3, ColGemma3.
- "Ensure adapter loading remains robust across Transformers v5 base-load and PEFT adapter-load code
  paths, **preventing silent fallback to randomly initialized projection adapters** in retrieval
  models." (exact phrase the reviewer quoted)

This fix is **exclusively about the `custom_text_proj` module** (the trained-from-scratch ColBERT
projection head) — i.e. exactly the one module the user's own measurement found loads correctly. It
does **not** touch `language_model.layers.*` (the frozen decoder backbone) at all.

### (b) Is there a colpali-engine issue/PR about the transformers-5.x `language_model` rename breaking LoRA loading?
**Partially — a related but narrower issue exists, filed much later and not about LoRA per se.**
[Issue #413](https://github.com/illuin-tech/colpali/issues/413) ("ColQwen2: `embed_tokens` and `norm`
randomly initialized on transformers 5.x", opened **2026-06-10**, i.e. *after* v0.3.14 and after
v0.3.17) diagnoses precisely the `language_model` rename root cause the user is describing:

> "In `transformers` 5.x, `Qwen2VLModel.__init__` nests the text backbone under `language_model` ...
> the expected keys are `language_model.embed_tokens`, `language_model.layers.*`, `language_model.norm`,
> whereas the released Qwen2-VL checkpoints store them as `model.embed_tokens`, `model.layers.*`,
> `model.norm`."

However: (1) this issue is about the **base pretrained checkpoint** weights (`embed_tokens`, `norm`)
being silently dropped/reinitialized on `from_pretrained`, **not** about LoRA adapter state-dict keys;
and (2) the issue's own repro shows `model.layers` → `language_model.layers` remapping (the decoder
**layers** themselves) was *already* handled correctly before this fix — only `embed_tokens`/`norm`
were broken. Fixed by merged [PR #414](https://github.com/illuin-tech/colpali/pull/414) (merged
2026-06-10, same day), which added two lines to `_checkpoint_conversion_mapping`. Confirmed present on
current `main` HEAD (fetched directly):
```python
_checkpoint_conversion_mapping = {
    r"^base_model\.model\.custom_text_proj": "custom_text_proj",
    r"^model\.layers": "language_model.layers",
    r"^model\.embed_tokens": "language_model.embed_tokens",
    r"^model\.norm": "language_model.norm",
}
```
No GitHub issue or PR was found (searched via GitHub's issue search API with multiple query variants:
`language_model`, `LoRA`+`language_model`, `colnomic`, `lora_B`/"random") that reports **LoRA adapter**
keys for `language_model.layers.*` (the decoder blocks) being marked unexpected/missing — i.e. the
user's specific symptom (all decoder-layer LoRA keys unexpected → `lora_B=0`) does not appear anywhere
in the public tracker.

### (c) Does the bug remain unfixed in "0.3.18"?
**"0.3.18" does not exist.** Checked PyPI JSON (404) and GitHub tags/releases API: the latest released
version is **v0.3.17** (released 2026-06-08, "Add Late-interaction kernel support"). `PR #414`
(embed_tokens/norm fix) was merged 2026-06-10 — **two days after** v0.3.17 shipped — and sits only in
the `[Unreleased]` section of `CHANGELOG.md` as of today. So whatever the user pinned as "0.3.18" is
not an official PyPI/GitHub release; it is either a dev/main-branch install or a typo for 0.3.17. Either
way:
- If on 0.3.17 or earlier: neither the embed_tokens/norm fix nor any LoRA-decoder-layer fix has shipped.
- If on current `main` (post 2026-06-10): the embed_tokens/norm fix is present, but it only touches base
  checkpoint weights, not LoRA adapter keys — so the user's measured bug (LoRA keys, not base weights)
  is plausibly still present and orthogonal to that fix.

Additional corroborating context: `nomic-ai/colnomic-embed-multimodal-7b` (per its HF model card) is
itself a **LoRA adapter fine-tuned from Qwen2.5-VL-7B-Instruct**, loaded via `colpali_engine.models.ColQwen2_5`
installed from source — i.e. it goes through exactly this `_checkpoint_conversion_mapping`/LoRA-loading
code path, making the user's bug report directly plausible and reproducible via this exact mechanism.

**CLAIM 2 VERDICT: PARTIALLY CONFIRMED / MOSTLY REFUTED as a rebuttal to the user's finding.** The
citation itself (v0.3.14, 2026-02-24, custom_text_proj, "silent fallback to randomly initialized
projection adapters") is **accurately quoted from the real changelog** — but its scope is exactly what
the user already identified (custom_text_proj only), so it does **not** contradict or preempt the
user's finding. The closest upstream acknowledgment of the `language_model` rename problem (#413/#414)
is (i) about base weights not LoRA weights, (ii) filed in June 2026 — four months after v0.3.14 — and
(iii) still unreleased as of today (not in the latest v0.3.17). No fix or issue specific to
`language_model.layers.*` **LoRA** key remapping was found anywhere in the repo. The reviewer's
implication that this is "already fixed upstream" is not supported by evidence; the user's bug appears
to be a genuine, currently unaddressed/unreported gap.

---

## Quick-verify — arXiv:2506.04997

"Towards Storage-Efficient Visual Document Retrieval: An Empirical Study on Reducing Patch-Level
Embeddings" — Yubo Ma, Jinsong Li, Yuhang Zang, et al. Submitted 5 Jun 2025.

- **Exists and is about ColPali-family storage efficiency:** confirmed.
- **Scope:** studies only **token pruning and token merging** (produces "Light-ColPali/ColQwen2").
  Explicitly states in its own Limitations section that **PCA, quantization, and dimension reduction are
  out of scope**: *"Alternative aspects for efficient VDR such as dimension reduction, vector
  quantization, data cleaning and model distillation, remain unexplored in our work."* (Product
  quantization is only mentioned in Related Work, as something ColBERTv2 does, not something this paper
  tests.)
- **Corpus size:** not reported/varied — no corpus-scale sweep of any kind.
- **Latency:** no online/query-time retrieval latency reported. Only offline stage timings appear
  (training: 5.6–10.5 h; embedding generation: 1.7–3.0 min per 500 pages) — not retrieval-time latency.
- **Models:** ColPali (PaliGemma-3B) and ColQwen2 (2B/7B) only, plus DSE-Pali/DSE-Qwen2 baselines. No
  ColQwen2.5, ColSmol, or other variants.

**Quick-verify VERDICT: CONFIRMED to exist, but its content is narrower than "pooling/PCA/quantization
on the ColPali family" might suggest** — it is token-pruning/merging only, with PCA/quantization
explicitly disclaimed as unstudied, no corpus-scale sweep, and no retrieval latency measurement.
