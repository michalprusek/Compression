"""Pre-flight smoke test for a newly added encoder, parameterised by model name.

Ten minutes against a multi-hour embed, in the mould of `_nemoret_smoke.py`. Runs the REAL
call path end to end on a handful of real ViDoRe pages -- adapter -> _save_chunk -> CorpusCache
-> offline_search -- because the per-unit properties it checks (token width, padding, byte
accounting) have all been wrong before in ways that scored as a plausible number rather than
raising.

    PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES=0 <venv>/bin/python \
        scripts/_c19_smoke.py --model nemotron-colembed-v2-4b

Every guard added for these two encoders is MUTATION-TESTED here: the guard is made to face a
model that violates the property it protects, and the check fails unless the guard notices.
A guard whose test passes when the property is broken guards nothing, and both of these guards
exist precisely because their failure mode is a plausible wrong number rather than a crash.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--expect-dim", type=int, required=True)
    ap.add_argument("--dataset", default="vidore_v3")
    args = ap.parse_args()

    import torch
    import transformers

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_model_config
    from bench.mvcomp.cache_index import CorpusCache
    from bench.mvcomp.offline import MethodSpec, bytes_per_page, offline_search
    from bench.retrieval.late_interaction import _save_chunk
    from bench.schema import load_corpus, load_qrels, load_queries

    print(f"transformers {transformers.__version__}, torch {torch.__version__}")
    cfg = load_model_config(args.model)
    adapter = build_adapter(cfg)
    # Two adapter families, two load surfaces: the nemotron/nemoretriever ones expose a `model`
    # property, the colpali-engine ones a `_load()` returning (model, processor). Either way,
    # touching it runs every load-time guard, and an exception here IS the failure.
    model = adapter.model if hasattr(type(adapter), "model") else adapter._load()[0]
    check("model loads and its load-time guards pass", True, args.model)

    # --- MUTATION on the width guard ------------------------------------------------------
    # The guard refuses a checkpoint whose token width is not the declared one. Lie about the
    # declaration and it must refuse; if it accepts, every ratio this study reports for this
    # encoder could be keyed to a width the model does not emit.
    if hasattr(adapter, "_assert_native_dim"):
        saved = cfg.extra.get("native_dim")
        try:
            cfg.extra["native_dim"] = int(saved) + 1 if saved else 999
            try:
                adapter._assert_native_dim()
                check("MUTATION: a wrong native_dim is rejected", False, "guard accepted a lie")
            except RuntimeError as e:
                check("MUTATION: a wrong native_dim is rejected", True, str(e).splitlines()[0][:80])
        finally:
            cfg.extra["native_dim"] = saved
        adapter._assert_native_dim()
        check("mutation reverted, guard passes again", True)

    # --- MUTATION on the no-LoRA guard ----------------------------------------------------
    # Full-weight checkpoints turn the LoRA liveness probe off. That is only safe if the
    # absence of LoRA is asserted rather than assumed, so inject a LoRA-named parameter and
    # require the assertion to catch it.
    if getattr(adapter, "lora_expected", True) is False:
        import torch.nn as nn

        probe = nn.Linear(2, 2)
        model.add_module("_smoke_lora_B_probe", probe)
        try:
            try:
                adapter._assert_no_lora()
                check("MUTATION: an unexpected LoRA module is rejected", False, "guard accepted it")
            except AssertionError as e:
                check("MUTATION: an unexpected LoRA module is rejected", True, str(e)[:80])
        finally:
            del model._modules["_smoke_lora_B_probe"]
        adapter._assert_no_lora()
        check("mutation reverted, no-LoRA guard passes again", True)

    # --- width and real token counts on real pages ----------------------------------------
    corpus = load_corpus(args.dataset)
    root = paths.dataset_dir(args.dataset)
    # Page geometry drives tiling, so sample across the corpus rather than one block.
    sample = corpus.iloc[[0, 1, 2, 3, len(corpus) // 2, len(corpus) // 2 + 1, -2, -1]]
    paths_list = [str(root / p) for p in sample["image_path"]]
    from PIL import Image

    ratios = []
    for p in paths_list:
        with Image.open(p) as im:
            ratios.append(im.width / im.height)

    embs = adapter.embed_images(paths_list)
    tens = list(embs) if not isinstance(embs, list) else embs
    real = [int((t.norm(dim=-1) > 1e-6).sum()) for t in tens]
    d_native = int(tens[0].shape[-1])
    check(f"native token dim is {args.expect_dim}", d_native == args.expect_dim, f"got {d_native}")
    print(f"      aspect ratios : {['%.2f' % r for r in ratios]}")
    print(f"      real tokens   : {real}")
    print(f"      padded tokens : {[int(t.shape[0]) for t in tens]}")

    # --- cache round-trip ------------------------------------------------------------------
    tmp = Path(paths.DATA_ROOT) / "index" / f"_smoke_{args.model}" / "mv_pooled_all"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("mv_*.npz"):
        f.unlink()
    _save_chunk(tmp / f"mv_00000_0_{len(paths_list)}.npz", embs)
    cache = CorpusCache([tmp])
    check("cache spans the sample", cache.n_pages == len(paths_list), f"{cache.n_pages}")
    back = {gi: p for gi, p in cache.iter_pages(range(len(paths_list)), device="cpu")}
    got = [int(back[i].shape[0]) for i in range(len(paths_list))]
    check("stripped token counts survive the cache", got == real, f"{got} vs {real}")
    # Compare the SURVIVING tokens, not the first `real[i]` rows. The cache strips zero-norm
    # padding wherever it sits, and not every processor pads on the right: ColModernVBERT pads
    # on the left, so a positional `[:real[i]]` slice compares row k of the cache against a pad
    # row of the source and reports an error larger than the value range. MaxSim maxes over
    # document tokens, so their order carries no meaning and this is the comparison that does.
    def _strip(t):
        return t.float().cpu()[t.float().cpu().norm(dim=-1) > 1e-6]

    err = max(
        float((back[i].float() - _strip(tens[i])).abs().max())
        for i in range(len(paths_list))
    )
    # Read the substrate off the file rather than the environment, so the bar cannot be
    # relaxed by a stale export.
    codes_dtype = np.load(next(tmp.glob("mv_*.npz")))["q"].dtype
    substrate = "fp16" if codes_dtype == np.float16 else "int8"
    bar = 5e-3 if substrate == "fp16" else 5e-2
    check("values round-trip within the substrate's quantization error", err < bar,
          f"max abs err {err:.2e} < {bar} ({substrate} cache, codes {codes_dtype})")

    avg_tokens = sum(real) / len(real)
    bpp = bytes_per_page(MethodSpec(name="full"), avg_tokens, d_native)
    check("bytes/page is derived from REAL tokens, not padded ones",
          abs(bpp - avg_tokens * d_native) < avg_tokens * d_native * 0.01,
          f"{bpp/1e6:.2f} MB/page at {avg_tokens:.1f} tokens x {d_native}")
    # The number the disk plan and every ratio downstream is keyed to; print it loudly.
    print(f"      >>> {avg_tokens:.0f} tokens/page x {d_native} d = {avg_tokens*d_native/1e6:.2f} MB/page int8")

    # --- end to end: does it actually retrieve? --------------------------------------------
    qrels = load_qrels(args.dataset)
    docs = set(sample["doc_id"].astype(str))
    hit = qrels[qrels["doc_id"].astype(str).isin(docs)]
    if hit.empty:
        check("a query with gold in the sample exists", False, "no qrel covers the sampled pages")
    else:
        uid = str(hit.iloc[0]["query_uid"])
        gold = str(hit.iloc[0]["doc_id"])
        qtext = load_queries(args.dataset)
        qtext = qtext[qtext["query_uid"].astype(str) == uid]["text"].iloc[0]
        q = adapter.embed_texts([qtext], is_query=True)
        q = [t[t.norm(dim=-1) > 1e-6].float().cpu()
             for t in (list(q) if not isinstance(q, list) else q)]
        doc_ids = sample["doc_id"].astype(str).tolist()
        scores, idx = offline_search(
            cache, list(range(len(paths_list))), q, MethodSpec(name="full"),
            top_k=len(paths_list), device="cpu",
        )
        ranked = [doc_ids[int(i)] for i in idx[0]]
        check("gold page ranks first among the sample", ranked[0] == gold,
              f"query {uid!r}: gold {gold}, got {ranked[0]}")

    print()
    if FAILURES:
        print(f"SMOKE FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
