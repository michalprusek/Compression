"""Regenerate runs/r1_cert/external_baseline.json: two checks that answer reviewers rather
than the research questions -- the H-Pool budget match behind Sec. 5 and the int8/fp16
substrate check behind Sec. 3's substrate paragraph -- so neither is part of the certified
recipe grid.

Both are deliberately OUTSIDE the grid the bite counts summarise (scripts/r1_bite_counts.py). They
probe the grid from the side, and folding them in would move counts that are themselves paper
claims while telling the reader nothing new about the operators. They live here instead.

  1. EXTERNAL BASELINE. Qin et al. (SIGIR 2026) propose four index compressors. Three learn
     parameters (SeqResize, MemTok, AGC) and are out of our post-hoc scope; the fourth, H-Pool,
     is the hierarchical token pooling of Clavie et al. (2024) -- our pool-p -- applied after
     encoding, and they report it at 94% of an uncompressed index at a budget of 64 vectors per
     page. We hold our own pooling to that same 64-vector budget on both regimes and certify it.

     The budget is matched in VECTORS, not in ratio: the ratio follows from each encoder's token
     count (ColNomic 2,269.6 -> 35.5x, ColEmbed 762.6 -> 11.9x), which is the point. Percent-of-
     base is not a checkpoint-independent yardstick, and neither is the deficit it hides.

     Their 94% is nDCG@5 on ViDoRe v2 with a Qwen2.5-VL-3B they trained; ours is nDCG@10 on
     ViDoRe v3. The numbers are therefore NOT a series and must not be reported as one. What
     transfers is the comparison of STANDARDS: a budget accepted as near-lossless by percent-of-
     base is refused by a non-inferiority certificate, on both of our checkpoints.

  2. SUBSTRATE. Every compression in the paper is applied to int8-cached embeddings. ColEmbed
     fails the pre-registered Spearman bar against fp16 (0.955 mean, 0.69 worst query), and it
     carries the headline results, so the certificates are recomputed on a true fp16 index for
     that encoder. This reports the largest disagreement and, more usefully, its SIGN: on every
     twin here int8 understates the deficit, so the cache flatters compression, which makes
     ColEmbed's refusals conservative and its one certification the only verdict the substrate
     could have manufactured.

     That sign is the CHECKPOINT'S, not the substrate's, and this file must not be read as the
     universal direction. NemoRet -- the other wide encoder, which passes the Spearman bar on
     all 2,419 queries -- leans the other way on its own fp16 twin: its binarization deficit
     SHRINKS by 0.0014 at full precision, so int8 is its harsher substrate and its reported
     certificate the conservative one (paper Sec. 3; those twin runs are not yet in this
     artifact). When they land, SUBSTRATE_MODEL becomes a per-encoder list and new rows arrive
     carrying their own model field.

Like r1_cert_tests.py, this reads run directories, which are NOT in the repository -- only the
JSON it writes is. So it regenerates where the run corpus lives, and from a fresh checkout
`--check` will stop in per_query's `assert hits` rather than silently comparing nothing. The
committed runs/r1_cert/external_baseline.json is the artifact the paper cites.

    PYTHONPATH=src:scripts python scripts/r1_external_baseline.py            # writes the json
    PYTHONPATH=src:scripts python scripts/r1_external_baseline.py --check    # compares only
"""
import argparse
import json
from pathlib import Path

from r1_cert_tests import noninferiority, per_query

OUT = Path("runs/r1_cert/external_baseline.json")

# Budget from Qin et al. Table 3: 64 vectors per page, the same column their 94% is read from.
BUDGET_VECTORS = 64
# (label, model dir infix, full-precision method tag, pooled method tag). The infixes are anchored
# with underscores because "*nemotron-colembed-v2-8b*" also matches the -fp16 and -f128 dirs, and
# per_query would then pick a neighbour by recency -- a wrong run gives a plausible number.
BUDGET_ARMS = [("ColNomic", "colnomic-multimodal-7b", "pool2"),
               ("ColEmbed", "nemotron-colembed-v2-8b", "pool8")]
# Recipes with a true fp16 twin. Spanning the range on purpose: one that certifies, two that do not.
SUBSTRATE_RECIPES = ["bin", "pcapq256m64", "stack-pool50-pca256-m64"]
# ColEmbed only until NemoRet's fp16 twin runs land in the run corpus; see the docstring.
SUBSTRATE_MODEL = "nemotron-colembed-v2-8b"
# The scope note shipped inside the JSON, where a reviewer reads the numbers. Written as a
# constant so build() and the committed file stay equal under --check without a kajman
# regeneration; the strings must match the committed JSON byte for byte.
SUBSTRATE_SCOPE = {
    "measured_on": "nemotron-colembed-v2-8b (ColEmbed) only: the one encoder that fails the "
                   "pre-registered 0.999 Spearman bar, so the one whose certificates are "
                   "substrate-scoped and were recomputed on fp16.",
    "sign_is_per_encoder": "On these three ColEmbed twins fp16 leaves every deficit larger, "
                           "so the int8 cache flatters compression and the refusals are "
                           "conservative -- for ColEmbed. NemoRet "
                           "(llama-nemoretriever-colembed-3b-v1), which passes the Spearman "
                           "bar on all 2,419 queries, leans the other way on its own fp16 "
                           "twin: its binarization deficit shrinks by 0.0014 at full "
                           "precision, so int8 is its harsher substrate and its reported "
                           "certificate the conservative one (paper Sec. 3; twin runs not "
                           "yet in this artifact). Do not read this file's sign as a "
                           "property of int8 caching.",
}


def arm(model, method):
    """Certificate for one (model, method) pair against that model's own uncompressed index."""
    dirs, scores = {}, {}
    for tag, meth in (("full", "full"), ("method", method)):
        dirs[tag], scores[tag] = per_query(f"*_{model}_vidore_v3_image_r1_all_s0_{meth}")
    full, comp = scores["full"], scores["method"]
    mean_full = sum(full.values()) / len(full)
    mean_comp = sum(comp.values()) / len(comp)
    return dict(noninferiority(full, comp), model=model, method=method,
                ndcg_full=mean_full, ndcg_method=mean_comp,
                pct_of_base=100.0 * mean_comp / mean_full,
                run_full=dirs["full"], run_method=dirs["method"])


def build():
    # Tripwire: SUBSTRATE_SCOPE is a static string claiming ColEmbed-only coverage and "twin
    # runs not yet in this artifact". Extending the arms without rewriting it would ship a
    # scope note that contradicts the rows beside it, which is worse than no note.
    assert SUBSTRATE_MODEL == "nemotron-colembed-v2-8b", (
        "substrate arms extended -- rewrite SUBSTRATE_SCOPE before regenerating")

    budget = [dict(arm(model, method), label=label) for label, model, method in BUDGET_ARMS]

    substrate = []
    for meth in SUBSTRATE_RECIPES:
        int8, fp16 = arm(SUBSTRATE_MODEL, meth), arm(f"{SUBSTRATE_MODEL}-fp16", meth)
        substrate.append({"method": meth, "model": SUBSTRATE_MODEL,
                          "int8": {k: int8[k] for k in ("mean_deficit", "p", "certified")},
                          "fp16": {k: fp16[k] for k in ("mean_deficit", "p", "certified")},
                          "abs_diff": abs(int8["mean_deficit"] - fp16["mean_deficit"]),
                          "verdicts_agree": int8["certified"] == fp16["certified"],
                          # True when fp16 is the HARSHER substrate, i.e. caching in int8 makes
                          # compression look better than it is. The paper leans on this sign
                          # FOR COLEMBED; NemoRet's twin leans the other way (Sec. 3), so the
                          # sign is per-encoder and never quantified over checkpoints.
                          "int8_flatters_compression": fp16["mean_deficit"] > int8["mean_deficit"]})

    return {"budget_vectors": BUDGET_VECTORS,
            "external_claim": {"source": "Qin et al., SIGIR 2026 (arXiv:2602.21202), Table 3",
                               "operator": "H-Pool = hierarchical token pooling (Clavie et al. "
                                           "2024), post-hoc; their three other methods are "
                                           "trained and out of our scope",
                               "reported_pct_of_base": 94.0,
                               "not_comparable_because": "their nDCG@5 on ViDoRe v2 with their "
                                                         "own Qwen2.5-VL-3B; ours nDCG@10 on "
                                                         "ViDoRe v3. Compare STANDARDS, not "
                                                         "these numbers."},
            "budget_matched": budget,
            "substrate_int8_vs_fp16": substrate,
            "substrate_scope": SUBSTRATE_SCOPE}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare only, write nothing")
    a = ap.parse_args()

    art = build()
    for r in art["budget_matched"]:
        print(f"{r['label']:9s} {r['method']:6s} {r['ndcg_full']:.4f} -> {r['ndcg_method']:.4f}  "
              f"{r['pct_of_base']:.1f}% of base  deficit {r['mean_deficit']:+.4f}  "
              f"p={r['p']:.5f}  certified={r['certified']}")
    worst = max(r["abs_diff"] for r in art["substrate_int8_vs_fp16"])
    agree = all(r["verdicts_agree"] for r in art["substrate_int8_vs_fp16"])
    flat = all(r["int8_flatters_compression"] for r in art["substrate_int8_vs_fp16"])
    print(f"substrate: {len(art['substrate_int8_vs_fp16'])} ColEmbed twins, verdicts agree={agree}, "
          f"largest |deficit diff|={worst:.4f}, int8 flatters compression on every twin={flat}")
    if not agree:
        raise SystemExit("a verdict changed between int8 and fp16 -- Section 3's claim is stale")

    if a.check:
        old = json.loads(OUT.read_text()) if OUT.exists() else None
        same = old == art
        print("MATCHES the file on disk" if same else "DIFFERS from the file on disk")
        raise SystemExit(0 if same else 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(art, indent=2, sort_keys=True) + "\n")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
