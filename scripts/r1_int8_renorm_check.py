"""How much does the un-renormalised int8 reference favour compression? (Sec. 4, "(artifact)")

The battery's uncompressed reference is the int8 cache dequantized as stored: its token norms
are not exactly 1, while every compressed arm L2-normalises its tokens before scoring. The
full-width rung of each truncation ladder is the same index sliced at its native width and
RE-NORMALISED (scripts/r1_make_trunc_cache.py: slice, L2 renorm, store), scored on the same
19,252 ViDoRe pages and 2,419 queries. The difference between the two references is therefore
what the missing re-normalisation is worth, and it is assembled here from shipped files.
The rung is stored at fp16 after the renorm rather than re-quantized to int8 (re-quantizing an
int8 cache distorts it, see r1_make_trunc_cache.py), so the gap also contains whatever that
storage difference is worth; it is an upper reading of the re-normalisation effect, not a
clean isolation of it:

  * raw reference       -- runs/r1_cert/noninferiority.json, <cell>/bin: full_mean, method_mean
  * renormalised rung   -- runs/r1_cert/doseresp*.json, first row (width == native d): ndcg_full

The token-norm statistics were measured on the embedding cache during the internal benchmark
audit of 2026-09-30 and are recorded as reported; the cache is not part of the artifact, so they
are the one entry here that cannot be recomputed from shipped files.

    python scripts/r1_int8_renorm_check.py      # -> runs/r1_cert/int8_renorm_check.json
"""
import json
from pathlib import Path

CERT = Path("runs/r1_cert")
ROWS = [("ColEmbed", "ce-19k/bin", "doseresp.json", 4096, {"mean": 1.0043, "sd": 0.0012}),
        ("4b-v2", "c4b-19k/bin", "doseresp_colembed4b.json", 2560, {"mean": 1.0021, "sd": 0.0011}),
        ("NemoRet", "nr-19k/bin", "doseresp_nemoret.json", 3072, None)]


def main() -> None:
    bat = json.loads((CERT / "noninferiority.json").read_text())
    out = {"_meta": {"corpus": "vidore_v3, 19,252 pages, 2,419 queries", "recipe": "8x binarization",
                     "token_norm_source": "internal benchmark audit 2026-09-30, measured on the int8 embedding cache "
                                          "(not shipped); null = not measured",
                     "confound": "the renormalised rung is stored at fp16, the raw reference is the int8 cache as "
                                 "dequantized; the gap is re-normalisation plus that storage difference",
                     "reading": "gap = renormalised reference minus raw reference; a positive gap is quality the raw "
                                "reference lacks, i.e. how far the battery's deficit understates the loss"}}
    for enc, cell, f, d, norm in ROWS:
        rung = json.loads((CERT / f).read_text())["rows"][0]
        if rung["width"] != d:
            raise SystemExit(f"{f}: first rung is {rung['width']}, expected the native width {d}")
        b = bat[cell]
        gap = rung["ndcg_full"] - b["full_mean"]
        out[enc] = {"battery_cell": cell, "dequantized_token_norm": norm,
                    "full_ndcg_raw_int8_reference": b["full_mean"],
                    "full_ndcg_renormalised_reference": rung["ndcg_full"], "run_renormalised": rung["run_full"],
                    "gap_renormalised_minus_raw": gap,
                    "bin_ndcg_battery": b["method_mean"],
                    "bin_deficit_vs_raw_reference": b["mean_deficit"],
                    "bin_deficit_vs_renormalised_reference": rung["ndcg_full"] - b["method_mean"],
                    "bin_deficit_on_the_renormalised_ladder": rung["deficit"]}
        print(f"{enc:9s} raw {b['full_mean']:.4f}  renormalised {rung['ndcg_full']:.4f}  gap {gap:+.4f}   "
              f"bin deficit {b['mean_deficit']:+.4f} (raw ref) -> {rung['ndcg_full'] - b['method_mean']:+.4f} (renormalised ref)")
    out["_meta"]["largest_gap"] = max(v["gap_renormalised_minus_raw"] for k, v in out.items() if k != "_meta")
    (CERT / "int8_renorm_check.json").write_text(json.dumps(out, indent=1))
    print(f"largest gap {out['_meta']['largest_gap']:+.4f} -> {CERT / 'int8_renorm_check.json'}")


if __name__ == "__main__":
    main()
