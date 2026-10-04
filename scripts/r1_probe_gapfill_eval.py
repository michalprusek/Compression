"""Bound and verdict for the 8x binarization cells of the probe table that had a loss but no
per-query test: ColNomic on ViDoRe and MMDocIR, ColSmol on MMDocIR. Outside the 344-test family,
compared against its corrected level 0.05/344, exactly as scripts/r1_mmdocir_fill_eval.py.
Needs the run directories. Writes runs/r1_cert/probe_gapfill.json and per-query exports under
runs/r1_cert/per_query_fill/.

    PYTHONPATH=src:scripts python scripts/r1_probe_gapfill_eval.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from _e12_analyse import noninferiority, per_query
from r1_mmdocir_fill_eval import LEVELS, N_PERM, DELTA, bounds

CELLS = [("colnomic-multimodal-7b", "vidore_v3", "ColNomic"),
         ("colnomic-multimodal-7b", "mmdocir", "ColNomic"),
         ("colsmol-500m", "mmdocir", "ColSmol"),
         ("nemotron-colembed-v2-8b-d128-sdpa", "realmmrag_slides", "ColEmbed-d128")]
OUT = Path("runs/r1_cert/probe_gapfill.json")
PQ = Path("runs/r1_cert/per_query_fill")


def main():
    only = os.environ.get("ONLY")  # e.g. ONLY=realmmrag_slides where only that run dir is present
    if OUT.exists():
        out = json.loads(OUT.read_text())
    PQ.mkdir(parents=True, exist_ok=True)
    out = out if OUT.exists() else {"_design": {"margin": DELTA, "n_perm": N_PERM, "seed": 0,
                       "threshold_corrected": LEVELS["adj"], "family": "outside the 344-test family"}}
    for model, ds, name in CELLS:
        if only and ds != only:
            continue
        fdir, full = per_query(f"*_{model}_{ds}_image_r1_all_s0_full")
        bdir, comp = per_query(f"*_{model}_{ds}_image_r1_all_s0_bin")
        uids = sorted(set(full) & set(comp))
        pd.DataFrame({"query_uid": uids, "ndcg10_full": [full[u] for u in uids],
                      "ndcg10_compressed": [comp[u] for u in uids]}).to_csv(
            PQ / f"{model}-{ds}__bin.csv.gz", index=False)
        ni = noninferiority(full, comp)
        rec = {"name": name, "run_full": fdir, "run_bin": bdir, "n": len(uids),
               "full_ndcg": float(np.mean([full[u] for u in uids])),
               "bin_ndcg": float(np.mean([comp[u] for u in uids])), **ni,
               "certified_corrected": ni["p"] < LEVELS["adj"], "certified_nominal": ni["p"] < 0.05}
        rec.update(bounds(np.array([full[u] - comp[u] for u in uids])))
        out[f"{model}/{ds}"] = rec
        print(f"{name:9s} {ds:10s} n={rec['n']} full {rec['full_ndcg']:.4f} loss {rec['mean_deficit']:+.4f} "
              f"p={rec['p']:.3g} ub95 {rec['ub_95_exact']:.4f} ubadj {rec['ub_adj_exact']:.4f} "
              f"lbadj {rec['lb_adj_exact']:.4f} -> {rec['verdict']}", flush=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
