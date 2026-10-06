"""Loss to 8x binarization of ColEmbed truncated to its first 320 coordinates on ViDoRe v3 (the
d = 320 cell of the fixed-width table's `First d coordinates` row). The checkpoint is re-embedded
with the truncation in the adapter (configs/models/nemotron-colembed-v2-8b-d320-sdpa.yaml,
scripts/_c54_d320_vidore.sh), as the d = 128 cell is (d128-19k/bin). Slicing the cached
full-width int8 index instead is NOT equivalent: one coordinate of ColEmbed carries most of a
token's absmax, the full-width grid rounds a third of the leading coordinates to zero, and
binarization reads a zero as +1 (at 128 coordinates the slice loses 0.078 where the re-embedded
checkpoint loses 0.047). No prediction was filed; outside the test family; reported as measured.
Needs the run directories.

    PYTHONPATH=src:scripts python scripts/r1_d320_truncation_eval.py   -> runs/r1_cert/truncation_d320.json
"""
import json
import os
from pathlib import Path

import numpy as np

from r1_cert_tests import noninferiority, per_query

BASE = "*_nemotron-colembed-v2-8b-d320-sdpa_vidore_v3_image_r1_all_s0_"
OUT = Path("runs/r1_cert/truncation_d320.json")


def main():
    B = int(os.environ.get("BENCH_CERT_NPERM", 100_000))
    battery = json.loads(Path("runs/r1_cert/noninferiority.json").read_text())
    full = per_query(f"{BASE}full")[1]
    binned = per_query(f"{BASE}bin")[1]
    cm = sorted(set(full) & set(binned))
    out = {"_meta": {"n_perm": B, "deficit": "binarization-only: full minus bin, per query",
                     "source": "ColEmbed re-embedded with embedding_dim 320 (SDPA), fp16 index",
                     "prediction": "none filed", "family": "outside the 344-test family"},
           "d128_battery_cell": {"cell": "d128-19k/bin",
                                 "mean_deficit": battery["d128-19k/bin"]["mean_deficit"]},
           "d320": {"n": len(cm), "full_ndcg": float(np.mean([full[u] for u in cm])),
                    "bin_ndcg": float(np.mean([binned[u] for u in cm])),
                    "mean_deficit": float(np.mean([full[u] - binned[u] for u in cm])),
                    "noninferiority": noninferiority(full, binned, margin=0.01, n_perm=B)}}
    print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in out["d320"].items()
           if a != "noninferiority"})
    OUT.write_text(json.dumps(out, indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
