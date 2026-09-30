"""Per-query exports for the two MMDocIR cells re-scored on the int8 substrate (2026-09-30).

Pairs each re-scored recipe with the int8 `full` run of the same model and writes the battery's
export format (query_uid, ndcg10_full, ndcg10_compressed) to
runs/r1_cert/per_query_int8/<cell>__<method>.csv.gz. Run on the host that holds the run dirs.

    PYTHONPATH=src:scripts python scripts/r1_i8_export.py
"""
import csv
import gzip
from pathlib import Path

from r1_cert_tests import per_query

CELLS = {"cp-mmdocir": "colpali-v1.3-int8", "d128-mmdocir": "nemotron-colembed-v2-8b-d128-int8"}
METHODS = ["bin", "pool50", "pcapq64m16", "eq1", "eq2", "eq3", "ss8", "ss16", "ss32"]
OUT = Path("runs/r1_cert/per_query_int8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for cell, model in CELLS.items():
        _, full = per_query(f"*_{model}_mmdocir_image_r1_all_s0_full")
        for m in METHODS:
            d, comp = per_query(f"*_{model}_mmdocir_image_r1_all_s0_{m}")
            uids = sorted(set(full) & set(comp))
            with gzip.open(OUT / f"{cell}__{m}.csv.gz", "wt", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["query_uid", "ndcg10_full", "ndcg10_compressed"])
                for u in uids:
                    w.writerow([u, f"{full[u]:.6f}", f"{comp[u]:.6f}"])
            print(f"{cell}/{m}: {len(uids)} queries from {Path(d).name}")


if __name__ == "__main__":
    main()
