"""Write the int8 re-scoring of the two MMDocIR cells (ColPali, ColEmbed prefix-128) into the
battery. Recomputes every cell from runs/r1_cert/per_query_int8/ with the battery's test
(Phipson-Smyth p, B = BENCH_CERT_NPERM, seed 0), keeps the fp16 record under `fp16_previous`,
and swaps the per-query exports (the fp16 ones move to runs/r1_cert/per_query_fp16/).

    BENCH_CERT_NPERM=100000 PYTHONPATH=src:scripts python scripts/r1_i8_apply.py
"""
import csv
import glob
import gzip
import json
import os
import shutil
from pathlib import Path

from r1_cert_tests import noninferiority

RUNS = {"cp-mmdocir": "colpali-v1.3-int8", "d128-mmdocir": "nemotron-colembed-v2-8b-d128-int8"}
GRID_TS = {"cp-mmdocir": "20260930-171034", "d128-mmdocir": "20260930-182259"}
SPEC_TS = {"cp-mmdocir": "20260930-174822", "d128-mmdocir": "20260930-185630"}


def main() -> None:
    n_perm = int(os.environ["BENCH_CERT_NPERM"])
    path = Path("runs/r1_cert/noninferiority.json")
    nv = json.loads(path.read_text())
    if any(v.get("substrate", "").startswith("int8") for k, v in nv.items() if k != "_meta"):
        raise SystemExit("battery already carries int8 cells; refusing to apply twice")
    Path("runs/r1_cert/per_query_fp16").mkdir(exist_ok=True)
    for f in sorted(glob.glob("runs/r1_cert/per_query_int8/*.csv.gz")):
        name = Path(f).name
        cell = name[: -len(".csv.gz")].replace("__", "/")
        pre, m = cell.split("/")
        full, meth = {}, {}
        with gzip.open(f, "rt") as fh:
            for r in csv.DictReader(fh):
                full[r["query_uid"]] = float(r["ndcg10_full"])
                meth[r["query_uid"]] = float(r["ndcg10_compressed"])
        rec = noninferiority(full, meth, n_perm=n_perm)
        old = nv[cell]
        ts = SPEC_TS[pre] if m.startswith(("eq", "ss")) else GRID_TS[pre]
        new = dict(old)
        new.update(rec)
        new["run_dir"] = f"{ts}_{RUNS[pre]}_mmdocir_image_r1_all_s0_{m}"
        new["substrate"] = "int8 (converted from fp16 2026-09-30)"
        new["fp16_previous"] = {k: old[k] for k in ("mean_deficit", "p", "hits", "certified", "run_dir")
                                if k in old}
        nv[cell] = new
        shutil.copy(f"runs/r1_cert/per_query/{name}", f"runs/r1_cert/per_query_fp16/{name}")
        shutil.copy(f, f"runs/r1_cert/per_query/{name}")
    path.write_text(json.dumps(nv, indent=1))
    cells = {k: v for k, v in nv.items() if k != "_meta"}
    thr = 0.05 / len(cells)
    print(f"{len(cells)} tests; corrected {sum(v['p'] <= thr for v in cells.values())}; "
          f"nominal-only {sum(thr < v['p'] < 0.05 for v in cells.values())}")


if __name__ == "__main__":
    main()
