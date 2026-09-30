"""Restate the permutation p-values of the small side artifacts under (hits + 1) / (B + 1).

The battery itself is rebuilt exactly by scripts/r1_rebuild_battery_pvalues.py. The side
artifacts below were written by scripts that need the GPU host's run directories, so they are
restated from their own stored p: above the old floor the count is exact (hits = p * B); AT
the floor it is 0 or 1 and the record takes the conservative end, hits = 1, p = 2 / (B + 1),
flagging it. Every field restated keeps its old value under `<field>_floored`. The scripts that
wrote these files now use scripts/r1_cert_tests.perm_p, so a rerun on the host reproduces the
exact values directly.

    python scripts/r1_restate_small_pvalues.py
"""
import json
from pathlib import Path

# file -> (permutation count B, p-field names). B is the count the writing script used.
FILES = {
    "runs/r1_cert/widening_certificates.json": (100_000, ("p",)),
    "runs/r1_cert/headless_vs_shipped.json": (100_000, ("p",)),
    "runs/r1_cert/interaction_deep.json": (10_000, ("perm_p",)),
    "runs/r1_cert/interaction_new_ops.json": (10_000, ("perm_p",)),
    "runs/r1_cert/interaction_wide.json": (10_000, ("perm_p",)),
    "runs/r1_cert/by_domain_vidore_v3_eq3.json": (10_000, ("p",)),
    "runs/r1_cert/by_domain_wide40k_eq3.json": (10_000, ("p",)),
    "runs/r1_cert/by_domain_wide150k_eq3.json": (10_000, ("p",)),
}


def restate(p, B):
    floor = 1.0 / B
    if p <= floor + 1e-15:
        return 2 / (B + 1), True
    hits = round(p * B)
    assert abs(hits / B - p) < 1e-9, (p, B)
    return (hits + 1) / (B + 1), False


def walk(o, B, fields, log, path=""):
    if isinstance(o, dict):
        for k in list(o):
            v = o[k]
            if k in fields and isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and f"{k}_floored" not in o:
                new, at_floor = restate(float(v), B)
                o[f"{k}_floored"] = v
                o[k] = new
                if at_floor:
                    o[f"{k}_note"] = "old p at the floor: hits in {0, 1}, reported at hits = 1"
                log.append((path + "/" + k, v, new))
            else:
                walk(v, B, fields, log, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, B, fields, log, f"{path}[{i}]")


def main():
    for f, (B, fields) in FILES.items():
        p = Path(f)
        if not p.exists():
            print(f"{f}: absent, skipped")
            continue
        d = json.loads(p.read_text())
        log = []
        walk(d, B, set(fields), log)
        if isinstance(d.get("_meta"), dict):
            d["_meta"]["p_estimator"] = "(hits + 1) / (B + 1), restated 2026-09-30"
        p.write_text(json.dumps(d, indent=1))
        print(f"{f}: {len(log)} p-value(s) restated at B = {B:,}")
        for path, old, new in log:
            if old <= 1.5 / B or abs(new - old) > 5e-5:
                print(f"   {path}: {old:g} -> {new:.6g}")


if __name__ == "__main__":
    main()
