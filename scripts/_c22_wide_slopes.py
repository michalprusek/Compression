"""Regenerate runs/r1_cert/interaction_wide.json on its own, and say why any fit is skipped.

The battery script (r1_cert_tests.py) rebuilds this file from scratch and silently skips a
(model, method) whose per-query files it cannot pair, printing only the exception's type. The
2026-09-04 08:03 rebuild kept 4 of the 11 nested fits (ColEmbed x3, ColQwen bin) although the
ColNomic and ColQwen run directories exist, so the paper's "eleven recipes across three
encoders" stopped being reproducible from the committed artifact. This runner re-fits every
layout entry, prints the full error for a skip, and MERGES into the existing file so a fit that
still fails does not delete one that previously succeeded.
"""
import json, sys, traceback
from pathlib import Path

sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from r1_cert_tests import (wide_slopes, WIDE_GRID, WIDE_SPECTRAL, WIDE_CQ, NEST, NEST_SPECTRAL,
                           NEST_CQ)

cn, ce, cq = "colnomic-multimodal-7b", "nemotron-colembed-v2-8b", "colqwen25-3b"
WIDE_CE_METHODS = ["bin", "pcapq256m64", "stack-pool50-pca256-m64"]
LAYOUTS = {
    "mixed": ((cn, ["bin", "pool50", "pcapq64m32", "stack-pool50-pca64-m16"], WIDE_GRID),
              (cn, ["eq1", "eq2", "eq3"], WIDE_SPECTRAL),
              (ce, WIDE_CE_METHODS, WIDE_GRID),
              (cq, ["bin"], WIDE_CQ)),
    "nested": ((cn, ["bin", "pool50", "pcapq64m32", "stack-pool50-pca64-m16"], NEST),
               (cn, ["eq1", "eq2", "eq3"], NEST_SPECTRAL),
               (ce, WIDE_CE_METHODS, NEST),
               (cq, ["bin", "pool50", "pcapq64m16"], NEST_CQ)),
}
out = Path("runs/r1_cert/interaction_wide.json")
wide = json.loads(out.read_text()) if out.exists() else {}
ok = skipped = 0
for layout, spec in LAYOUTS.items():
    for model, methods, grid in spec:
        for m in methods:
            key = f"{layout}/{model}/{m}"
            try:
                r = wide_slopes(model, m, points=grid)
            except Exception as e:  # noqa: BLE001 -- we want the reason, whatever it is
                skipped += 1
                print(f"SKIP {key}: {type(e).__name__}: {e}")
                continue
            r["layout"] = layout
            wide[key] = r; ok += 1
            print(f"ok   {key:60s} n={r['n_queries']} ceiling={r['ceiling_ndcg']*100:+.2f} pt t_p={r['t_p']:.1e}")
out.write_text(json.dumps(wide, indent=1))
print(f"fitted {ok}, skipped {skipped}, file now holds {len(wide)} entries")
