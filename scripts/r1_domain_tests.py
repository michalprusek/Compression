"""Per-domain / per-language certification of the one-page fit (B1, B2).

ViDoRe v3 query UIDs are `<domain>/<qid>/<language>`, so both axes are readable straight
off the run artifacts. For each group we test the SAME thing the headline certificates
test, restricted to that group's queries:

    estimand   mean paired per-query deficit  d_q = nDCG@10(full) - nDCG@10(compressed)
    decision   one-sided non-inferiority vs margin 0.01 (sign-flip permutation, 10^4)
    power      paired MDE at 80% power, so a non-certification is readable as
               "deficit too large" vs "group too small"

Raw per-group nDCG is reported for context only --- domains differ in difficulty, so
their nDCG levels are not comparable to each other; the deficit is.

Repeating this over several 1-page fits (--tags fs1r0,...) answers the question the
paper needs: does a recipe fitted on ONE page, and on a page nobody chose carefully,
hold up on every topic and every language?

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_domain_tests.py \
        --tags _fs1r0,_fs1r1,_fs1r2,_fs1r3,_fs1r4,"" --group-by domain
"""

import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np

from r1_cert_tests import noninferiority, per_query, perm_p


def heterogeneity(full: dict, meth: dict, key, n_perm: int = 10_000, seed: int = 0) -> dict:
    """Does the paired deficit depend on the group at all?

    Per-group certification is the wrong instrument for that question: with a few hundred
    queries per group the MDE lands at the margin itself, so a group failing to certify is
    a power statement, not a topic effect. This pools every query instead and asks whether
    the group means are further apart than label noise explains --- the between-group sum
    of squares, calibrated by permuting group labels over queries. Non-significance here is
    itself weak evidence (it is a failure to reject), so we also return the observed spread
    and the largest pairwise gap, which are the effect sizes a reader can check against the
    margin."""
    common = sorted(set(full) & set(meth))
    d = np.array([full[u] - meth[u] for u in common])
    labels = np.array([key(u) for u in common])
    uniq = sorted(set(labels))
    idx = [np.flatnonzero(labels == g) for g in uniq]

    def between_ss(vals):
        gm = vals.mean()
        return float(sum(len(i) * (vals[i].mean() - gm) ** 2 for i in idx))

    obs = between_ss(d)
    rng = np.random.default_rng(seed)
    perm = np.array([between_ss(rng.permutation(d)) for _ in range(n_perm)])
    means = {g: float(d[i].mean()) for g, i in zip(uniq, idx)}
    return {
        "groups": len(uniq),
        "n_queries": len(common),
        "group_mean_deficits": means,
        "spread": float(max(means.values()) - min(means.values())),
        "argmax": max(means, key=means.get),
        "argmin": min(means, key=means.get),
        "between_ss": obs,
        "p": perm_p(int((perm >= obs).sum()), n_perm),
    }

GROUPERS = {
    "domain": lambda uid: uid.split("/")[0],
    "language": lambda uid: uid.split("/")[2] if uid.count("/") >= 2 else "?",
    "all": lambda uid: "all",
}


def grouped(scores: dict, key) -> dict:
    out: dict[str, dict] = {}
    for uid, v in scores.items():
        out.setdefault(key(uid), {})[uid] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="colnomic-multimodal-7b")
    ap.add_argument("--dataset", default="vidore_v3")
    ap.add_argument("--point", default="wide19k")
    ap.add_argument("--full-point", default="all", help="point label of the full-precision run")
    ap.add_argument("--method", default="eq3")
    ap.add_argument("--tags", default="_fs1r0,_fs1r1,_fs1r2,_fs1r3,_fs1r4,",
                    help="comma-separated run-name suffixes; empty entry = the 200-page fit")
    ap.add_argument("--group-by", default="domain", choices=sorted(GROUPERS))
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    from bench.mvcomp.knee import summarize_power

    key = GROUPERS[a.group_by]
    _, full = per_query(f"*{a.model}*{a.dataset}_image_r1_{a.full_point}_s0_full")
    full_g = grouped(full, key)

    tags = [t for t in a.tags.split(",")]
    per_tag: dict[str, dict] = {}
    for t in tags:
        pattern = f"*{a.model}*{a.dataset}_image_r1_{a.point}_s0_{a.method}{t}"
        try:
            _, meth = per_query(pattern)
        except AssertionError:
            print(f"missing: {pattern}")
            continue
        meth_g = grouped(meth, key)
        rec = {}
        for g, fq in sorted(full_g.items()):
            mq = meth_g.get(g)
            if not mq:
                continue
            common = sorted(set(fq) & set(mq))
            fsub = {u: fq[u] for u in common}
            msub = {u: mq[u] for u in common}
            r = noninferiority(fsub, msub, margin=a.margin)
            r["mde"] = summarize_power(fsub, msub)["mde"]
            r["full_ndcg10"] = st.mean(fsub.values())
            r["ndcg10"] = st.mean(msub.values())
            rec[g] = r
        per_tag[t or "_fs200r0"] = rec

    fits = list(per_tag)
    onepage = [t for t in fits if t.startswith("_fs1r")]
    groups = sorted({g for r in per_tag.values() for g in r})

    print(f"\n{a.model} / {a.dataset} @{a.point} / {a.method} — grouped by {a.group_by}")
    print(f"margin {a.margin}; deficit = full - compressed (positive = compressed is worse)\n")
    hdr = (f"{'group':18s} {'n':>5s} {'full':>7s} {'200p dfc':>9s} {'200p':>5s} "
           f"{'1p dfc mean':>12s} {'1p worst':>9s} {'1p cert':>8s} {'MDE':>7s}")
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for g in groups:
        base = per_tag.get("_fs200r0", {}).get(g)
        ones = [per_tag[t][g] for t in onepage if g in per_tag[t]]
        if not ones:
            continue
        defs = [r["mean_deficit"] for r in ones]
        ncert = sum(r["certified"] for r in ones)
        n = ones[0]["n"]
        print(f"{g:18s} {n:5d} {ones[0]['full_ndcg10']:7.4f} "
              f"{(base['mean_deficit'] if base else float('nan')):+9.4f} "
              f"{('YES' if base and base['certified'] else 'no'):>5s} "
              f"{st.mean(defs):+12.4f} {max(defs):+9.4f} "
              f"{f'{ncert}/{len(ones)}':>8s} {st.mean(r['mde'] for r in ones):7.4f}")
        summary[g] = {"n": n, "one_page": ones, "two_hundred_page": base}

    print(f"\nHeterogeneity of the deficit across {a.group_by}s "
          f"(pooled queries, group labels permuted {10_000}x):")
    het = {}
    for t in tags:
        pattern = f"*{a.model}*{a.dataset}_image_r1_{a.point}_s0_{a.method}{t}"
        try:
            _, meth = per_query(pattern)
        except AssertionError:
            continue
        h = heterogeneity(full, meth, key)
        het[t or "_fs200r0"] = h
        label = "200-page fit" if not t else f"1-page fit {t.lstrip('_')}"
        print(f"  {label:18s} spread={h['spread']:.4f} "
              f"({h['argmax']} - {h['argmin']})  p={h['p']:.4f}"
              f"{'  <- group effect' if h['p'] < 0.05 else ''}")

    # A per-fit permutation test crossing 0.05 now and then does not establish a topic
    # effect: with independent fits some crossings are expected, and each names a different
    # group pair. A real effect would make the SAME groups the outliers every time, i.e.
    # the per-group deficit vectors would correlate across fits. This measures that
    # consistency and calibrates it by shuffling group labels within each fit.
    fit_names = [t for t in per_tag if per_tag[t]]
    common_groups = sorted(set.intersection(*(set(per_tag[t]) for t in fit_names)))
    mat = np.array([[per_tag[t][g]["mean_deficit"] for g in common_groups] for t in fit_names])

    def mean_pairwise_r(m):
        rs = [np.corrcoef(m[i], m[j])[0, 1]
              for i in range(len(m)) for j in range(i + 1, len(m))]
        return float(np.mean(rs))

    if len(fit_names) >= 2:
        obs_r = mean_pairwise_r(mat)
        rng = np.random.default_rng(0)
        null_r = np.array([mean_pairwise_r(np.array([rng.permutation(row) for row in mat]))
                           for _ in range(10_000)])
        cons_p = perm_p(int((null_r >= obs_r).sum()), len(null_r))
    else:  # a single fit carries no consistency information
        obs_r, cons_p = float("nan"), float("nan")
    consistency = {
        "fits": fit_names,
        "groups": common_groups,
        "mean_pairwise_r": obs_r,
        "p": cons_p,
        "group_mean_deficit": {g: float(mat[:, i].mean()) for i, g in enumerate(common_groups)},
        "group_sd_across_fits": {g: float(mat[:, i].std(ddof=1)) for i, g in enumerate(common_groups)},
        "max_spread_of_group_means": float(mat.mean(axis=0).max() - mat.mean(axis=0).min()),
        "margin": a.margin,
    }
    print(f"\nConsistency of the {a.group_by} pattern across {len(fit_names)} independent fits:")
    if len(fit_names) >= 2:
        print(f"  mean pairwise r = {obs_r:+.3f}  (label-permutation p = {consistency['p']:.4f})")
    else:
        print("  (single fit: no consistency statistic)")
    print(f"  averaged over fits, {a.group_by} deficits span "
          f"{consistency['max_spread_of_group_means']:.4f} "
          f"({'BELOW' if consistency['max_spread_of_group_means'] < a.margin else 'ABOVE'} "
          f"the {a.margin} margin)")
    for g in common_groups:
        print(f"    {g:18s} {consistency['group_mean_deficit'][g]:+.4f} "
              f"+- {consistency['group_sd_across_fits'][g]:.4f}")

    out = Path(a.out or f"runs/r1_cert/by_{a.group_by}_{a.dataset}_{a.method}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"by_group": summary, "heterogeneity": het,
                               "consistency": consistency}, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
