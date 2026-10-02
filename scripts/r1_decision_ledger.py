"""Decision ledger: for each of the 344 battery tests, which pre-registration file covers it,
when that file was filed, when the cell was first scored, and whether the filing came first.

One row per cell of runs/r1_cert/noninferiority.json, written to
runs/r1_cert/decision_ledger.csv and summarised in runs/r1_cert/decision_ledger.md.

Columns
    cell, corpus          battery key and corpus
    prereg_file           the PREREGISTRATION_*.md that covers the cell, or `none`
    coverage              what that file fixes about the cell:
                            family      the file lists the cell (or its recipe list) as a test
                                        entering the battery
                            campaign    the file fixes the checkpoint's protocol (the points and
                                        operator families to run) but no per-recipe list
                            rule        the file fixes a decision rule for the checkpoint's
                                        regime; the recipe list was committed with the results
                            prediction  the file states a prediction for the checkpoint but was
                                        written after its cells were scored
                            none        no file covers the cell
    git_add_utc           commit time of the file's first version. The anonymous bundle ships
                          no git history, so these are constants below, read off the repository
                          history on 2026-10-02 (`--check-git` re-derives them where a
                          repository is present). They are released on de-anonymisation.
    ots_block_utc         time of the earliest Bitcoin block attesting the file's
                          OpenTimestamps proof (`ots upgrade` + `ots verify`), `none` when the
                          file has no proof. This is the only filing time a reader of the
                          bundle can verify without the git history.
    first_run_utc         when the cell was first scored: the UTC stamp in its run directory
                          name. Eighteen cells (cp-mmdocir/*, d128-mmdocir/*) were re-scored on
                          2026-09-30 against an int8 reference; their first scoring is the
                          2026-07-28 run of the same configuration, listed in EARLIER_RUN.
    filed_before_run      coverage in {family, campaign} and git_add_utc < first_run_utc
    rule_before_run       coverage in {family, campaign, rule} and git_add_utc < first_run_utc
    proof_before_run      coverage in {family, campaign} and ots_block_utc < first_run_utc
    certified, corrected  the cell's nominal and Bonferroni-corrected verdicts

`filed_before_run` is the count the paper reports as "pre-registered before scoring".

The cell lists are parsed from the registration files themselves ("The test family, fixed
here" paragraphs, the family table of the slides file, the four cells named by the unrotated
control, the 11 x 2 residual-quantisation design) and asserted equal to the battery's cells, so
a file that did not list a cell cannot be credited with it.

    python scripts/r1_decision_ledger.py [--check-git]
"""
import argparse
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

CERT = Path("runs/r1_cert")
BATTERY = CERT / "noninferiority.json"

# file -> (git_add_utc of the first version, ots_block_utc or None)
FILINGS = {
    "PREREGISTRATION_nemoret_RULE.md": ("2026-08-21T11:44:45Z", "2026-09-04T18:37:21Z"),
    "PREREGISTRATION_nemoret.md": ("2026-08-21T12:57:36Z", "2026-09-04T18:37:21Z"),
    "PREREGISTRATION_colpali.md": ("2026-07-29T19:04:41Z", "2026-09-04T18:37:21Z"),
    "PREREGISTRATION_colembed4b_RULE.md": ("2026-09-01T15:45:33Z", "2026-09-04T18:37:21Z"),
    "PREREGISTRATION_colmodernvbert_RULE.md": ("2026-09-01T16:11:44Z", "2026-09-04T18:37:21Z"),
    "PREREGISTRATION_slides_corpus.md": ("2026-09-03T18:17:37Z", "2026-09-04T18:37:21Z"),
    "PREREGISTRATION_colsmol_RULE.md": ("2026-09-04T16:47:43Z", "2026-09-04T18:37:21Z"),
    "PREREGISTRATION_tomoro_RULE.md": ("2026-09-05T11:13:19Z", "2026-09-05T11:35:45Z"),
    "PREREGISTRATION_unrotated_control.md": ("2026-09-05T11:13:19Z", "2026-09-05T11:35:45Z"),
    "PREREGISTRATION_colnomic3b_RULE.md": ("2026-09-06T09:42:22Z", "2026-09-06T10:08:01Z"),
    "PREREGISTRATION_resq.md": ("2026-09-07T10:17:03Z", "2026-09-07T10:25:09Z"),
}

# First scoring of the cells whose shipped run directory is a later re-scoring (int8 reference,
# 2026-09-30). Earliest run directory of the same model, corpus, point and recipe.
EARLIER_RUN = {
    **{f"cp-mmdocir/{m}": "20260728-100948" for m in ("bin", "pcapq64m16", "pool50")},
    **{f"cp-mmdocir/{m}": "20260728-102025" for m in ("eq1", "eq2", "eq3", "ss8", "ss16", "ss32")},
    **{f"d128-mmdocir/{m}": "20260728-093802" for m in ("bin", "pcapq64m16", "pool50")},
    **{f"d128-mmdocir/{m}": "20260728-095052" for m in ("eq1", "eq2", "eq3", "ss8", "ss16", "ss32")},
}


def corpus_of(run_dir):
    for c in ("mmdocir", "realmmrag_slides", "vidore_v3"):
        if f"_{c}_" in run_dir:
            return c
    raise ValueError(run_dir)


def stamp(ts):
    """'20260903-102626' -> '2026-09-03T10:26:26Z' (run directory names are UTC)."""
    return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}T{ts[9:11]}:{ts[11:13]}:{ts[13:15]}Z"


def _methods(s):
    return {m.strip().strip("`") for m in s.split(",") if m.strip()}


def parse_coverage(bat):
    """cell -> (file, coverage), read from the registration files and checked against `bat`."""
    fam = defaultdict(set)
    for c in bat:
        f, m = c.split("/")
        fam[f].add(m)
    text = {f: (CERT / f).read_text() for f in FILINGS}
    cov = {}

    def claim(cells, file, kind):
        for c in cells:
            assert c in bat, (file, c)
            cov.setdefault(c, (file, kind))  # the earliest claim in the order below wins

    # 1. Residual quantisation: 11 encoders x {resq1, resq2} on ViDoRe 19k.
    t = text["PREREGISTRATION_resq.md"]
    assert "**Encoders (11).**" in t and "**22 new battery cells.**" in t
    resq = [c for c in bat if c.split("/")[1] in ("resq1", "resq2")]
    assert len(resq) == 22 and all(c.split("/")[0].endswith("19k") for c in resq)
    claim(resq, "PREREGISTRATION_resq.md", "family")

    # 2. Unrotated control: four cells named in the file.
    t = text["PREREGISTRATION_unrotated_control.md"]
    named = re.search(r"Four cells enter the battery as controls: ([^\n]+)", t).group(1)
    uq = sorted(set(re.findall(r"[\w-]+/uq\d", named)))
    assert len(uq) == 4, uq
    claim(uq, "PREREGISTRATION_unrotated_control.md", "family")

    # 3. Slides: the family table.
    t = text["PREREGISTRATION_slides_corpus.md"]
    rows = dict(re.findall(r"^\| ((?:`slides-\w+`(?:, )?)+) \|[^|]*\| ([^|]+) \|$", t, re.M))
    lists = {}
    for names, meth in rows.items():
        for name in re.findall(r"slides-\w+", names):
            lists[name] = meth.strip()
    base = _methods(lists["slides-ce"])
    for name, meth in lists.items():
        sub = re.match(r"same, with (\w+)(?: in place of (\w+))?", meth)
        if sub:  # "same, with pca384 in place of pca512" / "same, with pca320"
            ms = {m for m in base if not re.fullmatch(r"pca\d+", m)} | {sub.group(1)}
        else:
            ms = _methods(meth)
        assert ms == fam[name], (name, ms ^ fam[name])
        claim([f"{name}/{m}" for m in ms], "PREREGISTRATION_slides_corpus.md", "family")

    # 4. Checkpoints whose RULE file fixes "The test family".
    for file, vid, sli in (("PREREGISTRATION_colsmol_RULE.md", ["cs-19k"], ["slides-cs"]),
                           ("PREREGISTRATION_tomoro_RULE.md", ["ts4-19k", "ts8-19k"],
                            ["slides-ts4", "slides-ts8"]),
                           ("PREREGISTRATION_colnomic3b_RULE.md", ["cn3b-19k"], ["slides-cn3b"])):
        sec = text[file].split("## The test family, fixed here", 1)[1]
        v = _methods(re.search(r"ViDoRe 19k(?: cells)?: ([^(]+)\(9", sec).group(1).replace("\n", " "))
        s = _methods(re.search(r"[Ss]lides(?: cells)?: ([^(]+)\(5\)", sec).group(1).replace("\n", " "))
        for f in vid:
            assert v == fam[f] - {"resq1", "resq2"}, (f, v ^ fam[f])
            claim([f"{f}/{m}" for m in v], file, "family")
        for f in sli:
            assert s == fam[f], (f, s ^ fam[f])
            claim([f"{f}/{m}" for m in s], file, "family")

    # 5. NemoRet: the prediction file fixes the campaign (points and operator families), not a
    #    per-recipe list.
    t = text["PREREGISTRATION_nemoret.md"]
    assert ("2,419-query high-power point, MMDocIR, the 40k extended point, the EigQ family"
            in t.replace("\n", " "))
    claim([c for c in bat if c.split("/")[0] in ("nr-19k", "nr-mmdocir", "nr-wide40k")],
          "PREREGISTRATION_nemoret.md", "campaign")

    # 6. Decision rule only: the file predicts the regime, the recipes were committed later.
    for file, fams in (("PREREGISTRATION_colembed4b_RULE.md", ("c4b-19k", "c4b-mmdocir", "c4b-wide40k")),
                       ("PREREGISTRATION_colmodernvbert_RULE.md", ("cmvb-19k", "cmvb-mmdocir"))):
        assert "## The rule" in text[file]
        claim([c for c in bat if c.split("/")[0] in fams], file, "rule")

    # 7. Predictions written after the cells were scored.
    claim([c for c in bat if c.split("/")[0] in ("colpali19k", "cp-mmdocir")],
          "PREREGISTRATION_colpali.md", "prediction")
    return cov


def check_git():
    for f, (add, _) in FILINGS.items():
        out = subprocess.run(
            ["git", "log", "--all", "--diff-filter=A", "--date=format-local:%Y-%m-%dT%H:%M:%SZ",
             "--format=%ad", "--", str(CERT / f)], capture_output=True, text=True,
            env={"TZ": "UTC", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}).stdout.split()
        assert out and min(out) == add, (f, add, out)
    print(f"check-git: {len(FILINGS)} filing times match the repository history")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-git", action="store_true")
    a = ap.parse_args()
    if a.check_git:
        check_git()
    bat = json.loads(BATTERY.read_text())
    bat.pop("_meta")
    assert len(bat) == 344
    cov = parse_coverage(bat)

    rows = []
    for cell, v in bat.items():
        file, kind = cov.get(cell, ("none", "none"))
        add, ots = FILINGS.get(file, ("", None))
        first = stamp(EARLIER_RUN.get(cell, v["run_dir"].split("_", 1)[0]))
        listed = kind in ("family", "campaign")
        rows.append({
            "cell": cell, "corpus": corpus_of(v["run_dir"]), "prereg_file": file,
            "coverage": kind, "git_add_utc": add, "ots_block_utc": ots or "none",
            "first_run_utc": first,
            "filed_before_run": bool(listed and add < first),
            "rule_before_run": bool(kind in ("family", "campaign", "rule") and add < first),
            "proof_before_run": bool(listed and ots is not None and ots < first),
            "certified": bool(v["certified"]), "corrected": bool(v["corrected"])})

    with open(CERT / "decision_ledger.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    def count(pred):
        sel = [r for r in rows if pred(r)]
        return len(sel), sum(r["corrected"] for r in sel), sum(r["certified"] for r in sel)

    n = len(rows)
    before = count(lambda r: r["filed_before_run"])
    after = count(lambda r: not r["filed_before_run"])
    rule = count(lambda r: r["rule_before_run"])
    proof = count(lambda r: r["proof_before_run"])
    eq_after = count(lambda r: not r["filed_before_run"] and re.fullmatch(r"eq\d", r["cell"].split("/")[1]))
    by = defaultdict(list)
    for r in rows:
        by[(r["prereg_file"], r["coverage"])].append(r)

    L = ["# Decision ledger", "",
         "Generated by `scripts/r1_decision_ledger.py` from `noninferiority.json` and the",
         "`PREREGISTRATION_*.md` files in this directory; one row per test is in",
         "`decision_ledger.csv`. Column definitions are in the script's docstring.", "",
         "## Counts", "",
         "| | tests | certified under correction | certified nominally |", "|---|---|---|---|",
         f"| all tests in the family | {n} | {sum(r['corrected'] for r in rows)} | {sum(r['certified'] for r in rows)} |",
         f"| **filed before the cell was first scored** (`filed_before_run`) | **{before[0]}** | **{before[1]}** | {before[2]} |",
         f"| not filed before scoring | {after[0]} | {after[1]} | {after[2]} |",
         f"| of those, EigQ cells (eq1/eq2/eq3) | {eq_after[0]} | {eq_after[1]} | {eq_after[2]} |",
         f"| filed before scoring, counting a regime rule without a recipe list (`rule_before_run`) | {rule[0]} | {rule[1]} | {rule[2]} |",
         f"| Bitcoin-attested proof precedes first scoring (`proof_before_run`) | {proof[0]} | {proof[1]} | {proof[2]} |",
         "",
         "`filed_before_run` rests on commit times (`git_add_utc`), which the anonymous bundle",
         "cannot show; they are released with the repository history on de-anonymisation. The",
         "last row is the subset a reader can verify today from the `.ots` proofs alone. Files",
         "committed before September 2026 (NemoRet, ColPali, the 4b-v2 and",
         "ColModernVBERT rules, slides, ColSmol's rule) were first stamped on 2026-09-04, so their",
         "proofs attest the file as it stood that day, results sections included, and cannot show",
         "that the prediction preceded the scoring. From 2026-09-05 on each file was stamped when",
         "committed and its block follows within minutes to hours.", "",
         "## By registration file", "",
         "| registration file | coverage | tests | git add (UTC) | proof block (UTC) | first scored (UTC), earliest..latest | filed before | corrected |",
         "|---|---|---|---|---|---|---|---|"]
    order = sorted(by, key=lambda k: (FILINGS.get(k[0], ("9",))[0], k[0]))
    for k in order:
        rs = by[k]
        fr = sorted(r["first_run_utc"] for r in rs)
        fb = Counter(r["filed_before_run"] for r in rs)
        L.append(f"| `{k[0]}` | {k[1]} | {len(rs)} | {rs[0]['git_add_utc'] or '-'} | {rs[0]['ots_block_utc']} | "
                 f"{fr[0]} .. {fr[-1]} | {fb[True]} of {len(rs)} | {sum(r['corrected'] for r in rs)} |")
    L += ["",
          "## Notes", "",
          "* `coverage = family`: the file lists the cells entering the battery (parsed from the",
          "  file and asserted equal to the battery's cells). `campaign`: the NemoRet prediction",
          "  file fixes the points and operator families to run, not each recipe. `rule`: the",
          "  4b-v2 and ColModernVBERT rule files fix the regime prediction before the index",
          "  existed, but their recipe lists entered the battery with the results, so these cells",
          "  are not counted as filed before scoring. `prediction`: the ColPali file was",
          "  committed after its cells were scored. `none`: the cells of the first three",
          "  checkpoints (ColEmbed, ColNomic, ColQwen), the 128-d prefix of ColEmbed, the pooling",
          "  ladders and the rotation controls rq/xb, scored in July; no shipped registration",
          "  file covers them.",
          "* The 22 residual-quantisation cells and the four unrotated-control cells are credited",
          "  to their own files, also where the encoder's other cells are not pre-filed.",
          "* `first_run_utc` is the UTC stamp of the run directory. For `cp-mmdocir/*` and",
          "  `d128-mmdocir/*` the shipped numbers come from a 2026-09-30 re-scoring against an int8",
          "  reference; the ledger uses their first scoring on 2026-07-28.",
          "* Per-checkpoint prediction files (`PREREGISTRATION_<checkpoint>.md`, written",
          "  mechanically from the rule once the usable width was measured) are not used for",
          "  ordering: the rule or family file precedes them.", ""]
    (CERT / "decision_ledger.md").write_text("\n".join(L))

    print(f"tests {n}; filed before scoring {before[0]} ({before[1]} certify under correction); "
          f"not filed before {after[0]} ({after[1]} corrected; EigQ cells among them {eq_after[0]})")
    print(f"counting regime-rule-only filings: {rule[0]} ({rule[1]} corrected); "
          f"Bitcoin-attested before scoring: {proof[0]} ({proof[1]} corrected)")
    for k in order:
        rs = by[k]
        print(f"  {k[0]:45s} {k[1]:10s} n={len(rs):3d} before={sum(r['filed_before_run'] for r in rs):3d} "
              f"corrected={sum(r['corrected'] for r in rs)}")


if __name__ == "__main__":
    main()
