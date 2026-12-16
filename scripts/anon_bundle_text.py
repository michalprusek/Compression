"""Swap the public repository's wording for the anonymous bundle's, inside a bundle copy.

The repository describes itself: its history is public, every registration file is shipped as
filed, the audit documents under docs/ are present. The double-blind bundle built by
scripts/make_anon_artifact.sh differs on each point: it ships no history, it excludes docs/, and
its identity scrub changes four registration files so that their OpenTimestamps proofs no longer
verify (listed in OTS_SCRUB_MANIFEST.txt). The documents shipped in both therefore need a
bundle wording for those sentences, and this script applies it to the bundle copy only.

Each public sentence must occur exactly once in its file. If an edit to the repository text
moves or rewords one, the bundle build stops here instead of shipping a sentence that is false
inside the bundle.

    python3 scripts/anon_bundle_text.py dist/anon      # called by make_anon_artifact.sh
"""
import sys
from pathlib import Path

# (file, public wording, bundle wording)
SWAPS = [
    ("README.md",
     "They contain the directory layout of our machines, so treat them as a record of what was run,\n"
     "not as something to execute unchanged.",
     "They still contain the directory layout of our machines, with host and user names replaced by\n"
     "placeholders, so treat them as a record of what was run, not as something to execute unchanged."),
    ("README.md",
     "The filing times come from the commit\n"
     "history of this repository. The proofs are the part you can check without trusting that history.",
     "The filing times come from our repository\n"
     "history, which is not included here; the proofs are the part you can check yourself."),
    ("README.md",
     "Every registration file is shipped as it was filed, and each of the 33 proofs stamps the SHA-256\n"
     "hash of the file next to it. One proof (`PREREGISTRATION_mmdocir_fill.md.ots`) is still waiting\n"
     "for a block in the copy shipped here, and `ots upgrade <file>.ots` completes it.",
     "Two caveats. One proof (`PREREGISTRATION_mmdocir_fill.md.ots`) was still waiting for a block when\n"
     "this repository was built; `ots upgrade <file>.ots` completes it. And anonymisation interferes\n"
     "with a few proofs: host and repository names in every text file are replaced by placeholders, so\n"
     "a registration file that contained such a name no longer matches its hash and `ots verify` fails\n"
     "on it. `runs/r1_cert/OTS_SCRUB_MANIFEST.txt` lists each affected file with the hash in the proof,\n"
     "the hash of the shipped file and the number of replaced tokens. The original files will be\n"
     "released with the de-anonymised repository."),
    ("runs/r1_cert/REGISTRATION_NOTES.md",
     "The registration files are shipped as they were filed (Section 9). All\n"
     "times are UTC.",
     "The registration files are shipped as they were filed, except for the\n"
     "substitutions listed in `OTS_SCRUB_MANIFEST.txt` (Section 9). All times are UTC."),
    ("runs/r1_cert/REGISTRATION_NOTES.md",
     "The block time is the only filing time a reader can check\n"
     "without trusting our own records.",
     "The block time is the only filing time a reader of this\n"
     "bundle can check."),
    ("runs/r1_cert/REGISTRATION_NOTES.md",
     "commit time for each. Both are our own records, and neither is used below to assign a tier.",
     "commit time for each. Neither can be checked from this bundle, and neither is used below to\n"
     "assign a tier."),
    ("runs/r1_cert/REGISTRATION_NOTES.md",
     "  The commit times behind this count (`git_add_utc`) are constants in the script, and\n"
     "  `python scripts/r1_decision_ledger.py --check-git` re-derives them from the repository history.",
     "  The commit times behind this count (`git_add_utc`) are constants in the script. The bundle\n"
     "  ships no repository history, so a reader cannot check them."),
    ("runs/r1_cert/REGISTRATION_NOTES.md",
     "## 9. Shipped files and their proofs\n"
     "\n"
     "Every registration file is shipped byte for byte as it was filed. Each of the 33 proofs stamps\n"
     "the SHA-256 hash of the file next to it, so no proof depends on a substitution.",
     "## 9. Files whose proof does not verify in this bundle\n"
     "\n"
     "The bundle replaces host and repository names by placeholders in every text file, and the word\n"
     "that these files use for \"fitted on the corpus it is applied to\" by `same-corpus`. Four\n"
     "registration files contained such a token, so their shipped bytes no longer match their proof:\n"
     "`PREREGISTRATION_colembed4b_RULE.md`, `PREREGISTRATION_slides_corpus.md`,\n"
     "`PREREGISTRATION_paired_and_pcabin.md` and `PREREGISTRATION_eigq_crossfit.md`.\n"
     "`OTS_SCRUB_MANIFEST.txt` lists, for each, the digest in the proof, the digest of the shipped\n"
     "file and the number of substituted tokens. Every other proof verifies against its shipped file."),
    ("runs/r1_cert/REGISTRATION_NOTES.md",
     "`matched_width_heads`, `mc_resolution`). Both documents are shipped:\n"
     "`docs/research/benchmark_audit_2026-09-30/README.md` and\n"
     "`docs/research/review_2026-09-30_synthesis.md`.",
     "`matched_width_heads`, `mc_resolution`). Those documents are not shipped."),
    ("runs/r1_cert/REGISTRATION_NOTES.md",
     "Commit hashes in the push log refer to this repository's history: 264 of\n"
     "the 273 distinct commits it lists are reachable from `main` or from an `archive/*` tag (the\n"
     "log also records deleted branches with an all-zero hash).",
     "Commit hashes in the push log refer to the private history, which is\n"
     "released on de-anonymisation."),
    ("runs/r1_cert/decision_ledger.md",
     "`filed_before_run` rests on commit times (`git_add_utc`), which the commit history of\n"
     "this repository shows (`git log --diff-filter=A -- <file>`). The last row rests on the",
     "`filed_before_run` rests on commit times (`git_add_utc`), which the anonymous bundle\n"
     "cannot show because it ships no history. The last row rests on the"),
    ("scripts/r1_decision_ledger.py",
     '         "`filed_before_run` rests on commit times (`git_add_utc`), which the commit history of",\n'
     '         "this repository shows (`git log --diff-filter=A -- <file>`). The last row rests on the",',
     '         "`filed_before_run` rests on commit times (`git_add_utc`), which the anonymous bundle",\n'
     '         "cannot show because it ships no history. The last row rests on the",'),
    ("scripts/r1_decision_ledger.py",
     "    git_add_utc           commit time of the file's first version, kept as constants below,\n"
     "                          read off the repository history on 2026-10-02 (`--check-git`\n"
     "                          re-derives them from a clone of this repository).",
     "    git_add_utc           commit time of the file's first version. The anonymous bundle ships\n"
     "                          no git history, so these are constants below, read off the repository\n"
     "                          history on 2026-10-02 (`--check-git` re-derives them where a\n"
     "                          repository is present). They are released on de-anonymisation."),
    ("scripts/r1_registration_evidence.py",
     "that added the file. It is a constant here, read off the repository history and the hosting\n"
     "service's push log (`runs/r1_cert/host_push_log.csv`).",
     "that added the file. It needs the private history to recompute, so it is a constant here; the\n"
     "commit times in the decision ledger and this push log are released with the history on\n"
     "de-anonymisation."),
]


def apply(bundle: Path) -> int:
    missing = []
    for rel, public, anon in SWAPS:
        path = bundle / rel
        text = path.read_text(encoding="utf-8")
        n = text.count(public)
        if n != 1:
            missing.append(f"{rel}: public wording found {n} times: {public.splitlines()[0][:70]!r}")
            continue
        path.write_text(text.replace(public, anon), encoding="utf-8")
    if missing:
        print("REFUSING: the bundle wording cannot be applied:")
        print("\n".join("  " + m for m in missing))
        return 1
    print(f"bundle wording: {len(SWAPS)} passages in {len({s[0] for s in SWAPS})} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(apply(Path(sys.argv[1])))
