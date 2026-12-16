"""Third-party evidence for the order 'prediction filed, then test scored'.

Two records that the authors cannot back-date: (a) the push log of the repository's hosting
service (runs/r1_cert/host_push_log.csv, exported from its activity API: when each commit first
reached the server), and (b) the Bitcoin block of each prediction file's OpenTimestamps proof
(decision_ledger.csv, proof_before_run). For every test whose prediction was filed before scoring
(filed_before_run in the decision ledger), report whether either record precedes the first run.
Also the timeline of the margin and the test: the commit that fixed both, its first push, and how
many of the family's tests were scored after each.

HOST_PUSH holds, per prediction file, the time of the first push whose head contains the commit
that added the file. It is a constant here, read off the repository history and the hosting
service's push log (`runs/r1_cert/host_push_log.csv`).

    python scripts/r1_registration_evidence.py      # -> runs/r1_cert/registration_evidence.json
"""
import csv
import datetime as dt
import json
from pathlib import Path

HOST_PUSH = {
    "PREREGISTRATION_colembed4b_RULE.md": "2026-09-03T07:36:54Z",
    "PREREGISTRATION_colmodernvbert_RULE.md": "2026-09-03T07:36:54Z",
    "PREREGISTRATION_colnomic3b_RULE.md": "2026-09-06T09:42:23Z",
    "PREREGISTRATION_colpali.md": "2026-08-06T19:11:44Z",
    "PREREGISTRATION_colsmol_RULE.md": "2026-09-04T16:47:45Z",
    "PREREGISTRATION_nemoret.md": "2026-09-03T07:36:54Z",
    "PREREGISTRATION_resq.md": "2026-09-08T14:18:19Z",
    "PREREGISTRATION_slides_corpus.md": "2026-09-03T18:28:11Z",
    "PREREGISTRATION_tomoro_RULE.md": "2026-09-05T11:13:20Z",
    "PREREGISTRATION_unrotated_control.md": "2026-09-05T11:13:20Z",
}
# The commit that set the margin (0.01 nDCG@10) and the one-sided non-inferiority test, and the
# first push that carried code to the hosting service. The initial push (2026-07-16 12:14:19 UTC,
# first line of host_push_log.csv) holds only the paper draft, which already names both. The
# pilot time is the earliest 92-query run in interaction_deep.json.
MARGIN_COMMIT_UTC = "2026-07-12T13:31:18Z"
MARGIN_PUSH_UTC = "2026-07-16T12:19:44Z"
PILOT_FIRST_SCORED_UTC = "2026-07-11T03:20:15Z"


def t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def main():
    rows = list(csv.DictReader(open("runs/r1_cert/decision_ledger.csv")))
    filed = [r for r in rows if r["filed_before_run"] == "True"]
    per_file, either, corrected = {}, 0, 0
    for r in filed:
        f = r["prereg_file"]
        host = t(HOST_PUSH[f]) < t(r["first_run_utc"])
        ots = r["proof_before_run"] == "True"
        d = per_file.setdefault(f, {"tests": 0, "host_push_utc": HOST_PUSH[f], "host_push_before_run": 0,
                                    "ots_block_before_run": 0, "either_before_run": 0})
        d["tests"] += 1
        d["host_push_before_run"] += host
        d["ots_block_before_run"] += ots
        d["either_before_run"] += host or ots
        either += host or ots
        corrected += (host or ots) and r["corrected"] == "True"
    first_run = min(t(r["first_run_utc"]) for r in rows)
    out = {
        "filed_before_run": len(filed),
        "third_party_record_before_run": either,
        "third_party_and_corrected": corrected,
        "own_commit_record_only": len(filed) - either,
        "host_push_before_run": sum(d["host_push_before_run"] for d in per_file.values()),
        "ots_block_before_run": sum(d["ots_block_before_run"] for d in per_file.values()),
        "per_file": per_file,
        "margin": {
            "pilot_first_scored_utc": PILOT_FIRST_SCORED_UTC,
            "margin_and_test_commit_utc": MARGIN_COMMIT_UTC,
            "margin_and_test_first_push_utc": MARGIN_PUSH_UTC,
            "first_family_run_utc": first_run.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tests_scored_after_commit": sum(t(r["first_run_utc"]) > t(MARGIN_COMMIT_UTC) for r in rows),
            "tests_scored_after_push": sum(t(r["first_run_utc"]) > t(MARGIN_PUSH_UTC) for r in rows),
            "tests": len(rows),
        },
    }
    Path("runs/r1_cert/registration_evidence.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_file"}, indent=1))


if __name__ == "__main__":
    main()
