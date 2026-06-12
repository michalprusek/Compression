"""Generation eval, phase 2: reference-anchored LLM judging + paired significance.

Each candidate answer is graded against the dataset's human-verified reference answer
(0 = incorrect, 1 = partially correct, 2 = correct). The judge sees the reference, which
anchors the grading and limits self-preference bias (the judge model also generated the
answers). Arms are compared pairwise on common queries with a sign-flip permutation test.
"""

import json
import logging
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench import paths
from bench.genai.answers import load_answers

log = logging.getLogger(__name__)

JUDGE_PROMPT = """You are grading an answer to a document question against a reference answer.

Question: {question}

Reference answer (ground truth): {reference}

Candidate answer: {candidate}

Grade the candidate:
2 = correct (matches the reference in substance; wording may differ)
1 = partially correct (some key information right, some missing or wrong)
0 = incorrect (contradicts the reference, irrelevant, or "NOT FOUND" while the reference exists)

Reply with ONLY a JSON object: {{"grade": <0|1|2>}}"""


def _judge_one(endpoint: str, model: str, question: str, reference: str, candidate: str) -> int | None:
    import requests

    resp = requests.post(
        f"{endpoint}/chat/completions",
        json={
            "model": model,
            "temperature": 0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(question=question, reference=reference, candidate=candidate),
                }
            ],
        },
        timeout=300,
    )
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    m = re.search(r'"grade"\s*:\s*([012])', text) or re.search(r"\b([012])\b", text)
    if m is None:
        log.warning("unparseable judge output: %r", text[:120])
        return None
    return int(m.group(1))


def judge_dir(gen_dir: Path, dataset: str, endpoint: str, model: str, workers: int = 8) -> dict[str, int]:
    answers = load_answers(dataset)
    out_file = gen_dir / "judgments.jsonl"
    done = set()
    if out_file.exists():
        with open(out_file) as f:
            done = {json.loads(line)["query_uid"] for line in f}
    records = []
    with open(gen_dir / "answers.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            if rec["query_uid"] not in done and answers.get(rec["query_uid"], "").strip():
                records.append(rec)
    log.info("judging %s: %d to grade (%d done)", gen_dir.name, len(records), len(done))

    def grade(rec):
        try:
            g = _judge_one(endpoint, model, rec["question"], answers[rec["query_uid"]], rec["answer"])
            return {"query_uid": rec["query_uid"], "grade": g}
        except Exception as e:  # noqa: BLE001
            log.error("judge failed for %s: %s", rec["query_uid"], e)
            return None

    with open(out_file, "a") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(grade, records):
            if rec is not None and rec["grade"] is not None:
                out.write(json.dumps(rec) + "\n")
                out.flush()

    grades = {}
    with open(out_file) as f:
        for line in f:
            rec = json.loads(line)
            grades[rec["query_uid"]] = rec["grade"]
    return grades


def compare_arms(grades_a: dict, grades_b: dict, name_a: str, name_b: str, n_perm: int = 20000) -> str:
    common = sorted(set(grades_a) & set(grades_b))
    diffs = [grades_a[q] - grades_b[q] for q in common]
    mean_a = sum(grades_a[q] for q in common) / len(common)
    mean_b = sum(grades_b[q] for q in common) / len(common)
    wins = sum(d > 0 for d in diffs)
    losses = sum(d < 0 for d in diffs)
    ties = len(diffs) - wins - losses
    observed = sum(diffs) / len(diffs)
    rng = random.Random(42)
    extreme = sum(
        1
        for _ in range(n_perm)
        if abs(sum(d * rng.choice((1, -1)) for d in diffs) / len(diffs)) >= abs(observed)
    )
    p = (extreme + 1) / (n_perm + 1)
    return (
        f"{name_a} vs {name_b} (n={len(common)} common queries)\n"
        f"  mean grade: {name_a}={mean_a:.3f}  {name_b}={mean_b:.3f}  diff={observed:+.3f}\n"
        f"  win/tie/loss for {name_a}: {wins}/{ties}/{losses}\n"
        f"  sign-flip permutation p-value: {p:.4f}"
    )


def judge_and_compare(gen_dirs: list[str], dataset: str, endpoint: str, model: str) -> str:
    all_grades = {}
    for name in gen_dirs:
        d = paths.RUNS_DIR / name
        all_grades[name] = judge_dir(d, dataset, endpoint, model)
    lines = []
    for name, g in all_grades.items():
        vals = list(g.values())
        lines.append(f"{name}: n={len(vals)} mean grade={sum(vals) / max(1, len(vals)):.3f}")
    names = list(all_grades)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            lines.append("")
            lines.append(compare_arms(all_grades[names[i]], all_grades[names[j]], names[i], names[j]))
    return "\n".join(lines)
