"""Reference answers for the generation eval (ViDoRe v3 ships human-verified answers)."""

import logging

import pandas as pd
from datasets import load_dataset

from bench.datasets.vidore_v3 import SUBSETS
from bench.paths import dataset_dir

log = logging.getLogger(__name__)


def prepare_answers(dataset: str) -> None:
    if dataset != "vidore_v3":
        raise NotImplementedError("reference answers currently implemented for vidore_v3 only")
    rows = []
    for subset in SUBSETS:
        q = load_dataset(f"vidore/vidore_v3_{subset}", "queries", split="test").to_pandas()
        for row in q.itertuples(index=False):
            rows.append(
                {
                    "query_uid": f"{subset}/{row.query_id}/{row.language}",
                    "answer": str(row.answer) if row.answer is not None else "",
                }
            )
    df = pd.DataFrame(rows)
    out = dataset_dir(dataset) / "answers.parquet"
    df.to_parquet(out, index=False)
    n_empty = (df["answer"].str.strip() == "").sum()
    log.info("answers ready: %d rows (%d empty) -> %s", len(df), n_empty, out)


def load_answers(dataset: str) -> dict[str, str]:
    df = pd.read_parquet(dataset_dir(dataset) / "answers.parquet")
    return dict(zip(df["query_uid"], df["answer"]))
