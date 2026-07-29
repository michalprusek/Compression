"""Query-encoding latency: the one term of the inference budget compression cannot touch.

`bench.mvcomp.latency` deliberately times the SCORING path only, because query encoding
is identical across doc-side compression methods. That exclusion is right for *ranking
operators against each other* and wrong for stating an end-to-end query budget: a reader
who sees "binary scores in 11.3 ms, full precision in 1.5 ms" concludes compression costs
7.5x, when both sit on top of a fixed per-query forward pass through a multi-billion
parameter vision-language model that dwarfs the difference.

This script measures that fixed term, so `ms/query` can be reported as
    query encode (this script) + MaxSim scan (bench.mvcomp.latency)
which is what an interactive deployment actually waits for. Corpus-side work -- embedding
every page, fitting the PCA/eq basis, learning PQ codebooks, writing codes -- is offline
and one-time, and is deliberately NOT in this budget.

What is timed, per call, at batch size 1 (the interactive case):
  processor tokenization -> host-to-device transfer -> encoder forward -> device-to-host
  copy of the query multi-vector.
The adapter's `_forward` ends in `.cpu()`, which synchronizes, so the wall-clock around
`embed_texts` needs no explicit `torch.cuda.synchronize()` to be honest.

    PYTHONPATH=src:scripts .venv/bin/python scripts/r1_query_latency.py \
        --model colnomic-multimodal-7b --dataset vidore_v3 --languages english

CONTENDED-GPU GUARD (--max-util, default 25%): refuses to measure while another process
is using the GPU. This is not politeness. An inflated encode time makes the compression
overhead look like a smaller *fraction* of the total, i.e. contention biases the result in
the direction that flatters the paper's claim, so a contended measurement is worse than no
measurement. Pass --allow-contended only to produce an explicitly-labelled upper bound.

Writes `runs/r1_latency/qenc_<model>_<dataset>_<device>.json` as a one-element JSON list,
matching the shape `r1_frontier.py::load_latency` expects (a bare dict would make a
downstream `list.extend()` iterate over keys).
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np


def gpu_utilization() -> list[int]:
    """Utilization percentages of the GPUs THIS PROCESS CAN SEE, via nvidia-smi.

    Honours CUDA_VISIBLE_DEVICES, which matters on a shared node: checking every GPU on
    the box would refuse to measure while an unrelated job saturates a device we are not
    going to touch. nvidia-smi always reports all GPUs in physical order, so we index its
    output by the visible-device list. Returns [] if nvidia-smi is unavailable, in which
    case the caller's guard cannot fire and simply does not block.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    allv = [int(x) for x in out.split() if x.strip().isdigit()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible:
        return allv
    idx = [int(t) for t in visible.split(",") if t.strip().lstrip("-").isdigit()]
    return [allv[i] for i in idx if 0 <= i < len(allv)]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, help="only used to draw realistic query texts")
    ap.add_argument("--languages", default=None)
    ap.add_argument("--n-warmup", type=int, default=20)
    ap.add_argument("--n-measure", type=int, default=100)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--max-util", type=int, default=25,
                    help="refuse to measure if any GPU is busier than this (percent)")
    ap.add_argument("--allow-contended", action="store_true",
                    help="measure anyway; the result is an UPPER BOUND, label it as such")
    a = ap.parse_args()

    if a.device == "cuda" and not a.allow_contended:
        util = gpu_utilization()
        if util and max(util) > a.max_util:
            raise SystemExit(
                f"[abort] visible-GPU utilization {util} exceeds --max-util {a.max_util}%. "
                "Measuring query encoding on a contended GPU inflates it, which biases the "
                "encode-dominates-the-budget claim in our own favour. Wait for an idle GPU, "
                "or pass --allow-contended and label the number an upper bound."
            )

    from bench import paths
    from bench.adapters import build_adapter
    from bench.config import load_dataset_config, load_model_config
    from bench.schema import load_queries

    cfg = load_model_config(a.model)
    langs = a.languages.split(",") if a.languages else load_dataset_config(a.dataset).languages
    texts = load_queries(a.dataset, langs)["text"].tolist()
    if not texts:
        raise SystemExit(f"no queries for dataset={a.dataset} languages={langs}")

    adapter = build_adapter(cfg)
    # Cycle real query texts rather than repeating one string: query length varies and
    # tokenization is part of the cost, so a single short query would understate the term.
    n_total = a.n_warmup + a.n_measure
    seq = [texts[i % len(texts)] for i in range(n_total)]

    times, tok_counts = [], []
    for i, t in enumerate(seq):
        t0 = time.perf_counter()
        emb = adapter.embed_texts([t], is_query=True)
        ms = (time.perf_counter() - t0) * 1e3
        times.append(ms)
        if i >= a.n_warmup:
            tok_counts.append(int(emb[0].shape[0]))

    m = np.array(times[a.n_warmup:])
    util_after = gpu_utilization()
    record = {
        "model": cfg.name, "dataset": a.dataset, "stage": "query_encode",
        "device": "gpu" if a.device == "cuda" else "cpu",
        "median_ms": float(np.median(m)), "p95_ms": float(np.percentile(m, 95)),
        "mean_ms": float(m.mean()), "std_ms": float(m.std(ddof=1)),
        "mean_query_tokens": float(np.mean(tok_counts)),
        "n_warmup": a.n_warmup, "n_measure": a.n_measure, "batch_size": 1,
        "n_distinct_queries": min(len(texts), n_total),
        "gpu_util_after": util_after, "contended": bool(a.allow_contended),
    }
    out = paths.RUNS_DIR / "r1_latency" / f"qenc_{cfg.name}_{a.dataset}_{record['device']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([record], indent=2))
    print(f"[ok] {cfg.name} query encode: median={record['median_ms']:.2f} ms  "
          f"p95={record['p95_ms']:.2f} ms  mean_tokens={record['mean_query_tokens']:.1f}  "
          f"-> {out.name}")


if __name__ == "__main__":
    main()
