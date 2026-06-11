"""Central path resolution. All large artifacts live under DATA_ROOT (on kajman: /data, local disk)."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("BENCH_DATA_ROOT", REPO_ROOT / "data"))

DATASETS_DIR = DATA_ROOT / "datasets"
OCR_DIR = DATA_ROOT / "ocr"
INDEX_DIR = DATA_ROOT / "index"
LOGS_DIR = DATA_ROOT / "logs"
RUNS_DIR = REPO_ROOT / "runs"

CONFIGS_DIR = REPO_ROOT / "configs"

# Keep the HF cache off the NFS home directory; must be set before huggingface_hub is imported.
os.environ.setdefault("HF_HOME", str(DATA_ROOT / "hf_cache"))


def dataset_dir(name: str) -> Path:
    return DATASETS_DIR / name


def ocr_dir(dataset: str, engine: str = "docling") -> Path:
    return OCR_DIR / dataset / engine
