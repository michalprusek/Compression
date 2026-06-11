"""YAML-backed model and dataset configs (configs/models/*.yaml, configs/datasets/*.yaml)."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from bench.paths import CONFIGS_DIR


@dataclass
class ModelConfig:
    name: str
    adapter: str
    hf_id: str
    scoring: str = "cosine"  # "cosine" (single vector) | "maxsim" (late interaction)
    dtype: str = "bfloat16"
    attn_implementation: str | None = None
    query_instruction: str | None = None
    batch_size_text: int = 32
    batch_size_image: int = 8
    max_pixels: int | None = None
    embedding_dim: int | None = None  # Matryoshka truncation for dense models
    extra: dict = field(default_factory=dict)


@dataclass
class DatasetConfig:
    name: str
    hf_ids: list[str]
    languages: list[str] = field(default_factory=lambda: ["english"])
    # which document text fields exist for the text arms
    arms: list[str] = field(default_factory=lambda: ["image", "text-provided", "text-docling"])


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model_config(name: str) -> ModelConfig:
    path = CONFIGS_DIR / "models" / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in (CONFIGS_DIR / "models").glob("*.yaml"))
        raise FileNotFoundError(f"No model config {path}. Available: {available}")
    return ModelConfig(**_load_yaml(path))


def load_dataset_config(name: str) -> DatasetConfig:
    path = CONFIGS_DIR / "datasets" / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in (CONFIGS_DIR / "datasets").glob("*.yaml"))
        raise FileNotFoundError(f"No dataset config {path}. Available: {available}")
    return DatasetConfig(**_load_yaml(path))
