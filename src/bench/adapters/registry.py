from bench.adapters.base import EmbeddingAdapter
from bench.config import ModelConfig

_ADAPTERS: dict[str, str] = {
    "qwen3_vl": "bench.adapters.qwen3_vl.Qwen3VLAdapter",
    "nemotron_colembed": "bench.adapters.nemotron_colembed.NemotronColEmbedAdapter",
    "nemoretriever_colembed": "bench.adapters.nemoretriever_colembed.NemoRetrieverColEmbedAdapter",
    "colnomic": "bench.adapters.colnomic.ColNomicAdapter",
    "colpali": "bench.adapters.colpali.ColPaliAdapter",
    "colmodernvbert": "bench.adapters.colmodernvbert.ColModernVBertAdapter",
    "colsmol": "bench.adapters.colsmol.ColSmolAdapter",
    "tomoro_colqwen3": "bench.adapters.tomoro_colqwen3.TomoroColQwen3Adapter",
    "st_text": "bench.adapters.st_text.STTextAdapter",
}


def build_adapter(cfg: ModelConfig) -> EmbeddingAdapter:
    if cfg.adapter not in _ADAPTERS:
        raise KeyError(f"Unknown adapter '{cfg.adapter}'. Available: {sorted(_ADAPTERS)}")
    module_path, cls_name = _ADAPTERS[cfg.adapter].rsplit(".", 1)
    import importlib

    cls = getattr(importlib.import_module(module_path), cls_name)
    return cls(cfg)
