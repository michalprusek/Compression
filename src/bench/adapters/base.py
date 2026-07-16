"""Adapter protocol: every embedding model plugs in as one subclass + one YAML config.

Dense models (scoring="cosine") return np.float16 [n, dim] L2-normalized matrices.
Late-interaction models (scoring="maxsim") may return whatever their scorer consumes
(padded tensors / lists of per-token tensors); the retrieval engine only moves data
through embed_* and score().
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from PIL import Image

from bench.config import ModelConfig

Image.MAX_IMAGE_PIXELS = None  # benchmark pages can exceed PIL's decompression-bomb default


class EmbeddingAdapter(ABC):
    scoring: ClassVar[str]  # "cosine" | "maxsim"

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    @abstractmethod
    def embed_texts(self, texts: list[str], is_query: bool = False) -> Any: ...

    @abstractmethod
    def embed_images(self, image_paths: list[str]) -> Any: ...

    @abstractmethod
    def score(self, query_embeddings: Any, doc_embeddings: Any) -> Any:
        """Return a [n_queries, n_docs] score matrix (np.ndarray or torch.Tensor)."""


def load_rgb(path: str, max_pixels: int | None = None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if max_pixels and img.width * img.height > max_pixels:
        scale = (max_pixels / (img.width * img.height)) ** 0.5
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    return img
