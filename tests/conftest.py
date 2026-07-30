import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def unit_rows(n, d, rng, pad=0):
    """[n+pad, d] tensor: n random unit rows followed by `pad` zero (padding) rows."""
    x = rng.standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if pad:
        x = np.concatenate([x, np.zeros((pad, d), dtype=np.float32)])
    return torch.from_numpy(x)
