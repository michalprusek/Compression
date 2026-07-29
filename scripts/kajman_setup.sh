#!/bin/bash
# One-time environment setup, run ON kajman from the repo root.
set -euo pipefail
cd /data/prusek/SUJBOT_benchmarks

uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install -e ".[gpu,ocr]"
# flash-attn is only needed by nemotron-colembed; Qwen runs on sdpa
uv pip install flash-attn --no-build-isolation || echo "WARN: flash-attn install failed (nemotron will need it)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
