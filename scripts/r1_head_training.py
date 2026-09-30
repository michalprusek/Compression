"""How much of each projected checkpoint's head was actually trained -- from published weights.

For every projected checkpoint the stored head is either a full layer in the checkpoint (Tomoro),
a base-repository layer plus a PEFT LoRA update (ColPali, ColQwen, ColNomic 7B/3B,
ColModernVBERT), or a layer shipped next to an adapter that never attached to it (ColSmol: the
adapter targets `custom_text_proj`, the module is named `linear`). Reads safetensors headers and
only the head tensors over HTTP range requests (curl), no model load, no GPU.

    python scripts/r1_head_training.py   -> runs/r1_cert/head_training.json
"""
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

HF = "https://huggingface.co"
OUT = Path("runs/r1_cert/head_training.json")


def rng(url, a, b):
    return subprocess.run(["curl", "-sL", "-r", f"{a}-{b}", url], capture_output=True, check=True).stdout


def header(url):
    n = struct.unpack("<Q", rng(url, 0, 7))[0]
    return n, json.loads(rng(url, 8, 7 + n))


def load(raw, dt, shape):
    if dt == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    return np.frombuffer(raw, dtype={"F32": np.float32, "F16": np.float16}[dt]).astype(np.float32).reshape(shape)


def tensor(url, suffix):
    n, h = header(url)
    key = next(k for k in h if k.endswith(suffix))
    s, e = h[key]["data_offsets"]
    return load(rng(url, 8 + n + s, 8 + n + e - 1), h[key]["dtype"], h[key]["shape"])


def base_file(base, suffix):
    idx = subprocess.run(["curl", "-sL", f"{HF}/{base}/raw/main/model.safetensors.index.json"],
                         capture_output=True).stdout
    try:
        return next(v for k, v in json.loads(idx)["weight_map"].items() if k.endswith(suffix))
    except Exception:
        return "model.safetensors"


LORA = [("ColPali", "vidore/colpali-v1.3", "vidore/colpaligemma-3b-pt-448-base", True),
        ("ColQwen", "vidore/colqwen2.5-v0.2", "vidore/colqwen2.5-base", True),
        ("ColNomic-7B", "nomic-ai/colnomic-embed-multimodal-7b", "nomic-ai/colqwen2.5-7B-base", True),
        ("ColNomic-3B", "nomic-ai/colnomic-embed-multimodal-3b", "vidore/colqwen2.5-base", True),
        ("ColModernVBERT", "ModernVBERT/colmodernvbert", "ModernVBERT/colmodernvbert-base", False)]


def main():
    out = {"_meta": {"method": "safetensors headers + head tensors via HTTP range; relative "
                     "Frobenius norm of the LoRA update (alpha/r) B A against the base layer",
                     "random_base_documented": "base README states untrained / randomly "
                     "initialized projection (True) or does not say (False)"}}
    for name, ad, base, documented in LORA:
        cfg = json.loads(subprocess.run(["curl", "-sL", f"{HF}/{ad}/raw/main/adapter_config.json"],
                                        capture_output=True).stdout)
        au = f"{HF}/{ad}/resolve/main/adapter_model.safetensors"
        A = tensor(au, "custom_text_proj.lora_A.weight")
        B = tensor(au, "custom_text_proj.lora_B.weight")
        W = tensor(f"{HF}/{base}/resolve/main/{base_file(base, 'custom_text_proj.weight')}",
                   "custom_text_proj.weight")
        dW = (cfg["lora_alpha"] / cfg["r"]) * B @ A
        out[name] = {"kind": "base layer + LoRA", "adapter": ad, "base": base, "rank": cfg["r"],
                     "shape": list(W.shape), "rel_update_norm": float(np.linalg.norm(dW) / np.linalg.norm(W)),
                     "random_base_documented": documented}
    ft = tensor(f"{HF}/vidore/colSmol-500M/resolve/main/1_Dense/model.safetensors", "linear.weight")
    b0 = tensor(f"{HF}/vidore/ColSmolVLM-Instruct-500M-base/resolve/main/model.safetensors", "linear.weight")
    out["ColSmol"] = {"kind": "shipped head vs base init", "max_abs_diff": float(np.abs(ft - b0).max()),
                      "untrained": bool(np.abs(ft - b0).max() == 0.0), "shape": list(ft.shape),
                      "random_base_documented": True}
    for name, repo, key in (("Tomoro-8B", "TomoroAI/tomoro-colqwen3-embed-8b", "embedding_proj_layer.weight"),
                            ("Tomoro-4B", "TomoroAI/tomoro-colqwen3-embed-4b", "embedding_proj_layer.weight")):
        out[name] = {"kind": "full layer in the checkpoint", "repo": repo, "tensor": key}
    OUT.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k != "_meta":
            print(k, {x: v[x] for x in v if x in ("rel_update_norm", "max_abs_diff", "untrained")})


if __name__ == "__main__":
    main()
