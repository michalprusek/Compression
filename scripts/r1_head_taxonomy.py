"""Read every encoder's OUTPUT HEAD off its published weights, and say whether it has one.

Why this exists. The paper's claim names the encoder head, and until now "head" was defined by
what Table 1 measures about it (its token geometry). That is a reading of a consequence. The
structural fact underneath is checkable directly, from the weight names in each published
checkpoint, and it is sharper: the three wide checkpoints carry NO output projection at all --
their stored tokens are the backbone's own last hidden states, L2-normalized, so their width is
the backbone's width -- while every narrow checkpoint carries a trained linear projection down
to 128 or 320 dimensions.

That turns the claim into something a reader can verify without a GPU, and it makes the two
manipulations symmetric: prefix-truncating a wide checkpoint inserts a (trivial) projection
where there was none, and the Tomoro heads add a trained one to a backbone whose own release
has none.

Method. Read the safetensors header (an 8-byte little-endian length, then a JSON map) of each
snapshot in the local HuggingFace cache -- no weights are loaded, no model is instantiated, no
network call is made. A projection is any parameter outside the transformer layers whose output
dimension equals the checkpoint's declared token width. For LoRA checkpoints the head may live
in the adapter (colpali-lineage `custom_text_proj`) or in the published base (`linear`), so both
are read, and the adapter's `target_modules` is reported as evidence of which modules trained.

Run where the cache is (the GPU host). Writes runs/r1_cert/head_taxonomy.json.
"""
import argparse
import glob
import json
import os
import re
import struct
from pathlib import Path

OUT = Path("runs/r1_cert/head_taxonomy.json")

# label -> (repo id, declared token width, optional base repo id holding a merged head)
ENCODERS = [
    ("ColEmbed", "nvidia/nemotron-colembed-vl-8b-v2", 4096, None),
    ("NemoRet", "nvidia/llama-nemoretriever-colembed-3b-v1", 3072, None),
    ("NemoRet-1B", "nvidia/llama-nemoretriever-colembed-1b-v1", 2048, None),
    ("4b-v2", "nvidia/nemotron-colembed-vl-4b-v2", 2560, None),
    ("Tomoro-8B", "TomoroAI/tomoro-colqwen3-embed-8b", 320, None),
    ("Tomoro-4B", "TomoroAI/tomoro-colqwen3-embed-4b", 320, None),
    ("ColNomic", "nomic-ai/colnomic-embed-multimodal-7b", 128, None),
    ("ColNomic-3B", "nomic-ai/colnomic-embed-multimodal-3b", 128, None),
    ("ColQwen", "vidore/colqwen2.5-v0.2", 128, None),
    ("ColPali", "vidore/colpali-v1.3", 128, None),
    ("ColModernVBERT", "ModernVBERT/colmodernvbert", 128, None),
    ("ColSmol", "vidore/colSmol-500M", 128, "vidore/ColSmolVLM-Instruct-500M-base"),
]

# A parameter inside the transformer stack, the vision tower or the vision->LLM connector is
# never the output head. NemoRet's Eagle2 connector is called mlp1; it maps the vision tower
# into the LLM's width and sits BEFORE the decoder, so it is not an output projection.
INTERNAL = re.compile(
    r"(\.layers\.|\.blocks\.|vision|visual|embed_tokens|lm_head|patch_embedding|"
    r"position_embedding|connector|modality_projection|^mlp1\.|norm\.|layernorm)", re.I)


def safetensors_keys(path):
    """{name: shape} from a safetensors header. Reads the header only, never the tensors."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    return {k: v["shape"] for k, v in header.items() if k != "__metadata__"}


def repo_keys(cache, repo):
    """{name: shape} across a repo's snapshot, from the shard index when there is one."""
    d = Path(cache) / ("models--" + repo.replace("/", "--"))
    snaps = sorted(d.glob("snapshots/*/"))
    if not snaps:
        return None, None, None
    snap = snaps[-1]
    keys = {}
    index = list(snap.glob("*.safetensors.index.json"))
    if index:
        # the index maps every parameter to its shard; shapes are not in it, so read the shards
        for shard in sorted({v for v in json.load(open(index[0]))["weight_map"].values()}):
            p = snap / shard
            if p.exists():
                keys.update(safetensors_keys(p))
        if not keys:  # shards absent from the cache: fall back to names only
            keys = {k: None for k in json.load(open(index[0]))["weight_map"]}
    else:
        for p in sorted(snap.glob("*.safetensors")):
            keys.update(safetensors_keys(p))
    cfg = snap / "config.json"
    adapter = snap / "adapter_config.json"
    return keys, (json.load(open(cfg)) if cfg.exists() else None), \
        (json.load(open(adapter)) if adapter.exists() else None)


def hidden_size(cfg):
    """The backbone's token width, wherever the checkpoint's config keeps it."""
    if not cfg:
        return None
    if cfg.get("hidden_size"):
        return cfg["hidden_size"]
    for holder in ("llm_config", "text_config", "language_model_config", "text_model_config"):
        sub = cfg.get(holder)
        if isinstance(sub, dict) and sub.get("hidden_size"):
            return sub["hidden_size"]
    return None


def find_head(keys, width):
    """Parameters outside the transformer stack whose OUTPUT dimension is the token width.

    A LoRA pair is reported by its B factor, which is the one carrying the output dimension
    (lora_A: r x in, lora_B: out x r); its presence is what says the head was trained. The
    head's INPUT width is the backbone width it projects from, and for a LoRA head it is
    readable only from the A factor, so both are collected and paired by module name.
    """
    hits = []
    a_in = {}
    for name, shape in sorted(keys.items()):
        if shape and len(shape) == 2 and "lora_A" in name:
            a_in[name.replace("lora_A", "")] = shape[1]
    for name, shape in sorted(keys.items()):
        if INTERNAL.search(name):
            continue
        if shape and len(shape) == 2 and shape[0] == width:
            fan_in = shape[1]
            if "lora_B" in name:
                fan_in = a_in.get(name.replace("lora_B", ""), fan_in)
            hits.append({"name": name, "shape": shape, "in": fan_in, "out": width})
        elif shape is None and ("custom_text_proj" in name or "embedding_proj" in name):
            hits.append({"name": name, "shape": None, "in": None, "out": width})
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.environ.get(
        "HF_HUB_CACHE", str(Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub")))
    args = ap.parse_args()

    out = {"_meta": {"cache": args.cache,
                     "method": "safetensors headers only; no weights loaded, no network"}}
    print(f"cache: {args.cache}\n")
    print(f"{'encoder':16s} {'d':>5s} {'backbone':>9s}  head")
    for label, repo, width, base in ENCODERS:
        keys, cfg, adapter = repo_keys(args.cache, repo)
        if keys is None:
            print(f"{label:16s} {width:5d}  -- not in cache --")
            out[label] = {"repo": repo, "d": width, "error": "not in cache"}
            continue
        head = find_head(keys, width)
        source = "checkpoint"
        if not head and base:
            bkeys, bcfg, _ = repo_keys(args.cache, base)
            if bkeys:
                head = find_head(bkeys, width)
                source = f"base {base}"
                cfg = cfg or bcfg
        hs = hidden_size(cfg)
        rec = {"repo": repo, "d": width, "backbone_hidden": hs,
               "has_projection": bool(head), "head_params": head, "head_source": source,
               "lora_target_modules": (adapter or {}).get("target_modules"),
               "width_equals_backbone": (hs == width) if hs else None}
        out[label] = rec
        rec["head_in"] = head[0]["in"] if head else None
        rec["head_out"] = width if head else None
        # For a LoRA head the A factor's fan-in IS the backbone width, which the checkpoint's
        # own config often does not expose (it names only the adapter). Take it from there.
        if hs is None and head and head[0].get("in"):
            rec["backbone_hidden"] = hs = head[0]["in"]
            rec["backbone_hidden_source"] = "head fan-in"
        desc = ("none (tokens are the backbone's hidden states)" if not head
                else f"{head[0]['name'].split('.')[-3] if 'lora' in head[0]['name'] else head[0]['name'].rsplit('.', 1)[0]}"
                     f"  {head[0]['in']}->{width}")
        flag = "" if not head or hs is None or hs != width else "  <-- square?"
        print(f"{label:16s} {width:5d} {str(hs):>9s}  {desc}{flag}")

    OUT.write_text(json.dumps(out, indent=1))
    wide = [k for k, v in out.items() if k != "_meta" and v.get("has_projection") is False]
    narrow = [k for k, v in out.items() if k != "_meta" and v.get("has_projection") is True]
    print(f"\nno projection ({len(wide)}): {', '.join(wide)}")
    print(f"trained projection ({len(narrow)}): {', '.join(narrow)}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
