#!/usr/bin/env python3
"""norms-only base checkpoint for the engine's DenseStore (bf16 norms exactly as in the official INT4 repo).
Run after make-glimmer-pack.py with the same OUT and CACHE_DIR."""
import json, os, struct, numpy as np, pathlib, sys
OUT = pathlib.Path(sys.argv[1]); C = pathlib.Path(os.environ.get("CACHE_DIR", "int4-side")); M = "model.language_model."
names = [M + "norm.weight"] + [f"{M}layers.{l}.{n}.weight" for l in range(52) for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")]
h, blob, off = {}, [], 0
for n in names:
    b = np.load(C / (n + ".npy")); assert b.dtype == np.uint16 and b.shape == (6656,), (n, b.dtype, b.shape)
    b = b.tobytes(); h[n] = {"dtype": "BF16", "shape": [6656], "data_offsets": [off, off + len(b)]}; off += len(b); blob.append(b)
hj = json.dumps(h).encode(); hj += b" " * (-len(hj) % 8)
fn = "model-norms.safetensors"
(OUT / fn).write_bytes(struct.pack("<Q", len(hj)) + hj + b"".join(blob))
(OUT / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": off}, "weight_map": {n: fn for n in names}}, indent=1))
print("norm tensors", len(names), "bytes", off)
