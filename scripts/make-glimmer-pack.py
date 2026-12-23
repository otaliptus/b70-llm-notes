#!/usr/bin/env python3
"""Exact B-Line QAT pack for Muse Glimmer 1.5 30B: 4-bit codes from the local official GGUF (Q4_K holds the gs=256 grid),
fp16 scales / offsets and bf16 norms by HTTP range from meta-models/Muse-Glimmer-1.5-30B-INT4. Verifies codes of every
tensor against random ranges of the original packed bytes, so a mismatch stops the build.
The matrices go to OUT/qat; the engine also wants a base pack with the norms only (scripts/make-glimmer-base.py).
Usage: PYTHONPATH=llama.cpp/gguf-py make-glimmer-pack.py OUT Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"""
import os, sys, json, struct, pathlib, time, numpy as np, requests   # needs llama.cpp's gguf-py on PYTHONPATH
from gguf import GGUFReader
R = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/resolve/main/"
OUT = pathlib.Path(sys.argv[1]); (OUT / "qat").mkdir(parents=True, exist_ok=True)
CACHE = pathlib.Path(os.environ.get("CACHE_DIR", "int4-side")); CACHE.mkdir(parents=True, exist_ok=True)
H, I, L, V = 6656, 19968, 52, 202048
S = requests.Session()
def get(rel, a, b):
    for t in range(8):
        try:
            r = S.get(R + rel, headers={"Range": f"bytes={a}-{b-1}"}, timeout=90)
            if r.status_code == 206 and len(r.content) == b - a: return r.content
        except requests.RequestException: pass
        time.sleep(1 + 2 * t)
    raise SystemExit(f"range read failed {rel} {a}-{b}")
idx = json.loads(S.get(R + "model.safetensors.index.json", timeout=60).text)["weight_map"]
HD = {}
for rel in sorted(set(idx.values())):
    n = struct.unpack("<Q", get(rel, 0, 8))[0]; HD[rel] = (json.loads(get(rel, 8, 8 + n)), 8 + n)
def tensor(name):
    rel = idx[name]; h, base = HD[rel]; t = h[name]; a, b = t["data_offsets"]; return rel, t, base + a, base + b
def small(name):
    c = CACHE / (name + ".npy")
    if c.exists(): return np.load(c)
    rel, t, a, b = tensor(name)
    dt = {"F16": np.float16, "BF16": np.uint16}[t["dtype"]]
    x = np.frombuffer(get(rel, a, b), dt).reshape(t["shape"]); np.save(c, x); return x
G = {t.name: t for t in GGUFReader(sys.argv[2]).tensors}
rng = np.random.default_rng(7); NCHK = 0
def codes(gname, n, k):
    """[n][k] uint8 codes from Q4_K: qs is 4 runs of 64 weights, 32 bytes each: low nibble first 32, high nibble next 32"""
    a = np.asarray(G[gname].data).reshape(-1, 144)
    assert a.shape[0] == n * k // 256, gname
    q = a[:, 16:].reshape(-1, 4, 32)
    return np.stack([q & 15, q >> 4], axis=2).reshape(n, k)
def unperm(x, n):
    """undo llama.cpp's rotary row order of q / k: [heads][64][2] back to [heads][2][64]"""
    return np.ascontiguousarray(x.reshape(n // 128, 64, 2, -1).swapaxes(1, 2).reshape(n, -1))
PERM = None
def pack(c): return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8)
def mod(hf, gname, n, k):
    global NCHK
    c = codes(gname, n, k); perm = ".attn_q." in gname or ".attn_k." in gname
    if perm:
        cand = unperm(c, n); rel, t, a, b = tensor(hf + ".weight_packed"); head = get(rel, a, a + 4 * k // 2)
        if head == pack(cand)[:4].tobytes(): c = cand
        elif head == pack(c)[:4].tobytes(): perm = False
    p = pack(c); s = small(hf + ".weight_scale"); o = small(hf + ".weight_offset")
    rel, t, a, b = tensor(hf + ".weight_packed")
    assert t["shape"] == [n, k // 2] and s.shape == (n, k // 256) == o.shape, (hf, t, s.shape)
    flat = p.reshape(-1)
    for w in (0, int(rng.integers(0, flat.size - 32768))):
        if get(rel, a + w, a + w + 32768) != flat[w:w + 32768].tobytes(): raise SystemExit(f"CODES DIFFER {hf} at {w}")
        NCHK += 32768
    # and the GGUF's own scale / minimum agree with the original's
    g = np.asarray(G[gname].data).reshape(-1, 144); d = g[:, 0:2].copy().view(np.float16)[:, 0]
    if perm: d = unperm(d.reshape(n, -1), n).reshape(-1)
    if not np.array_equal(d.view(np.uint16), np.asarray(s).reshape(-1).view(np.uint16)): print("note: gguf d != scale", hf, int((d != s.reshape(-1)).sum()))
    return p, s, o
def blocks(p, n, k):
    return np.ascontiguousarray(p.reshape(n // 16, 16, k // 128, 64).transpose(2, 0, 3, 1))
def wmat(f, m, n, k):
    p, s, o = m; f.write(blocks(p, n, k).tobytes()); f.write(np.ascontiguousarray(s.T).tobytes()); f.write(np.ascontiguousarray(o.T).tobytes())
M = "model.language_model."
p, s, o = mod(M + "embed_tokens", "token_embd.weight", V, H)
with open(OUT / "qat/embed.bin", "wb") as f: [f.write(np.ascontiguousarray(x).tobytes()) for x in (p, s, o)]
head = "lm_head" if "lm_head.weight_packed" in idx else M + "lm_head"
with open(OUT / "qat/head.bin", "wb") as f: wmat(f, mod(head, "output.weight", V, H), V, H)
norms = open(OUT / "qat/norms.bin", "wb"); norms.write(small(M + "norm.weight").tobytes())
def layer(l):
    P, g = f"{M}layers.{l}.", f"blk.{l}."
    with open(OUT / f"qat/layer-{l:03d}.bin", "wb") as f:
        for a, b, n, k in (("q_proj", "attn_q", 4096, H), ("k_proj", "attn_k", 256, H), ("v_proj", "attn_v", 256, H), ("gate_proj", "attn_gate", 4096, H), ("o_proj", "attn_output", H, 4096)):
            wmat(f, mod(P + "self_attn." + a, g + b + ".weight", n, k), n, k)
        A, B = mod(P + "mlp.gate_proj", g + "ffn_gate.weight", I, H), mod(P + "mlp.up_proj", g + "ffn_up.weight", I, H)
        f.write(np.ascontiguousarray(np.concatenate([blocks(A[0], I, H), blocks(B[0], I, H)], axis=1)).tobytes())
        for j in (1, 2): f.write(np.ascontiguousarray(np.concatenate([A[j].T, B[j].T], axis=1)).tobytes())
        wmat(f, mod(P + "mlp.down_proj", g + "ffn_down.weight", H, I), H, I)
    r = b"".join(small(P + nm + ".weight").tobytes() for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"))
    print("layer", l, flush=True); return r
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as ex:
    for r in ex.map(layer, range(L)): norms.write(r)
norms.close()
for fn in ("config.json", "chat_template.jinja", "generation_config.json", "tokenizer_config.json", "tokenizer.json"):
    (OUT / fn).write_bytes(S.get(R + fn, timeout=120).content)
print("DONE", NCHK, "code bytes compared with the original, all equal")
