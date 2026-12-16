#!/usr/bin/env python3
"""overlay_nixlab6.py PACK_DIR [NIXLAB_REVISION]: replace the six FP16 modules of the LibertAI 1214 2.9 bpw pack (layers.{1,14}.engram.wkv,
layers.{2,8,14,20}.attn.indexer.wk) with nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw's EXL3 ones (engram 6 bit, indexer
wk 8 bit), which TensorFold's plan reads. Writes PACK/serving-1214.safetensors (sorts after model-*), and rewrites the
index, exl3_k_map.json and quantization_config.json (originals kept as *.orig-libertai). Byte ranges only (about 240 MB), standard library only, no GPU.

Why: TensorFold's plan reads these modules as EXL3 tensors; in the LibertAI pack they are plain FP16 weights and the
rank-cache writer stops with MissingTensor on layers.1.engram.wkv. nixlab's pack (also calibrated for TensorFold TP2)
has them in EXL3 with the same mul1 codebook marker. Credit: nixlab (MIT), LibertAIDAI (MIT)."""
import json, os, shutil, struct, sys, hashlib, urllib.request
PK = sys.argv[1]
REV = sys.argv[2] if len(sys.argv) > 2 else "31507125e81c6f4709b224d39955f99691da8576"   # the revision we tested (2026-12-16)
R = f"https://huggingface.co/nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/resolve/{REV}/"
def get(p, a=None, b=None):
    h = {"Range": f"bytes={a}-{b}"} if a is not None else {}
    return urllib.request.urlopen(urllib.request.Request(R + p, headers=h), timeout=300).read()
MODS = ["layers.1.engram.wkv", "layers.14.engram.wkv"] + [f"layers.{l}.attn.indexer.wk" for l in (2, 8, 14, 20)]
nw = json.loads(get("model.safetensors.index.json"))["weight_map"]
nq = json.loads(get("quantization_config.json"))
hdrs, tens = {}, []
for m in MODS:
    for k in sorted(x for x in nw if x.startswith(m + ".")):
        s = nw[k]
        if s not in hdrs:
            n = struct.unpack("<Q", get(s, 0, 7))[0]; hdrs[s] = (8 + n, json.loads(get(s, 8, 8 + n - 1)))
        base, h = hdrs[s]; a, b = h[k]["data_offsets"]
        data = get(s, base + a, base + b - 1); assert len(data) == b - a
        tens.append((k, h[k]["dtype"], h[k]["shape"], data))
hdr, off = {}, 0
for k, dt, sh, d in tens:
    hdr[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(d)]}; off += len(d)
hdr["__metadata__"] = {"format": "pt", "source": "nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw (MIT): " + ", ".join(MODS)}
hb = json.dumps(hdr, separators=(",", ":")).encode(); hb += b" " * (-len(hb) % 8)
out = os.path.join(PK, "serving-1214.safetensors")
with open(out + ".partial", "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb); [f.write(t[3]) for t in tens]
os.replace(out + ".partial", out)
for fn in ("model.safetensors.index.json", "exl3_k_map.json", "quantization_config.json"):
    p = os.path.join(PK, fn)
    if not os.path.exists(p + ".orig-libertai"): shutil.copy2(p, p + ".orig-libertai")
ix = json.load(open(os.path.join(PK, "model.safetensors.index.json.orig-libertai")))
for m in MODS: ix["weight_map"].pop(m + ".weight", None)
for k, *_ in tens: ix["weight_map"][k] = "serving-1214.safetensors"
json.dump(ix, open(os.path.join(PK, "model.safetensors.index.json"), "w"), indent=2)
km = json.load(open(os.path.join(PK, "exl3_k_map.json.orig-libertai"))); km["engram"] = {"1": 6, "14": 6}; km["indexer_wk_bits"] = 8
json.dump(km, open(os.path.join(PK, "exl3_k_map.json"), "w"), indent=2)
q = json.load(open(os.path.join(PK, "quantization_config.json.orig-libertai")))
ts_n = nq.get("tensor_storage", {}); ts = q.get("tensor_storage", {})
for m in MODS:
    if m in ts_n: ts[m] = ts_n[m]
json.dump(q, open(os.path.join(PK, "quantization_config.json"), "w"))
print(len(tens), "tensors,", os.path.getsize(out), "bytes, sha256", hashlib.sha256(open(out, "rb").read()).hexdigest())
for k, dt, sh, _ in tens: print(" ", k, dt, sh)
