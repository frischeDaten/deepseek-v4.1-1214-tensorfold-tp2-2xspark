#!/usr/bin/env python3
"""fetch_bias_vl.py BASE_URL OUT_FILE: copy the 43 ffn.gate.bias_vl tensors (the image-routing biases the kit's
vision/gate_bias_vl.safetensors holds) out of DeepSeek's original checkpoint with HTTP range requests, byte for byte,
instead of downloading the 43 shards that hold them. Standard library only.
BASE_URL e.g. https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/8108c1f477ea07125394e8be834696f6f9b13cfe/
The result's sha256 is 4745da4b... for both 1017 and 1214 (the tensors did not change), which kit/verify_kit.sh accepts."""
import json, struct, hashlib, urllib.request
import sys
R=sys.argv[1] if sys.argv[1].endswith("/") else sys.argv[1]+"/"
OUT=sys.argv[2]
def get(path, a=None, b=None):
    h={"Range":f"bytes={a}-{b}"} if a is not None else {}
    return urllib.request.urlopen(urllib.request.Request(R+path,headers=h),timeout=120).read()
wm=json.loads(get("model.safetensors.index.json"))["weight_map"]
names=sorted(k for k in wm if k.endswith(".ffn.gate.bias_vl")); print(len(names),"tensors in",len({wm[k] for k in names}),"shards")
hdrs={}
data,hdr,off=[],{},0
for k in names:
    s=wm[k]
    if s not in hdrs:
        n=struct.unpack("<Q",get(s,0,7))[0]; hdrs[s]=(8+n,json.loads(get(s,8,8+n-1)))
    base,h=hdrs[s]; t=h[k]; a,b=t["data_offsets"]; raw=get(s,base+a,base+b-1)
    assert t["dtype"]=="F32" and len(raw)==b-a
    hdr[k]={"dtype":t["dtype"],"shape":t["shape"],"data_offsets":[off,off+len(raw)]}; data.append(raw); off+=len(raw)
hdr["__metadata__"]={"source": "deepseek-ai/DeepSeek-V4.1-Flash (MIT): the ffn.gate.bias_vl tensors, byte for byte"}
js=json.dumps(hdr).encode(); js+=b" "*(-len(js)%8)
blob=struct.pack("<Q",len(js))+js+b"".join(data)
open(OUT,"wb").write(blob)
print(len(names),"tensors",len(blob),"bytes sha256",hashlib.sha256(blob).hexdigest())
