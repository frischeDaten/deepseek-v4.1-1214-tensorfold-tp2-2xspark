# Runbook: DeepSeek-V4.1-Flash-1214 on two DGX Sparks (TensorFold TP2 v0.7.5)

Tested end to end on 2026-12-16; this is what our two-node lane runs in production. Paths below are examples (the
ones `scripts/config.env.example` uses); keep them the same on both nodes.

**What you need**

- Two DGX Spark / GB10 nodes joined by their ConnectX-7 ports (we use both rails), RoCE v2 addresses on that link,
  passwordless ssh between them, docker with the NVIDIA runtime, and `nvcr.io/nvidia/pytorch:26.07-py3` pulled on both.
- Disk per node: ~106 GB rank file + ~203 GB Engram tables + ~4 GB model folder.
- A prep host for the weights (any Linux box; no GPU needed): ~200 GB for the EXL3 download (deletable afterwards)
  plus ~212 GB for the two rank files. It can be one of the Sparks. Building the engine needs aarch64 + docker.
- Time: downloads dominate (~200 GB pack + ~203 GB Engram); building the rank files takes ~7 min each on a CPU host.

Upstream reading that this runbook assumes and does not repeat:
[bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10 `RUNNING.md`](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/blob/v0.7.5/RUNNING.md)
(engine, kit, inputs, launch) and its README's notes on each engine setting.

## 1. Engine (both nodes)

```sh
scripts/build-engine.sh ./engine-bin        # clone fork @ e100ee8b1 (TP2 v0.7.5), apply patches/0001, build, test
for h in RANK0 RANK1; do rsync -a engine-bin/ $h:/var/tmp/tf2/engine-bin/; done
```

`patches/0001-dsv41-TF_RDMA_GID_INDEX.diff` makes the RDMA ring's GID index configurable (`TF_RDMA_GID_INDEX`,
default 5 as upstream). The v0.7.5 line hard-codes index 5. On our Sparks the IPv4 RoCE v2 GID of the fabric address
is index 3, so the unpatched engine cannot open the ring. The older `deepseek-v41-zig` branch read the variable; the
patch restores it on the TP2 branch. If your GID is 5, the patch changes nothing. The fix was first made upstream in
[TensorFold#12](https://github.com/bertholomus/TensorFold/pull/12), following
[recipe issue #11](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/issues/11). We port only the
variable and keep #12's MTU change out, so the ring's wire format stays the same as upstream v0.7.5.

What a good build looks like: the script ends with `BUILD_INFO.txt`, and `zig build test` exits 0. It prints a few
`failed command` lines along the way, as our original build did too. A fresh build from this script (2026-12-16, on
an arm64 host without a GPU, ~45 min with 8 cores) gave the same file sizes as the binaries we serve, with 13–38
bytes differing in `tensorfold-native` and `tf-dsv41-lanes` (embedded IDs), and a bit-identical `tf-dsv41-rank-cache`.

We do not pass `rdma_gather.fatbin`; without `TF_DS_RDMA_KERNELS` the engine uses its embedded copy.

## 2. Kernel kit (both nodes)

```sh
git clone -b v0.7.5 https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10.git recipe
# The kit's image-routing bias, by range requests (67 KB instead of 43 shards). Same bytes in 1017 and 1214.
python3 scripts/fetch_bias_vl.py \
  https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/8108c1f477ea07125394e8be834696f6f9b13cfe/ \
  recipe/kit/vision/gate_bias_vl.safetensors                       # sha256 4745da4b...
recipe/kit/verify_kit.sh --kit recipe/kit PACK/config.json         # makes the RoPE tables, then:
# verify_kit: 383 of 383 files match MANIFEST (git 378, rope 4, bias 1); 0 differ, 0 missing
for h in RANK0 RANK1; do rsync -a recipe/kit/ $h:/var/tmp/tf2/kit/; done
```

## 3. Weights (prep host)

We serve [LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw)
at revision `e7d4ad7cff8b2c89ce8db3323b2a0779f2e23cbe`, with six modules from
[nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw](https://huggingface.co/nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw).

```sh
scripts/hfget.sh LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw e7d4ad7cff8b2c89ce8db3323b2a0779f2e23cbe PACK
python3 scripts/overlay_nixlab6.py PACK          # adds serving-1214.safetensors (24 tensors, 236,326,456 B)
python3 recipe/tools/serving_1017.py PACK --template recipe/chat/chat_template.jinja
                                                 # adds serving-1017.safetensors + chat_template.jinja
```

Why the two extra steps:

1. **Six modules are FP16 in the LibertAI pack** (`layers.{1,14}.engram.wkv`, `layers.{2,8,14,20}.attn.indexer.wk`).
   TensorFold's plan reads them as EXL3 tensors, and `tf-dsv41-rank-cache` stops with `MissingTensor` on
   `layers.1.engram.wkv`. `overlay_nixlab6.py` range-fetches those six modules from nixlab's calibrated 1214 pack
   (Engram 6 bit, indexer `wk` 8 bit, the same `mul1` codebook marker), writes them into `serving-1214.safetensors`,
   and rewrites the index, `exl3_k_map.json` and `quantization_config.json` (originals kept as `*.orig-libertai`).
2. **Markov head names and Engram q/k types.** Next the rank-cache writer wants `mtp.2.markov_head.embed.weight`.
   The recipe's `serving_1017.py` adds the drafter's Markov head under the engine's names and widens the Engram
   `q_weight`/`k_weight` to F32, exactly as it does for 1017. It also adds the recipe's chat template.

The engine maps every `*.safetensors` in the folder in name order, a later file winning; `serving-1017` and
`serving-1214` sort after the `model-*` shards and do not overlap.

> **Newer revisions.** LibertAI's rev2 (`40b48425`, 2026-12-16) renames the Markov head itself and removes some zero
> `compressor.ape` placeholders; its six modules are still FP16. We have not tested rev2, so pin `e7d4ad7c` or expect
> to adapt step 2. nixlab's full pack is built for exactly this setup ("drop-in for TensorFold TP2"). It is a plausible
> one-download alternative; we have not served it.

## 4. Rank files, token map and model folder

```sh
# prep host, no GPU, ~7 min and ~106 GB each
for g in 0 1; do engine-bin/node_inputs.sh PACK CACHE $g 2; done
rsync -a CACHE/rank-cache/rank0of2-*.bin RANK0:/var/tmp/tf1214/cache/rank-cache/
rsync -a CACHE/rank-cache/rank1of2-*.bin RANK1:/var/tmp/tf1214/cache/rank-cache/
for h in RANK0 RANK1; do rsync -a CACHE/dsv41_token_map.json $h:/var/tmp/tf1214/cache/; done

# what rank 0 opens besides its rank file: small files, the vision shard (model-00045-of-00045 in this pack),
# both serving files and the chat template. We copy the same folder to both nodes.
VIS=$(python3 -c 'import json;m=json.load(open("PACK/model.safetensors.index.json"))["weight_map"];print(" ".join(sorted({v for k,v in m.items() if k.startswith(("vision.","aligner.","image_"))})))')
for h in RANK0 RANK1; do (cd PACK && rsync -a config.json tokenizer.json tokenizer_config.json model.safetensors.index.json \
  exl3_k_map.json quantization_config.json encoding chat_template.jinja serving-1017.safetensors serving-1214.safetensors \
  $VIS $h:/var/tmp/tf1214/model/); done
```

The rank-file format and the TP2 split are unchanged between the older `deepseek-v41-zig` engine and v0.7.5. If you
already serve 1017 on the older engine, its rank files work on the new one unchanged, so you can upgrade the engine
first and swap the model second, as we did.

## 5. Engram tables (both nodes)

1214 changed the Engram tables. **Do not reuse the 1017 shards 47/48.**

```sh
# on RANK0 (~203 GB), then copy over the fabric link, not the management network
scripts/hfget.sh deepseek-ai/DeepSeek-V4.1-Flash-1214 8108c1f477ea07125394e8be834696f6f9b13cfe /var/tmp/tf1214/engram \
  '^model-0004[78]-of-00048\.safetensors$'
rsync -a /var/tmp/tf1214/engram/ RANK1-FABRIC-NAME:/var/tmp/tf1214/engram/
```

(`8108c1f4` is the release commit; the later `1589ebaa` only changed the README.)

## 6. Link check

```sh
cat /sys/class/infiniband/rocep1s0f1/ports/1/gid_attrs/types/3    # must say "RoCE v2" at the index you configure
cat /sys/class/infiniband/rocep1s0f1/ports/1/gids/3                # ...and hold the fabric IPv4 (::ffff:a.b.c.d)
```

Do this on both nodes and both devices. After a link flap or a crash of one node we have seen the IPv4 GID move to
another index (the result was `ncclAllGather: unhandled system error` at start). Re-adding the fabric address put it
back at 3.

## 7. Serve

```sh
cp scripts/config.env.example scripts/config.env     # hosts, fabric IP, devices, GID index, paths
scripts/serve-tp2.sh print                           # what will run on each node
scripts/serve-tp2.sh start                           # rank 1, then rank 0; ready in ~45 s
scripts/serve-tp2.sh status
scripts/smoke.sh http://RANK0:8000                   # chat, thinking, json_schema, json_object, tool_choice, image
```

**Window and memory.** The shared window costs about 890 B per position per rank, ~0.9 GiB per node per 1M
positions. With the 2.9 bpw pack (~106 GB per rank) we serve `WINDOW=1048576`, 8 streams. A TTS model also runs on our
rank-1 node. 2M plus that model left rank 1 with 495 MiB during three concurrent long sessions, so we stayed at 1M.
On dedicated nodes you can go higher; measure `MemAvailable` on both nodes under your heaviest load first.

**Optional: GPU clock cap.** GB10 has no power limit (`nvidia-smi -pl` reads N/A) and no voltage offset. A clock
lock lowers the voltage with the clock, so it works as an undervolt:

```sh
sudo nvidia-smi -lgc 0,2000     # we run 2000 MHz on both nodes, from a oneshot systemd unit at boot; undo: nvidia-smi -rgc
```

`nvidia-smi -q` does not show the lock. Check `clocks.sm` under load instead. On our hardware it cost ~6 % prefill,
no decode, and halved peak GPU power. All our numbers in `results/` were measured with it.

## 8. Client notes

- **Thinking:** `chat_template_kwargs: {"thinking": true|false}` (the launcher defaults to off with `--no-thinking`).
- **Structured output** (`response_format` `json_schema` / `json_object`, `tool_choice` `"required"` or a named
  function) is enforced by the engine (libtfgrammar). Also put the schema in the prompt. The grammar fixes the form, not the meaning: with thinking off and the schema only in `response_format`, we repeatedly got
  `{"city": "Munich", "population": 1}`.
- **Control tokens:** with `TENSORFOLD_PLAIN_SPECIALS=1` (set by the launcher), control-token text inside user or tool
  content is tokenized as plain text, the 1214 encoder rule.
- **No prefill yield on TP2:** a long cold prompt (~490K tokens took ~250 s) blocks short chats until it is done.
- **Images:** `image_url` parts with data URLs, in user turns or tool results.

## 9. Upgrading an existing 1017 lane (what we did)

1. Build the v0.7.5 engine and kit next to the old ones (`/var/tmp/tf2/...`); do not touch the old lane's folders.
2. Run 1017 on the new engine with the old rank files and compare: same quality, much faster long sessions (results).
3. Prepare the 1214 inputs (steps 3 to 5) in new folders, serve 1214, and compare again.
4. Switch the production launcher's paths; rollback means pointing them back and restarting.

Reproducibility: every revision above is pinned. `results/inputs.txt` lists the sha256 of the files we add and the
rank-file names our lane loads.
