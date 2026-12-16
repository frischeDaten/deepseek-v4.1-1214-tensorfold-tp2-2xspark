# DeepSeek-V4.1-Flash-1214 on two DGX Sparks (TensorFold TP2)

A tested runbook for serving **DeepSeek-V4.1-Flash-1214** tensor-parallel over **two** NVIDIA DGX Spark / GB10 nodes
with **TensorFold's two-node engine (v0.7.5 line)**. It is one OpenAI-compatible endpoint with vision, thinking on/off,
enforced structured output and forced tool calls, and a 1M-token context per request.

**Why this exists.** The excellent existing material covers neighbouring setups:

- [bertholomus' two-node recipe](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10) (v0.7.5, now in
  maintenance mode) serves **1017** with its own 2.5 bpw quant.
- [tonyd2wild's repo](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks) moved to **four** Sparks for
  1214 and archived its two-Spark lane on 1017.

Getting 1214 onto two Sparks with the v0.7.5 engine took three fixes that neither covers. This repo writes them down
with the exact revisions we serve.

**The three fixes:**

1. **Six FP16 modules in the LibertAI 1214 pack.** The engine can't read them, and building the rank files fails
   with `MissingTensor`. Fix: take those six modules in EXL3 from nixlab's 1214 pack (`scripts/overlay_nixlab6.py`,
   236 MB by range requests).
2. **Markov head names and Engram q/k types.** Fix: the recipe's own `serving_1017.py` applies to 1214 unchanged.
3. **RDMA GID index hard-coded to 5** in the v0.7.5 engine. Ours is 3. Fix: `patches/0001` reads
   `TF_RDMA_GID_INDEX`, with 5 as the default.

Plus the 1214 specifics: new Engram tables, and plain-text control tokens via `TENSORFOLD_PLAIN_SPECIALS`.

**Start here:** [`RUNBOOK.md`](RUNBOOK.md). **Measurements:** [`results/RESULTS.md`](results/RESULTS.md).
**Credits:** [`CREDITS.md`](CREDITS.md). Nearly everything here is other people's work.

## Results in brief

The same harness ran on 1017 with the old engine, 1017 with v0.7.5, and 1214 with v0.7.5:

- **The new engine on the same 1017 weights:** quality is the same and long sessions are much faster.
  - A turn appended at 500K context takes 3–4.5 s instead of 8–9 s.
  - With three long sessions at once, the slowest chat replies (p90) take 9 s instead of 48 s.
  - Cold prefill is 1,766 tok/s instead of about 1,450.
- **1214 against 1017:**
  - Better reasoning: GPQA 86.7 vs 76.7, with 20–40 % fewer thinking tokens. Long sessions and vision are faster.
  - Equal on the 69-scenario tool eval (97.1).
  - Two deterministic regressions: IFEval-lite 20/22, and one hedged hallucination on a fake-entity trap.

**Compared with the published two-node numbers**, using the recipe's own benchmark client and rows:

- Our lane's 1214 is 4–21 % slower than bertholomus' v0.7.5 on 1017 at 2.5 bpw:
  - single-stream decode 84–144 tok/s (theirs 107–160);
  - 8 streams sustained 165 tok/s (theirs 173);
  - prefill ~2,150 tok/s (theirs ~2,550);
  - decode after a 128K prompt 96 tok/s (theirs 100).
- That is about what our 14 % larger quant costs, plus our down-clocking. Both Sparks run with the GPU clock capped at
  2,000 MHz (stock boost ~2,450) for lower power draw: ~6 % less prefill speed, unchanged decode, about half the peak
  GPU power. Details: [`results/RESULTS.md`](results/RESULTS.md).

## Layout

| Path | What |
|---|---|
| `RUNBOOK.md` | engine → kit → weights → rank files → Engram → link check → serve → client notes |
| `scripts/build-engine.sh` | clone the fork at the v0.7.5 commit, apply the patch, build in the NVIDIA container |
| `scripts/overlay_nixlab6.py` | the six-module overlay (standard library only, pinned revision) |
| `scripts/fetch_bias_vl.py` | the kit's image-routing bias by range requests (67 KB instead of 43 shards) |
| `scripts/hfget.sh` | resumable Hugging Face download with size checks (curl only) |
| `scripts/serve-tp2.sh`, `config.env.example` | two-node launcher (from the recipe's `serve.sh`), site settings in one file |
| `scripts/kit_bench_rows.sh` | the recipe's benchmark rows (its own `kit_bench.py`) for a like-for-like comparison |
| `scripts/smoke.sh` | post-start checks: chat, thinking, json_schema, json_object, tool_choice, image |
| `patches/0001-dsv41-TF_RDMA_GID_INDEX.diff` | configurable RoCE GID index for the TP2 engine |
| `results/` | measurements and the sha256 of every input we serve |

No weights and no engine source are included. Everything is downloaded from, and licensed by, its authors.

## Status

Serving in production on our two Sparks since 2026-12-16. We report what we ran. Issues and corrections are
welcome, especially if you run nixlab's full pack or LibertAI's rev2, which we have not tested.

License: Apache-2.0 (see `NOTICE` for the parts adapted from BertholomusAI's recipe).
