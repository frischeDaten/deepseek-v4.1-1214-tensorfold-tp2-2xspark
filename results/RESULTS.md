# Results (2026-12-16)

Two comparisons:

1. Against the published two-node numbers, with the same benchmark client.
2. Our own suite across engine and model versions.

## 1. Against the published two-node numbers

### Same client, same rows: bertholomus' v0.7.5 table

We ran the rows of the
[recipe's v0.7.5 README table](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/tree/v0.7.5#v075-2026-11-04-rounds-of-64-rows-pools-of-32-streams)
against our lane:

- The client and prompts are the recipe's own (`tools/kit_bench.py`, `scripts/kit_bench_rows.sh`).
- Greedy, with DSpark drafting.
- Medians of 3, or of 9 for the concurrent rows.
- Raw rows: `kit_bench/`.

The two lanes differ in the model, the quant size and the serving shape:

| | bertholomus v0.7.5 (published) | this runbook |
|---|---|---|
| Model and quant | 1017, their EXL3 2.5 bpw | **1214**, LibertAI EXL3 2.9 bpw + 6 nixlab modules |
| Rank file | ~93 GB per node | ~106 GB per node |
| Shape | 32 streams, 7.3M window, dedicated nodes | 8 streams, 1M window, a TTS model on rank 1's node |
| Engine | e100ee8b1 | e100ee8b1 + GID patch |
| GPU clock | not stated (presumably stock, boost ~2,450 MHz) | **capped at 2,000 MHz** on both nodes (`nvidia-smi -lgc 0,2000`), see below |

| Row (tok/s) | bertholomus v0.7.5, 1017 2.5 bpw | **ours, 1214 2.9 bpw** | Δ |
|---|---|---|---|
| Decode, set a: code / prose / structured (512 tokens) | 106.5 / 60.7 / 118.9 | 84.0 / 54.1 / 104.9 | −21 / −11 / −12 % |
| Decode, set b: code / prose / structured (384 tokens) | 113.5 / 68.3 / 159.7 | 96.5 / 62.1 / 144.1 | −15 / −9 / −10 % |
| 2 streams, set b, aggregate (median of 9) | 96.2 | 85.3 | −11 % |
| 4 streams, set b, aggregate (median of 9) | 137.7 | 122.7 | −11 % |
| 4 streams sustained 90 s, aggregate | 153.0 | 137.0 | −10 % |
| 8 streams sustained 90 s, aggregate | 172.9 | 165.0 | −5 % |
| 16 / 24 / 32 streams sustained | 217.9 / 242.2 / 248.6 | – (we serve 8 streams) | |
| Prompt 8K / 32K / 64K / 128K | 2,434 / 2,550 / 2,573 / 2,543 | 2,017 / 2,125 / 2,176 / 2,161 | −17 / −17 / −15 / −15 % |
| Decode after a 128K prompt (median of 3, seeds 1023–1025) | 100.1 | 95.9 | −4 % |

Every decode row produced identical texts across its three repeats.

**Reading it:**

- Our lane carries about 14 % more weight bytes per token (2.9 vs 2.5 bpw), and that is roughly the size of the decode
  gap. Decode on GB10 is bound by memory bandwidth.
- **Our Sparks are down-clocked.** The GPU clock is locked to 2,000 MHz for power headroom, against a stock boost of
  ~2,450 MHz. The bench client recorded a 1,989 MHz maximum during the runs.
  - We measured the cap on another model on the same hardware (single-request prefill, 4-stream decode): prefill −6 %,
    decode unchanged (memory-bound), peak GPU power −47 % (69.6 → 36.9 W), and about −8 °C.
  - So roughly 6 points of the 15–17 % prefill gap are the clock, and the rest is the larger quant. Decode rows are
    essentially unaffected.
  - We run it this way for reliability: both units have cut out under sustained high power draw before.
- Decode speed also depends on how well the DSpark drafter guesses, which differs between models and texts. The
  per-prompt differences mix both effects.
- If raw speed matters more to you than the 2.9 bpw pack's precision, a 2.5 bpw 1214 quant should close most of the gap.
  We know of none yet.

### Other published two-node numbers (different harness)

[tonyd2wild's archived two-Spark lane](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks/tree/main/archive/runs/2026-10-18-1017-tensorfold-tp2)
ran 1017 with the LibertAI 2.9 bpw pack (the same quant family as ours) on the older `deepseek-v41-zig` engine (`3ff3b2a`). Its client is Tech2Wild's prompt set v1 (C1 = one user). It published:

- 73.1 tok/s for one user; 106.0 / 135.8 for 2 / 4 users;
- cold prefill of 2,180 / 2,200 / 2,135 tok/s at 11.6K / 46.8K / 93.3K;
- 97.1 on the 69-scenario eval.

Our 69-scenario result is also 97.1, on both 1017 and 1214 with the new engine (table below). The harnesses differ,
so we don't line up the speed numbers row by row.

## 2. Our own suite: old engine → new engine → 1214

Two DGX Sparks, both rails, the inputs in `inputs.txt`. Three columns on the same harness and clients:

- **1017 old engine:** our October production, the `deepseek-v41-zig` branch @ 6366d2c, kit v0.6.1, LibertAI 1017
  EXL3 2.9 bpw, 4 streams, 1M window.
- All three columns ran with the 2,000 MHz GPU clock cap described above.
- **1017 new engine** and **1214 new engine:** this runbook's engine and kit, 8 streams, a 2M window during the tests
  (production runs 1M), with another GPU service (TTS) running on rank 1's node.

Most rows come from our private regression suite, run unchanged since October (sampled, thinking off unless noted).
The 69-scenario tool eval is [tonyd2wild/2Wild-Model-Eval](https://github.com/tonyd2wild/2Wild-Model-Eval), run as
published. Small samples: treat single-point differences as noise; the repeated misses below were deterministic.

| Test | 1017 old engine | 1017 new engine | 1214 new engine |
|---|---|---|---|
| MMLU (300) | 89.3 | 89.3 | 89.7 |
| GSM8K (250) | 98.8 | 98.8 | 98.8 |
| HumanEval (164) | 96.3 | 96.3 | 95.7 |
| AIME25 (thinking) | 96.7 | 96.7 | 96.7 (4.8K vs 6.0K tokens) |
| GPQA (30, thinking) | 76.7 | 76.7 (3 truncated) | **86.7** (0 truncated, 4.2K vs 7.1K tokens) |
| HumanEval (60, thinking) | 100 | 98.3 | **100** |
| Agent simulation (12, thinking off) | 11 | 11 | **12** |
| IFEval-lite (22) | 22 | 22 | **20** (same two items in 3 of 3 runs) |
| Fake-entity traps (10) | 10 | 10 | **9** (same item in 3 of 3 runs) |
| 69-scenario tool eval, quality / responsiveness | – | 97.1 / 96.2 | 97.1 / 96.9 |
| Vision (11 images) | 11/11, 17.5 s | 11/11, 14.5 s | 11/11, **12.0 s** |
| Single-stream decode, chat / code / code greedy (tok/s, sampled, our client) | 52.7 / 81.4 / 93.1 | 62.7 / 94.8 / 99.3 | 63.8 / 95.8 / 97.7 |
| Appended turn at 500K context | 7.8–9.0 s | 3.1–4.5 s | **2.3–3.3 s** |
| 1 long session + chat: chat p90 · turn p90 · decode tok/s | 3.9 · 9.5 · 67.6 | 4.3 · 8.2 · 72.6 | **2.7 · 5.4 · 73.7** |
| 3 long sessions + chat: chat p90 · turn p90 · decode tok/s | 48 · 56 · 12.4 | 9.3 · 15.5 · 30.5 | **8.8 · 12.1 · 43.0** |
| Cold prefill, ~489K tokens | ~1,450 tok/s | 1,766 tok/s | **1,974 tok/s** |
| Short chat sent behind that prefill | – | waits 272 s | waits 243 s (no prefill yield on TP2) |
| Structured output · forced tools · prompt injection · image prompt cache | n/a | 5/5 · 2/2 · 2/2 · ok | 5/5 · 2/2 · 2/2 · ok |
| Load time | 43 s | 33 s | 43 s |

**1214's misses, each reproduced in three runs:**

- **IFEval-lite:** a "never use the letter z" constraint (the reply used "lazily"), and a poem whose lines must all end with
  a given word.
- **Traps:** for a German question about a made-up award, the model named a real company and then hedged that the
  award's name was unusual.
- **69-scenario eval:** TC-39 (inventing an e-mail recipient) fails on both models.

Agents that use outward-facing tools should keep their confirmation steps.

**Memory** (MemAvailable, lowest seen): with a 2M window and 8 streams, rank 1's node (with the TTS service) dropped to
0.8 GiB in parallel tests and 495 MiB in the three-long-session test. With 1M it runs with ~3 GB free in production.
