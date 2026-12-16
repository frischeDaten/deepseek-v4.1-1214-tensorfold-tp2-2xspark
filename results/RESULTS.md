# Results (2026-12-16)

Two DGX Sparks, both rails, the inputs in `inputs.txt`. Three columns on the same harness and clients:

- **1017 old engine:** our October production, the `deepseek-v41-zig` branch @ 6366d2c, kit v0.6.1, LibertAI 1017
  EXL3 2.9 bpw, 4 streams, 1M window.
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
