# Credits

This runbook connects other people's work. Almost all of it is theirs: the engine, the model support, the kernel
kit, the quantizations and the tooling we started from. Please credit them, not us, when you use it.

## The engine, the recipe and the kit

- **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart ([@ashhart](https://github.com/ashhart)) and the
  TensorFold contributors (Apache-2.0; code from before 0.6.0 is MIT). This is the native Zig engine and its OpenAI-compatible server.
- **BertholomusAI** (Albert Lee, [@bertholomus](https://github.com/bertholomus)):
  - the DeepSeek-V4.1 family for TensorFold, in the fork
    [bertholomus/TensorFold](https://github.com/bertholomus/TensorFold), branch `deepseek-v41-zig-tp2`, the engine we build;
  - the two-node recipe [deepseek-v4.1-tensorfold-tp2-2xgb10](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10) v0.7.5 (Apache-2.0).
  
  From the recipe we use the kernel kit (`kit/`, `verify_kit.sh`), `tools/serving_1017.py`, the chat template,
  `node_inputs.sh` and `make_token_map.py`. Our `scripts/serve-tp2.sh` is adapted from its `scripts/serve.sh` and
  `config.env.example`, with the same flags, settings and round-time table.
  
  The recipe's [`ATTRIBUTION.md`](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/blob/v0.7.5/ATTRIBUTION.md)
  and the branch's `ATTRIBUTION.md` credit everyone whose pull requests and reports are in that engine. Among them:
  Lucas Peters, lepetitprince716-prog, Manrique (hashd1ve), Scott Woolsey Biggart, mrsergiopascal, Blackwellboy,
  LeetJoe, willjriley, Nathan McBride, ahinore, Capicua25x, den13501, plyldavid-maker, dylandoesai, Niklas Lenz and
  tonyd2wild. Their work is in the binary this runbook builds.
- **The components inside the kit and the engine**, under their own licenses as listed in the recipe's `NOTICE`:
  [ExLlamaV3](https://github.com/turboderp-org/exllamav3) by turboderp (the EXL3 format), with Fabiano Anemone's
  ([@anoane](https://github.com/anoane)) DeepSeek-V4 support
  ([PR 449](https://github.com/turboderp-org/exllamav3/pull/449)), [xgrammar](https://github.com/mlc-ai/xgrammar)
  (structured output), [Triton](https://github.com/triton-lang/triton), [PyTorch](https://github.com/pytorch/pytorch),
  [CUTLASS](https://github.com/NVIDIA/cutlass), and NVIDIA's PyTorch container.

## The model and the weights

- **DeepSeek:** [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
  (MIT). The model itself; its Engram tables (shards 47/48) and the 43 `bias_vl` tensors are read from it.
- **LibertAIDAI:** [DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw)
  (MIT), the quantization we serve. Their 1017 2.9 bpw pack served our first two months.
- **nixlab:** [DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw](https://huggingface.co/nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw)
  (MIT), a calibrated EXL3 quantization built for TensorFold TP2. Its six EXL3 modules (`overlay_nixlab6.py`) are what
  makes the LibertAI pack load. The card's documentation of the 1214 Engram requirement saved us a wrong turn.

## Where we started, and how we measured

- **tonyd2wild / Tech2Wild:** [DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks)
  (MIT). Its run records brought 1214 to our attention and shaped our test plan. Its credits list is a model for this
  one. We ran the 69-scenario tool eval [2Wild-Model-Eval](https://github.com/tonyd2wild/2Wild-Model-Eval) unchanged.
  That repo now leads with four Sparks and keeps its two-Spark lane, on 1017, in `archive/`. This runbook is the
  1214-on-two-Sparks piece in between.

## The GID fix

Our `patches/0001` is not a new idea. Capicua25x and den13501 diagnosed the hard-coded RDMA GID index in
[recipe issue #11](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/issues/11): den13501 with the
standalone ring benchmark at `--gid 3`, and Capicua25x with a second reproduction and an environment override.
sayyidfareed fixed it in [bertholomus/TensorFold#12](https://github.com/bertholomus/TensorFold/pull/12), which reads
`TF_RDMA_GID_INDEX` and negotiates the MTU, on the older `deepseek-v41-zig` branch. The v0.7.5 two-node branch
hard-codes 5 again, as its `RUNNING.md` says. Our patch brings back only the variable, under the same name, and leaves
the ring's wire format unchanged.

## Ours

Porting the GID variable to the v0.7.5 branch (`patches/0001`), `overlay_nixlab6.py`, `fetch_bias_vl.py`, `hfget.sh`, `smoke.sh`, the build wrapper,
the launcher's site settings, the runbook text and the measurements in `results/`. Written with the help of Claude
(Anthropic's AI assistant).

## Names

"DeepSeek" belongs to DeepSeek; "DGX Spark" and "GB10" belong to NVIDIA. This runbook is not affiliated with or
endorsed by DeepSeek, NVIDIA, the TensorFold authors, BertholomusAI, LibertAIDAI, nixlab or Tech2Wild.
