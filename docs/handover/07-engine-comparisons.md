# 7. Audits and comparisons of other engines

From notes, 2026-11-12 and 2026-11-21. Harnesses: `/workspace/compare-strata-vs-avalon-2026-11-12/`, `/workspace/compare-strata-vs-hotrod/`, `/workspace/compare-strata-0217`, `/workspace/avalon-audit`, `/workspace/hotrod-audit`. Not present in this container. The HotRod results were also committed to the Strata fork under `bench/results/2026-11-21-hotrod-comparison`.

## Avalon (`freriadoc/Avalon`, commit 26a2155, a llama.cpp fork)

- Security audit: nothing malicious found (clean `install.sh`, no new network or exec in Avalon-only code).
- HIP build on gfx1100 works. HIP graphs must be **off** (`GGML_CUDA_DISABLE_GRAPHS=1`) on ROCm 7.9, or MUL_MAT_ID / CONV_2D / FLASH_ATTN_EXT abort with HSA INVALID_PACKET_FORMAT. With graphs off, 19317/19377 tests pass; all 60 failures are MUL_MAT_ADD on q4_0/q5_x/q8_0 (upstream passes 169/169).
- Same-protocol benchmark (Strata's `strata bench run --suite standard-v1`, fresh engine per run, 2 runs): Strata decode ~103-108 (greedy 116), prompt 1.14K tok/s at 4K and 2.2K at 16K; Avalon 2 GPUs (`-sm layer`) decode ~70-74, prompt 1.54K at 4K and 1.57K at 16K; Avalon 1 GPU ~52-54. 12/12 on both. The models differ (Strata: Swift IQ3_S pack, Avalon: its IQ3KS hybrid GGUF).
- Investigation: most Avalon ideas already exist in Strata. IQ3_K/IQ3_KS lookups use one `v_perm_b32` and have lower RMSE at equal bpw (iq3_k 0.0214 vs iq3_s 0.0348), and the decode kernel is 23-31% faster. But Strata decode is launch-gap bound, so the real gain would be small. Runtime expert adaptation (115.7 vs 101 tok/s) matters more than the routing profile.
- Pitfalls: the model download (~97 GiB) was blocked because huggingface.co was unreachable from the container. A greedy bench must leave thinking ON (forcing it off drops Strata to 69 tok/s). The benchmark shim must drop `reasoning_budget_tokens`.

## Strata-HotRod (`sangharshadhyeta/Strata-HotRod`, HEAD d7f9dc4)

- Static audit: no malware. Network only to HF, ModelScope, GitHub (pinned llama.cpp commit and sha256-checked downloads), the AMD nightly wheel index and python.org.
- It does **not build for HIP as published**. A local port patch is at `/workspace/compare-strata-vs-hotrod/hotrod-hip-port.patch` (branch `hip-port`).
- Results: greedy decode ours 117/118 vs HotRod 97-106; prefill at 4.5K 1385 vs ~810 tok/s, 36K 3270 vs ~1700; std suite decode 111 vs 57 (HotRod halves at temperature 1.0); quality equal (61/63+16/16 vs 62/63+15/16). HotRod's `--pipeline-windows 2` only works for greedy requests (the gate's code location was not found). Stock HotRod: std decode 55, prompt 796/1221, qeval 62/63+16/16.
- Open: why HotRod decode halves under sampling. Not investigated further.

## How to reuse

Reuse the scripts (`runav.sh`, `shim.py`, `greedy.py`, `qeval0217.py`) for future engine comparisons; always use the same protocol and a fresh engine per run.
