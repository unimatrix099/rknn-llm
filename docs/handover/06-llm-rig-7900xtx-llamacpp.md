# 6. llama.cpp on 2x RX 7900 XTX (`llm-rig`)

From notes, 2026-08-09 to 2026-09-29. Files lived in `/workspace/llm-rig/` (`RESULTS.md`, `RESULTS-Qwen3.8-27B.md`, `TENSOR-SPLIT-OPTIMIZATIONS.md`, `rocm-env.sh`, `pget.sh`, `autoresearch/orchestrate-260929-0812/`). **Not present in this container**; check the owner's backup.

## Setup

Two RX 7900 XTX (gfx1100, 24 GB). Slots negotiate PCIe 3.0 x8 (measured P2P ~6.4 GB/s per direction, pinned H2D ~6.8 GB/s). Rootless ROCm: AMD's **TheRock** relocatable tarball from `https://rocm.nightlies.amd.com/tarball-multi-arch/` (`therock-dist-linux-gfx110X-all-*.tar.gz`), extracted to a user prefix with `ROCM_PATH` set. Build llama.cpp with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DGGML_HIP_RCCL=ON`. **Source `rocm-env.sh` before diagnosing**: bare `rocminfo` or `llama-bench` fails with `HSA_STATUS_ERROR_INVALID_ARGUMENT`, which looks like dead GPUs.

## Models tested

Qwen3-32B Q4_K_M and Q8_0; Qwen3.8-27B `UD-Q4_K_XL` (dense, hybrid attention, GDN/delta-net layers); Qwen2.5-0.5B (sanity). HuggingFace throttles single-stream downloads to ~2 MB/s here but serves 8 parallel range requests at ~50 MB/s (`pget.sh`). All models are re-sourced by the owner.

## Results

- Qwen3-32B: `-sm tensor` wins everywhere. Q4_K_M 47.5 tok/s vs 34.7 single GPU vs 30.6 layer split; Q8_0 36.1 tensor vs 22.7 layer split. Layer split is slower than one GPU.
- `llama-bench` separates tensor-split proportions with `/`, not `,` (a comma silently benchmarks a list of configs).
- Prefill is compute-bound: `-ub`/`-b` from 512 to 4096 changed nothing. Bumping llama.cpp pin `0865990` -> `14ebbd5f2` gave +1.9% pp512 / +0.9% tg128.
- Kernel/runtime levers against upstream defaults (1466 pp512 / 46.3 tg128) were all null or negative: hipBLASLt +1% (noise), GRAPH_OPT 0, FORCE_MMQ -1.8%, `ALLREDUCE=internal` -23% pp.
- Profile (rocprofv3): kernels are near roofline (MMVQ ~790 GB/s = 82% of peak, MMQ ~63% of WMMA peak). The all-reduce is 30% of prefill GPU time over the saturated PCIe link.
- **Adopted patch** (commit `fed5e843a`, branch `rdna3-tensor-split-opt` in `src/llama.cpp-exp`, `git am` copy `llm-rig/patches/llama.cpp-14ebbd5f2-rdna3-tensor-split.patch`): P2P all-reduce (`GGML_CUDA_ALLREDUCE=p2p`, `allreduce-p2p.cu`), 2-chunk prefill overlap on the SDMA copy engines, Q8 prefill exchange on by default (the user's call), generation fusions (q8_1 activation cache, ADD+RMS_NORM+MUL, norm/GLU writing q8_1). All bit-exact except the Q8 exchange (KLD +0.0008). Result: pp512 1463 -> 1706, pp2048 -> 1824, tg128 46.1 -> 52.0 (kernels/token 2142 -> 1661). Commit `21a3c0499` makes p2p mode work without NCCL.
- Soak: 89 min, 1166 requests, 0 errors, RSS flat. Tensor split vs one GPU differs by KLD ~0.005, the same as swapping DeltaNet kernels on one GPU (normal sensitivity of this recurrent model).
- **Do not use** `nasone32/llama.cpp-RDNA3-7900xtx-opt` (`src/llama.cpp-rdna3opt`) for Qwen3.8: its throughput is real, but **generation is garbled** on the hybrid-attention model (the channels-major GDN kernel rewrite). Lesson: `llama-bench` measures throughput only, never correctness; always check real greedy output.

## Gotchas

- To benchmark another build, put its bin dir first on `LD_LIBRARY_PATH`, or it silently loads production's `libggml-hip.so`.
- zsh does not word-split unquoted variables (`env $cfg cmd` set only the first variable). Run multi-variable configs from a bash script.
- `llama-completion` sometimes drops its trailing "> EOF by user" line, which looks like nondeterminism. Pass `</dev/null` or compare the generated text.
- The 64 MB `/dev/shm` breaks RCCL communicators (each needs ~20 MB per GPU). Recommend `--shm-size 16G`.
- On any llama.cpp bump, rebase the patch and re-verify greedy/MTP output and KLD.

## How to continue

Rebase the tensor-split patch onto a current llama.cpp, rerun greedy-output, MTP and KLD checks, then re-bench. BIOS PCIe Gen4 was the largest remaining lever and cannot be enabled on this host. `llm-rig` commit `eea13c3` (the writeup) was not pushed as of 2026-09-29.
