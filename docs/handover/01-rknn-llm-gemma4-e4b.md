# 1. Gemma-4-E4B on the official RKLLM runtime (this repo)

Repo: `unimatrix099/rknn-llm` (fork of `airockchip/rknn-llm`, v1.3.0). Branch `docs/e4b-conversion-handover`. The existing deep-dive is `doc/Gemma4-E4B-conversion-handover.md`. Read it. This file adds the status.

## Goal

Benchmark Gemma-4-E4B on RKLLM (whole-graph NPU execution) against the community llama.cpp NPU backend that was measured and patched in area 2. The open question: does RKLLM keep its usual ~4x decode advantage on this architecture (per-layer embeddings, AltUp, LAUREL, shared-KV ISWA)?

## Status

| Step | State |
|---|---|
| Toolkit installed (`rkllm_toolkit-1.3.0` wheel, cp3xx) | done in a local `venv/` |
| Conversion `gemma-4-E4B-it` -> `gemma-4-E4B-it_W8A8_RK3588.rkllm` | **done 2026-08-09**, 11.7 GB output, sha256 in the README of this folder; `convert.log` ends `Model saved ... DONE` |
| Deploy to board and run `llm_demo` | **not recorded anywhere** (no numbers exist) |
| Comparison with the fork | **not done** |

The conversion script is `convert_e4b.py` (now committed): W8A8, `quantized_algorithm='normal'`, `optimization_level=1`, target RK3588, `num_npu_core=3`, `max_context=4096`, no calibration dataset, CPU float32.

## Model source (tested)

`gemma-4-E4B-it` safetensors from the ungated `unsloth/gemma-4-E4B-it` mirror (same weights as `google/gemma-4-E4B-it`). E4B is physically 7.46 B parameters.

## Measured constraints

- The toolkit forces float32 on CPU (bf16/fp16 are rejected with a warning). Peak RAM is about 30 GB plus overhead. Two attempts on a 31 GB machine were OOM-killed silently (check `dmesg`).
- With `device='cuda'` the toolkit keeps fp16 and needs about 16 GB. The conversion that succeeded ran on a bigger machine.
- The toolkit is closed source (33 compiled modules, 5 thin `.py` wrappers). It cannot be patched to stream per tensor.
- RK3588 supports W8A8 only (W4A16 needs RK3576). This matches the independent finding in area 2 that the RK3588 matmul API rejects mixed-precision dtypes.

## Reference numbers to beat (llama.cpp fork, Gemma-4-E4B Q4_0, measured in August)

| Config | pp128 t/s | tg64 t/s |
|---|---|---|
| NPU W8A8 | 39.8 | 3.3 |
| CPU only | 25.2 | 4.9 |
| NPU + `RKNPU_CPU_DECODE=32` | 41.3 | 4.9 |

Those numbers are **old**. The fork has since reached pp512 ~290 and tg 9.8 (plain) / 18.8 (MTP). See `rk-llama.cpp` `docs/handover/rk3588-results-2026-11.md`, the fair comparison target.

Rockchip's own `benchmark.md` lists Gemma4 **E2B** on RK3588 W8A8 at 11.12 t/s decode (128 in / 64 out); E4B is not listed. A community E2B conversion exists (`Mojo24x7/gemma-4-E2B-it-rkllm-rk3588`) for validating the runtime setup.

## How to continue

1. Copy the `.rkllm` to the board (`~/models/`). Check the sha256 first.
2. On the board: `ulimit -n 65536`, pin clocks (`sudo bash ~/rknn-llm/scripts/fix_freq_rk3588.sh`, or the board's `~/rk3588-scripts/fix_freq_rk3588.sh`; check `scaling_governor` is `userspace`, it is not pinned after boot).
3. `export LD_LIBRARY_PATH=~/rknn-llm/rkllm-runtime/Linux/librkllm_api/aarch64; export RKLLM_LOG_LEVEL=1`
4. `~/rknn-llm/examples/rkllm_api_demo/deploy/build/llm_demo ~/models/gemma-4-E4B-it_W8A8_RK3588.rkllm 64 4096` (the demo binary was built natively on the board: run cmake directly in `deploy/`, the repo's `build-linux.sh` assumes an x86 cross compiler).
5. Use a ~128-token prompt and 64 new tokens, record prefill/generate t/s and memory, plus a quality check against the fork's W8A8.
6. Record the result in a new file in this folder. Compare against the numbers in `rk-llama.cpp` `docs/handover/rk3588-results-2026-11.md`, not the August table.
