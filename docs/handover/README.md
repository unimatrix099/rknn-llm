# Handover: RK3588 / dual-7900XTX workspace

Written 2026-11-27 when the workspace moved to another machine.

## Provenance (read first)

This folder was reconstructed from the assistant's persistent notes, which were kept across sessions from 2026-08 to 2026-11, plus the files in this repo. Three consequences:

- The repo that is checked out here is **`unimatrix099/rknn-llm`** (the Rockchip RKLLM toolkit fork). Most of the work described below happened in **other repositories** that were not present in this container when this was written. Those repos live on the user's GitHub (see the table below). Their commit ids, branch names and numbers come from the notes. They were **not re-verified** against the repos on 2026-11-27.
- Anything marked "(from notes)" is a recorded claim. Re-check it before relying on it, especially paths, ports and installed configs, which change when containers are recreated.
- Secrets are deliberately not written here. The board SSH password and GitHub tokens are not recorded. The board is `pi@192.168.0.178`; ask the owner for its credentials.

## Map of the work

| # | Area | Repo / location | Status | File |
|---|---|---|---|---|
| 1 | Gemma-4-E4B converted to RKLLM (W8A8, RK3588) | this repo, branch `docs/e4b-conversion-handover` | Conversion done 2026-08-09; **on-board benchmark not recorded** | [01](01-rknn-llm-gemma4-e4b.md) |
| 2 | llama.cpp RKNPU2 backend (Gemma-4 on the RK3588 NPU, MTP) | `unimatrix099/rk-llama.cpp`, branch `rebase/w4a4-on-upstream` (+ `main`) | Generation levers exhausted 2026-10-12 | [02](02-rk-llama-cpp-rknpu2.md) |
| 3 | Bonsai 2 27B CPU kernels (NEON) | `unimatrix099/PrismML-llama.cpp`, branch `opt/ptq1_0-arm-neon` | Done; ceiling reached | [03](03-bonsai-cpu-kernels.md) |
| 4 | 24/7 vision-LLM candidates for the board | research only | Head-to-head not run | [04](04-vlm-candidates.md) |
| 5 | Strata (MoE engine) on 2x RX 7900 XTX | `unimatrix099/Strata`, `main` = production | Released 2026-11-21 | [05](05-strata-dual-7900xtx.md) |
| 6 | llama.cpp tensor-split work on 2x 7900 XTX | `llm-rig/`, `src/llama.cpp-exp` | Patch committed 2026-09-29 | [06](06-llm-rig-7900xtx-llamacpp.md) |
| 7 | Audits and comparisons of other engines (Avalon, Strata-HotRod) | `/workspace/compare-*` | Complete | [07](07-engine-comparisons.md) |
| 8 | Working conventions, gotchas, environment | all | reference | [08](08-conventions-and-gotchas.md) |

## What is and is not in git (as checked on 2026-11-27, this repo only)

- Pushed: `main` (release v1.3.0) and `docs/e4b-conversion-handover`.
- Committed by the handover step: `convert_e4b.py` and this folder (see the commit log).
- **Not in git, local to the old machine:**
  - `gemma-4-E4B-it_W8A8_RK3588.rkllm` (11.7 GB, sha256 `5a9a16921994fbf1c284ce96f4a14bed3cdd7a79410fe947b1182ac3f498516c`)
  - the HF source weights (15 GB) and `venv/`
  - `convert.log` (not committed; the conversion ended with `Model saved ... DONE`).
- Models are re-sourced from their original publishers by the owner. This folder never asks you to fetch them.

## Continuing

Pick the area you want to continue and open its file; each has a "How to continue" section. The shortest path to a useful next step:

1. **Finish the RKLLM comparison** (file 01): copy the `.rkllm` to the board, run `llm_demo`, record prefill and generate t/s next to the fork's numbers.
2. **llama.cpp RKNPU2** (file 02): the work is at a deliberate plateau. Unpushed or unmerged items and the open questions are listed there.
3. **Strata** (file 05): production is running config `strata-swift-iq3_s-tuned.json`. The open code ideas are at the end of that file.
