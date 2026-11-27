# Handover: Gemma-4-E4B on the official RKLLM runtime

This folder only covers this repo (`unimatrix099/rknn-llm`, the Rockchip RKLLM toolkit fork).

- `01-rknn-llm-gemma4-e4b.md`: what was done (conversion finished 2026-08-09), what is not done (the on-board benchmark), and how to continue.
- `../../doc/Gemma4-E4B-conversion-handover.md`: the original conversion instructions.
- `../../convert_e4b.py`: the conversion script that produced `gemma-4-E4B-it_W8A8_RK3588.rkllm` (W8A8, RK3588, 4096 context).

**Not in git:** the converted `.rkllm` model (11.7 GB, sha256 `5a9a16921994fbf1c284ce96f4a14bed3cdd7a79410fe947b1182ac3f498516c`), the source weights and the venv. Model files are re-sourced from the original publishers.

The main RK3588 work (the llama.cpp NPU backend, Gemma-4 MTP, Bonsai CPU kernels, board access and conventions) lives in a different repo: `github.com/unimatrix099/rk-llama.cpp`, folder `docs/handover/`. Start with `docs/handover/README.md` and `rk3588-results-2026-11.md` there. Use its numbers (not the old August table in file 01) when comparing against RKLLM.
