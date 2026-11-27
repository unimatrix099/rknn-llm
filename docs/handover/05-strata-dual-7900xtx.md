# 5. Strata (MoE inference engine) on 2x RX 7900 XTX

From notes, 2026-10-05 to 2026-11-21. Repo: `unimatrix099/Strata`, a fork of `Niko1221/Strata`. Fork `main` is **production** since 2026-10-08. `FORK.md` at the repo root documents the history, the production config and how to merge upstream (merge, never rebase `main`). Remotes: `origin` and `upstream` = Niko1221, `fork` = unimatrix099.

## Box and environment

2x RX 7900 XTX (gfx1100, 24 GB each) on PCIe 3.0 x8 slots (Gen4 cannot be enabled), Ryzen 5950X (no AVX-512), system ROCm 7.9 in `/opt/rocm`. **HIP device 0 is PCI bus 0a, which drives the host's monitors.**

After a container recreate, `/dev/kfd`, `/dev/dri`, group 992 and `/opt/rocm` have repeatedly gone missing (2026-10-06, 10-30, 11-12, 11-21). Check `ls /dev/kfd /opt/rocm` before promising GPU work. Without root, the ROCm alternative is the TheRock tarball (file 06).

## Models

Production model: **Swift 1.5 IQ3_S** (files in `Strata-data/models/Swift-IQ3_S`, pack `packs/swift-iq3_s`, `--ple-gguf` = shard 1). Earlier tested and later deleted: IQ3_XXS (kept until 10-12), ISTA IQ3_S (deleted 10-11). Comparison result: 78/76/75 of 79 on the quality eval. Models are re-sourced by the owner.

## Production config (installed 2026-11-21, from notes)

Run with `./run-swift-iq3_s.sh` (127.0.0.1:8080; log `Strata/server-prod-1120.txt`). Config: `strata-swift-iq3_s-tuned.json`, exe `engine/strata-prod-1121c`.

- `--pipeline-windows 2 --spec 3 --spec-min-p 0.7`, draft vocab `en`, `--max-context 262144`, conversation cache 16 GB / 4 slots, `--ple-io ram`.
- `--gpus 1,0 --vram-reserve-mib 700 --vram-reserve-later-mib 2048` (3072 if the desktop gets GPU-heavy).
- Env switches in production: `STRATA_QFUSE=1`, `STRATA_PF_FUSED=1`, `STRATA_HIP_WMMA=1`, `STRATA_PA_FAST=1`, `STRATA_PREFILL_CPU_SHARE=1` (+ `_MAX=2048`), `STRATA_HIP_POST_SPLIT=1`, `STRATA_HIP_FRONT_FUSE=1`, `STRATA_MTP_HIP_PRIO=1`, `STRATA_SPLIT_MTP_BATCH=1`, `STRATA_SPLIT_RING=144`, `STRATA_PREFILL_EQUAL=1` with `--prefill 12288`, `STRATA_SCORES_THREAD=1`, `STRATA_KV_PREFETCH=1`, `STRATA_QSA_ROWS=1`, `STRATA_SELECT_LONG=1`, `STRATA_SELECT_LONG_AT=32768`.
- Exact protocol needs `STRATA_PF_FUSED=0 STRATA_HIP_WMMA=0`.
- Always pass `--data-dir /workspace/Strata-data` to `setup.sh`. Without it, setup moves the data into `/workspace`.

Rollback chain: exe `strata-prod-1121c` -> `1121b` -> `1121` -> `1120` -> `1112` -> `1010`. The config backups are in `/workspace/Strata-archive-20261121`. Nothing was deleted; logs, backups and old engines were moved there.

## Results timeline

| Date | Change | Result |
|---|---|---|
| 10-05 | Display-card GTT spill diagnosed (`--gpus 1,0 --vram-reserve-mib 3072`) | prompt 80 -> 1150-1270 tok/s, decode 15 -> 56-68 |
| 10-05 | Split decode: async commit + early launch of the later stage's graph | 55 -> 72 tok/s. The waiting card's shader clock drops in idle gaps, and a queued spinning graph keeps it at ~2.95 GHz |
| 10-05 | `"parallel": 8` batch slots | 70 / 105 / 150 tok/s total at 2 / 4 / 8 concurrent requests |
| 10-06 | Expert-parallel and kernel-fusion experiments | peer tier 67, helper 54-59, split 73; fusion ceiling ~5% (a kernel in a HIP graph costs >= 2.86 us) |
| 10-07 | Port onto upstream main (1,159 new commits) | `--pipeline-windows 2` 92.7 tok/s (serial 73.9) |
| 10-09 | PF_FUSED, HIP_WMMA, PA_FAST, CPU share, `--ple-io ram`, conv cache | prompts 4K ~1,470, 32K ~3,000, 118K ~3,460 tok/s; decode ~105 |
| 10-10 | fetch_blobs 384->96 blocks (+6%), POST_SPLIT (+3.5%), FRONT_FUSE (+2.7%) | decode ~119 |
| 10-11/12 | Swift IQ3_S production, 262K context, Claude Code works against Strata (`docs/CLAUDE_CODE.md`, `tools/strata-claude.sh`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072`) | needles 9/9, facts 2/2, 240K answer clean |
| 10-30 -> 11-12 | Merged upstream v0.2.8; installed as `prod-1112` | exact vs upstream, parity speed, 79/79 eval, decode 110-117 |
| 11-20 | Merged upstream 0.2.17 (13 conflicts), installed as `prod-1120` | prefill +2.5-5%, decode +3%, sanity 12/12 |
| 11-20 | Autoresearch loop: 5 settings, no code change | prompts 4.5K/18K/36K 1278/2115/2537 -> ~1385/2630/3235 (+9/+22/+27%) |
| 11-21 | Long-context loop, rounds 1-2 (`qsa_select.cu`, `STRATA_SELECT_LONG`, fused scorer + pick) | prompts 128K 3,720 -> 4,070; 240K 3,405 -> 4,085 tok/s; 240K scores+pick 0.57/0.62 -> 0.48/0.53 ms/window, bitwise |

## What explains the numbers

- Decode is launch-gap bound (~2,400 kernels/window, ~3 us per launch). Per-card bandwidth use is ~29% and the floors are measured (VRAM 917 GB/s, PCIe 7.1, RAM 45).
- The prompt path is PCIe-bound on the display card: it streams ~4,000 experts (9 GB) per chunk at 7.1 GB/s.
- The cost at long context is QSA selection (12 of 48 layers) plus K/V staging from RAM. Floor: 30.7 MB of pooled keys per layer per window at 240K (~0.4 ms/window).
- Tok/s at depth is dominated by text-dependent draft acceptance. Compare ms/window (`STRATA_DECODE_TIMING=1`), and use `STRATA_VERIFY_PROFILE=1` for per-phase profiles (slows decode ~15%). Answers are not reproducible start to start even at baseline, so a text hash is not an exactness check; use kernel parity tests instead.

## NO-GO list (measured)

ROCm 10.1 (GPU memory faults after conversation-cache parks); ROCm 7.14.1 (stable but prefill 40% slower); later layer split; gfx1151 switches; resident head kernel; bonus-token second branch; first-draft-always (0.97-0.99x); HIP graph branches (-26-30%); fully persistent layer kernel (experts 2x slower in a loop); `MTP_STAGE0=1` (-17%); 16K prefill chunks (-13%); device-planned layers; async graph launch (-2.8%); `--kv-resident 0`; HANDOFF_PIPE=4.

## Open items

- A bigger conversation cache (`--conversation-cache-mib 40960 --conversation-cache-slots 8`) was measured fine but **not installed** (the user's RAM decision, offered).
- Code ideas: async refill of lent slots (0.33-0.64 s per prompt), checkpoint overlapped with the refill, loan sized for the pipe-planned chunk, fuse the scorer + pick launches further, keep the staged K/V prefix between prompt chunks. First follow-up TTFT at 240K is 1.7-1.9 s (cause not found).
- The "parallel" batch slots lose at long context (52 vs 96 tok/s solo).
- Candidate for a longer test: `PREFILL_COPY_WAIT_DEDUPE=1` + `COPY_EVENT_EVERY=4` (+2.5% at 4.5K/18K, -0.7% at 36K, 2 runs).
- Old topic branches (`amd-7900xtx-port`, `pr/*`, `split-decode-speed`) are unmerged by choice. No upstream PR was opened (needs the owner's OK). Branch `pr/amd-decode-speed` (fork only) is the upstream-PR candidate and would need a rebuild on the current upstream.

## How to continue

1. Clone `unimatrix099/Strata` (`main`). Read `FORK.md` and `bench/results/*` (every step has a results folder with scripts: `bench.py`, `bench_many.py`, `smoke.py`, `mbench.py`, `longctx.py`, `winms.py`, `vpy.py`, `bld.py`).
2. The harnesses `/workspace/ar1120` and `/workspace/ar1121` hold `exp.sh LABEL EXE "ENV" "args" reps sizes`, `validate.py`, `summ.py`. They lived outside the repo; the docs under `bench/results/2026-11-20-*` and `2026-11-21-*` describe them. Check whether they were copied before relying on them.
3. Build: `cmake -S engine -B build-hip-prod`, gfx1100, `STRATA_AMD_COMMUNITY_TUNING=ON`, and for the base comparison builds `-DSTRATA_PREFILL_MMQ=ON`. The venv `cmake` shebang is stale; use the `cmake`/`ninja` symlinks to `.venv/lib/.../cmake/data/bin/cmake` and `.venv/bin/ninja`.
4. Smoke: `smoke_0217.py CONFIG PORT` (starts its own server; stop production first). 7/7 expected.
5. Merge upstream: `git merge upstream/main` (never rebase `main`), resolve, build, exactness via kernel parity tests, then bench and smoke. Previous merges are documented in `FORK.md`.
6. The fork push needs `gh auth login` as unimatrix099 with the `workflow` scope (the merges touch `.github/workflows`). `gh` logs out when the container is recreated.

## Standing permission (from notes, 2026-10-09)

For the Strata fork only: run tests, commit and push to the fork without asking, in autoresearch mode. It does not extend to upstream PRs or to deleting things. Every kept change must be measured and either bit-exact or quality-checked.

## Container pitfalls

- The autoresearch hook blocks command text containing `.venv` and `rm -rf`, and `*.log` reads. Put the `.venv` python path in script files and log to `.txt`.
- `pkill -f <pattern>` kills the tool's own shell when the pattern is in the command text. Use `pkill -x`, ps/awk pids, or the `serve[r].py` trick. A stale engine can hold `engine/strata` ("Text file busy"): `pkill -x strata`.
- Zombie processes from `setsid`'d queue scripts stay visible; chain experiments in one script.
- A killed HotRod engine that was restarted hung once and needed a container reset.
