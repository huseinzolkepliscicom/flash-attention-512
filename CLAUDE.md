# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FlashAttention-4 (FA4) — fast, memory-efficient exact attention kernels written in Python using CuTeDSL (NVIDIA CUTLASS DSL). Kernels are compiled to PTX/CUBIN at runtime. Targets Hopper (SM90) and Blackwell (SM100/SM110) GPUs. Package name: `flash-attn-4`.

The repository also contains older generations (FA2 in top-level `csrc/`, FA3 in `hopper/`) but active development is on FA4 in `flash_attn/cute/`.

**This fork adds symmetric `head_dim=512` support on Hopper (SM90)** for Gemma 4's global-attention layers (Gemma 4 uses `head_dim=256` for sliding layers and `global_head_dim=512` for the ~1/6 global layers; GQA, causal). See the "head_dim=512 (Gemma 4)" section below.

## Agent Scratch Space

Use `agent_space/` for project-local scratch work such as lab notes, profiling outputs, temporary repro scripts, and experiment artifacts. Treat it as disposable workspace rather than product code.

## Build & Install

```bash
pip install flash-attn-4
# or dev install:
pip install -e "flash_attn/cute[dev]"
```

Dependencies: `nvidia-cutlass-dsl>=4.4.1`, `torch`, `einops`, `apache-tvm-ffi`, `quack-kernels>=0.2.10`.

> **Version pin (important):** the `>=` bounds let `pip` pull *too-new* deps that break with API skew (quack 0.5.0 dropped the `arch` arg in `get_smem_store_C`; cutlass-dsl 4.5.x renamed `cutlass.base_dsl.Arch`). The combo that works with this tree (HEAD ~2026-04) on H100 / torch 2.8 / py3.12 is:
> ```bash
> pip install -e "flash_attn/cute[dev]"
> pip install "nvidia-cutlass-dsl==4.4.2" "quack-kernels==0.3.10"
> ```

## Running Tests

```bash
pytest tests/cute/test_flash_attn.py
pytest tests/cute/test_flash_attn.py -k "test_flash_attn_output" -x  # single test
pytest tests/cute/test_flash_attn_varlen.py
pytest tests/cute/test_mask_mod.py
pytest tests/cute/test_score_mod.py
pytest tests/cute/test_block_sparsity.py
```

### Fast two-pass testing

Compilation dominates test time. The fast workflow separates compilation (parallel, no GPU needed) from execution (uses cached binaries):

```bash
# Pass 1: compile all kernels in parallel using FakeTensorMode (no GPU memory allocation)
FLASH_ATTENTION_FAKE_TENSOR=1 FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 pytest -n 64 -x tests/cute/test_flash_attn.py

# Pass 2: run tests using cached compiled kernels
FLASH_ATTENTION_FAKE_TENSOR=0 FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1 pytest -x tests/cute/test_flash_attn.py
```

- `FLASH_ATTENTION_FAKE_TENSOR=1` — uses PyTorch FakeTensorMode to compile kernels without allocating GPU memory or running them.
- `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1` — enables persistent disk cache at `/tmp/${USER}/flash_attention_cute_dsl_cache/`.
- `-n 256` — pytest-xdist parallel workers (only useful in the compilation pass).

Tests are parametrized over dtype (fp16/bf16), head dimension (64, 96, 128), sequence length, causal/non-causal, and MHA/GQA/MQA.

If you get OOM errors running tests or benchmarks, use `nvidia-smi` to find a free GPU and select it with `CUDA_VISIBLE_DEVICES=<id>`.

## Linting

Pre-commit uses ruff on `flash_attn/cute/` files. Large kernel files (`flash_bwd.py`, `flash_fwd.py`, `flash_fwd_sm100.py`, `interface.py`) are excluded from auto-formatting.

```bash
ruff check flash_attn/cute/ --fix
ruff format flash_attn/cute/
```

## Code Architecture

### Public API (`flash_attn/cute/interface.py`)

Two entry points exported from `flash_attn/cute/__init__.py`:
- `flash_attn_func(q, k, v, ...)` — standard attention
- `flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, ...)` — variable-length

Key parameters: `causal`, `window_size_left/right`, `softmax_scale`, `softcap`, `score_mod`, `mask_mod`, `block_sparse_tensors`, `num_splits`, `pack_gqa`, `m_block_size`, `n_block_size`, `num_threads`.

Tensor layout: `(batch, seqlen, num_heads, head_dim)`, last dim contiguous, 16-byte aligned.

### Forward Kernels

- `flash_fwd.py` — `FlashAttentionForwardSm90`: Hopper forward. No SplitKV or paged KV.
- `flash_fwd_sm100.py` — `FlashAttentionForwardSm100`: Blackwell forward. Full features including SplitKV, paged KV cache, persistent kernels, 2CTA instructions.
- `flash_fwd_combine.py` — `FlashAttentionForwardCombine`: merges SplitKV partial results.

### Backward Kernels

- `flash_bwd.py` — `FlashAttentionBackwardSm80`: Ampere backward (base).
- `flash_bwd_sm90.py` — `FlashAttentionBackwardSm90`: Hopper backward.
- `flash_bwd_sm100.py` — `FlashAttentionBackwardSm100`: Blackwell backward with 2CTA and block sparse support.
- `flash_bwd_preprocess.py` / `flash_bwd_postprocess.py` — auxiliary backward kernels.

### Core Abstractions

- `softmax.py` — Online softmax with row_max/row_sum tracking, score modifier support.
- `mask.py` — `AttentionMask`: causal, local/sliding window, block sparse, mask_mod application.
- `block_info.py` — `BlockInfo`: tile dimensions, n/m block range computation for causal/local masking.
- `seqlen_info.py` — `SeqlenInfoQK`: sequence length and offset tracking for varlen.
- `pipeline.py` — `PipelineStateSimple`: circular buffer index/phase management for pipelined loads.
- `tile_scheduler.py` — Tile scheduling strategies (single tile, varlen-aware, persistent).
- `copy_utils.py` — Type-converting copies, shared-to-register loads, TMA copy atoms.
- `named_barrier.py` — Named barrier enums for warp synchronization.

### Architecture-Specific Helpers

- `hopper_helpers.py` — SM90 warp-group GEMM, shared memory layout creation, fence/commit/wait.
- `blackwell_helpers.py` — SM100 UMMA-based GEMM, PTX-optimized paths, 2CTA support.
- `mma_sm100_desc.py` — Hardware MMA descriptor enums (formats, saturation, scaling).

### Other Components

- `pack_gqa.py` — Packs multiple Q heads per KV head for efficient GQA.
- `paged_kv.py` — `PagedKVManager`: paged KV cache with TMA support.
- `fast_math.py` — exp2 polynomial coefficients, softcap score_mod creation.
- `utils.py` — Hash functions for compile cache keys, warp reductions, predicates.
- `cache_utils.py` — JIT compilation cache management.
- `cute_dsl_utils.py` — Patched `cute.compile` that optionally dumps SASS.

### Compilation & Caching

Kernels are JIT-compiled. Cache key includes dtype, head_dim, causal, mask/score_mod hashes, architecture, block sizes. Caching levels: in-memory LRU + optional disk cache via `get_jit_cache()`.

Env vars: `CUTE_CUBIN_PATH` (dump CUBIN/SASS), `CUTE_DSL_KEEP_PTX=1` (inspect PTX), `CUTE_DSL_PTXAS_PATH` (custom ptxas).

## head_dim=512 (Gemma 4)

Symmetric `head_dim=512` (q=k=v=512) is enabled on **SM90 only** (Hopper). Gemma 4's global
layers use it (GQA 8/4, causal, bf16); local/sliding layers use `head_dim=256` (unchanged).
Use the normal entry points — `flash_attn_func` / `flash_attn_varlen_func` route automatically.

Why 512 is hard on SM90: WGMMA N-mode caps at 256, the `O[tile_m, 512]` fp32 accumulator is
huge, and a `[128, 512]` bf16 tile alone is 128KB of the 227KB smem budget.

**Forward — fused, fast** (`flash_fwd_sm90.py`, `interface.py`):
- `_validate_head_dims`: SM90 allows `8..256` **or exactly 512** (288/384/etc. still rejected).
- `_tile_size_fwd_sm90`: hdim-512 → `FwdConfig(tile_m=64, tile_n=64, mma_pv_is_rs=False)`,
  `num_stages=1` (2 stages only fit when `tile_n<=40` and measure slower).
- `_get_tiled_mma`: when `tile_hdimv > 256`, `pv_n_split=2` → PV MMA `atom_layout=(tile_m//64, 2, 1)`,
  atom N=256 (halves the O fp32 accumulator to 128 regs/thread). On top of that, the default is the
  **cooperative QK N-split** (`qk_coop`, enabled when `mma_pv_is_rs=False`): the QK MMA is also
  N-split `atom_layout=(1, 2, 1)` so each warpgroup computes only its half of S's columns
  (no redundant QK^T — saves 1/3 of issued matmul flops). Per-row softmax maxes are combined
  across warpgroups through a 512B `sStats` smem buffer (`combine_row_stats_max` +
  `NamedBarrierFwd.SoftmaxStats`); row_sums stay per-warpgroup-partial until one combine in
  `softmax.finalize`. P goes to the other warpgroup through the existing noRS `sP` path,
  **double-buffered** (stage = pipeline count % 2, `NamedBarrierFwd.PFull` after each store) so no
  drain barrier is needed before overwriting. `mma_pv_is_rs=True` still selects the old
  **redundant-QK replicated** variant (tile_n=80; also used for block-sparse, which drives
  `mma_pv_fn` without the sP stage index).
- Result on H100 (b2 hq8 hkv4 causal, bench.py): **~423/446/456 TFLOPS at s=4k/8k/16k** — was
  ~371/378/382 with the replicated-QK path (+17-23%), ~52 spilling before any N-split.
  d=256 unchanged at ~658. No regression on d=64/96/128/256 (d=96 shares the noRS path).

**Backward — recompute path, torch.compile-fused BY DEFAULT** (`interface.py`):
- The fused SM90 bwd cannot fit head_dim=512 in smem (four `[64,512]` tiles = 256KB **alone**
  exceed 227KB, before the `[64,512]` fp32 `sdQaccum`), so a true fused bwd would need head-dim
  chunking (a large rewrite of `flash_bwd_sm90.py`'s 5-gemm core — see follow-up note below).
- Both `FlashAttnFunc.backward` **and `FlashAttnVarlenFunc.backward`** route `head_dim > 256` to
  `_flash_attn_bwd_large_headdim`: an exact backward blocked over the query dim (`q_block=2048`,
  never materialises the full `s_q×s_k` scores), with causal block-skipping. Varlen (packed) uses
  per-document block-causal masking from cu_seqlens — Gemma 4's packed training is covered.
  No softcap/sink/score_mod/mask_mod (Gemma 4 needs none).
- Key implementation points (each measured on H100):
  - **P is reconstructed from the forward's LSE** (`p = exp(s*scale - lse)`, saved by autograd)
    instead of recomputing a row softmax — one reduction less, ~7% faster, and (since each score
    element becomes independent of its row) it makes zero-padding exactly zero-gradient.
  - **Sequences are zero-padded to a multiple of q_block**, so every compiled block is
    `(bm=q_block, kmax=k·q_block)`: torch.compile (`dynamic=True`) needs only a handful of graphs
    no matter how the packed total-token count varies per step. `dev512/test_varlen_recompile.py`
    (30 random-shaped varlen batches): 4 unique graphs, all from step 0, grads correct.
  - **Masks are never materialised**: the compiled block builds the causal/window/document mask
    in-register from `(bm,1)`/`(1,kmax)` int32 index/doc-id vectors (`torch.where`) instead of
    loading a `bm×kmax` bool tile from HBM (+15-18%).
  - **Matmul outputs stay bf16** (`s`, `dp`, `dk_c`, `dv_c`): torch bf16 matmuls round to bf16 on
    store anyway, so `.float()` on them only burned bandwidth; upcasts happen in-register in the
    fused kernels / during the fp32 `+=`. Bit-identical grads, ~5%.
  - dQ written once per block in bf16; dK/dV accumulate cross-block in fp32.
  - 4-D `(b, hq, ...)` batched matmuls with K/V expanded once via `repeat_interleave` — GQA-folded
    /broadcast 5-D variants force per-block operand copies and measure ~40% slower.
- **Default-path perf (b2/hq8/causal, bench.py)**: s=4096 **153**, s=8192 **213**, s=16384
  **257 TFLOPS** — vs 67/83/95 for the old default eager path (~2.3-2.7×) and 136/194/243 for the
  old opt-in compile. At s≥16k it now beats the d=256 fused bwd (~241).
- `FLASH_ATTENTION_LARGE_HEADDIM_COMPILE=0` opts OUT to eager (same numerics, no dynamo) if a
  torch.compile issue ever needs ruling out.
- **Validated end-to-end on the real `google/gemma-4-31B-it`**: FA-512 (all attention layers
  routed through this repo's varlen kernel) vs the default attention give matching logits —
  argmax + top-5 identical, cosine 0.99914 (bf16 noise). See `dev512/compare_logits_fa4.py`.
- Adequate for training since global (512) layers are only ~1/6 of Gemma 4; the fast kernels run everywhere else.

**Memory & speed vs the SDPA-512 fallback.** Gemma 4's `head_dim=512` full-attention
layers currently fall back to query-tiled SDPA + activation checkpointing
(`GPUPlatform/autotrain/gemma4/attention.py::_packed_sdpa_full`, since FA3 caps at 256).
FA-512 (coop fwd + compiled recompute bwd — **all default settings**) vs that fallback —
combined forward+backward, B=1, H=8/Hkv=4, D=512, bf16, causal, single H100 80GB (outputs/grads
match within bf16 tol):

| seqlen | FA-512 mem / fwd+bwd | SDPA-tiled mem / fwd+bwd | naive SDPA |
|-------:|---------------------:|-------------------------:|-----------:|
|   4096 |   1.0 GB /   2.7 ms  |    1.6 GB /    28 ms     | 2.8 GB / 20 ms |
|   8192 |   2.0 GB /   7.9 ms  |    3.2 GB /   108 ms     | 9.7 GB / 79 ms |
|  16384 |   3.9 GB /    26 ms  |    6.4 GB /   422 ms     | 36.6 GB / 317 ms |
|  32768 |   7.7 GB /    97 ms  |   13.2 GB /  1690 ms     | OOM |
|  65536 |  14.6 GB /   371 ms  |   28.4 GB /  6728 ms     | OOM |
| 131072 |  30.7 GB /  1457 ms  |   65.3 GB / 26957 ms     | OOM |

→ **~10–18× faster fwd+bwd** (~25–28× forward-only), **~38–53% less memory** than the tiled
SDPA fallback, and it avoids the naive-SDPA O(H·S²) OOM entirely — 128k context fits on one
80GB H100 (~31 GB), leaving room for ~256k. (These are default-path numbers; the old table
needed the compile opt-in and was still ~7% slower and ~8% bigger.)

**Packed varlen** — this is what Gemma 4 training actually does: documents packed to `total`
tokens with per-document block-causal attention (cu_seqlens). FA-512 via
`flash_attn_varlen_func` vs the SDPA-512 fallback (`_packed_sdpa_full`, same cu_seqlens),
fwd+bwd, doc_len=2048, H=8/Hkv=4, D=512, bf16, H100 80GB (outputs match within bf16 tol).
All numbers are **default settings** (the compiled bwd is on by default now; recompiles stay
bounded under varying training shapes — `dev512/test_varlen_recompile.py`):

| total tokens | FA-512 mem / fwd+bwd | SDPA-tiled mem / fwd+bwd | speedup |
|-------------:|---------------------:|-------------------------:|--------:|
|         8192 |   1.8 GB /   7.2 ms  |    3.0 GB /   109 ms     |  ~15×   |
|        16384 |   3.7 GB /  22.3 ms  |    6.1 GB /   422 ms     |  ~19×   |
|        32768 |   7.4 GB /    77 ms  |   12.7 GB /  1696 ms     |  ~22×   |
|        65536 |  14.8 GB /   284 ms  |   27.4 GB /  6772 ms     |  ~24×   |

~15–24× fwd+bwd speedup and ~39–46% lower memory — the packing (block-diagonal mask) doesn't
change the win. Reproduce: `cd dev512 && python compare_attn.py` (dense) and
`python compare_attn_varlen.py` (packed) — both copy `gemma4_dynamic_attention.py` from the
autotrain repo. `dev512/sweep_fwd.py` sweeps fwd kernel configs (coop vs replicated etc.).

**Testing / dev** (cannot run on local Ampere — needs SM90). All in `dev512/`:
- `check.py` / `check_varlen.py` — dense / packed-varlen fwd+bwd correctness vs torch ref.
- `test_hdim512.py` — pytest, 36 cases (run from `dev512/` so the installed `flash-attn-4`
  cute package shadows the FA2-importing top-level `flash_attn`: `cd dev512 && pytest test_hdim512.py -q`).
- `bench.py` — TFLOPS; `compare_attn.py` / `compare_attn_varlen.py` — vs SDPA-512 fallback.
- `compare_logits_fa4.py` + `gemma4_fa4_attention.py` — real-Gemma-4 logits match vs default attn
  (needs `HF_TOKEN`, ~62 GB model, 80 GB H100).
- This was developed on a RunPod H100 (`RUNPOD_API_KEY`, `HF_TOKEN` in `.env`); see `AI/HDIM512.md`.

### RunPod H100 access (how to get an SM90 GPU)

Local dev boxes are Ampere (RTX 3090/3090 Ti) and **cannot run FA4** — SM90 work runs on a RunPod
H100. `runpodctl` is installed and authed (`~/.runpod/config.toml` holds the API key, mirrored as
`RUNPOD_API_KEY` in `.env`). The SSH key that actually works on these pods is **`~/.ssh/id_rsa`**
(not the `~/.runpod/ssh/runpodctl-ssh-key`).

```bash
# List pods (note: 'get pod' is deprecated → use 'pod list'). Check util before reusing a pod —
# others may be training on it (e.g. an existing 'neucodec-44k' H100 runs at 100%).
runpodctl pod list
runpodctl get pod <id> --allfields          # shows the 'IP:PORT->22 (pub,tcp)' SSH endpoint

# Deploy a fresh H100 SXM (secure cloud, SSH on). Don't reuse a busy pod.
runpodctl create pod --name fa512-perf \
  --gpuType "NVIDIA H100 80GB HBM3" --gpuCount 1 \
  --imageName "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404" \
  --containerDiskSize 120 --volumeSize 0 --secureCloud --startSSH --ports "22/tcp"

# SSH in (poll 'get pod ... --allfields' for the pub,tcp endpoint first):
ssh -o StrictHostKeyChecking=no -i ~/.ssh/id_rsa -p <PORT> root@<IP>

# Tear down when done (billed per hour, H100 SXM ≈ $3.29/hr):
runpodctl remove pod <id>
```

GPU type IDs come from the GraphQL `gpuTypes` query; H100 SXM is `"NVIDIA H100 80GB HBM3"`.
Per-pod setup (clone, dep pins) is in `AI/HDIM512.md`.

## Key Patterns

- Compile-time constants use `cutlass.Constexpr[type]` for kernel specialization.
- Score/mask modifiers are user-defined `@cute.jit` callables injected into the kernel at compile time.
- Forward execution: load Q tile → loop over K/V blocks (pipelined) → online softmax accumulation → store O and LSE.
- 2CTA instructions (SM100, hdim=128): both CTAs in a cluster coordinate via shared mbarriers; tx_count must be multiplied by `cta_group_size`.

## Debugging GPU Kernels

See `AI/DEBUG_2CTA.md` for kernel hang/deadlock debugging (printf bisection, pipeline barrier analysis, 2CTA pitfalls). See `AI/RACECHECK_TMA_HAZARD.md` for `compute-sanitizer` false positives with `cp.async.bulk`.

Key tools:
- `cute.printf` with thread guards (`tidx % 32 == 0`, `elect_one()`) for targeted output
- `compute-sanitizer --tool=racecheck` (beware false positives with raw TMA)
- `CUTE_DSL_KEEP_PTX=1` and `CUTE_DSL_LINEINFO=1` for PTX inspection and sanitizer source mapping
