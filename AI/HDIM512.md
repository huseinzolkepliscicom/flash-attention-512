# head_dim=512 on SM90 (Gemma 4 global layers)

Goal: support symmetric `head_dim=512` (q=k=v=512) attention on Hopper (SM90) for Gemma 4's
global-attention layers. Gemma 4 (transformers >=5.5.0, `models/gemma4`) uses `head_dim=256`
for sliding layers and `global_head_dim=512` for the ~1/6 global layers — symmetric, GQA
(8 query / 4 kv heads), causal, bf16. q_norm/k_norm/v_norm + RoPE are applied before attention,
so the kernel just sees plain q/k/v at head_dim=512.

Local dev GPUs are Ampere (RTX 3090) and cannot run FA4; all work was done on a RunPod H100
(`RUNPOD_API_KEY` in `.env`), torch 2.8.0+cu129, py3.12.

## Dependency pin (or nothing imports/runs)

The cute `pyproject.toml` uses `>=` bounds; latest deps break with API skew. Working combo:

```bash
pip install -e "flash_attn/cute[dev]"
pip install "nvidia-cutlass-dsl==4.4.2" "quack-kernels==0.3.10"
```

- quack 0.5.0 dropped the `arch` positional in `get_smem_store_C` → `TypeError` in `flash_bwd_sm90.py`.
- cutlass-dsl 4.5.x renamed `cutlass.base_dsl.Arch` → `arch` → quack 0.3.x `import Arch` fails.

## The constraints at head_dim=512 on SM90

- WGMMA N-mode is capped at 256 → any MMA whose N is the 512 head dim must split into ≤256 atoms.
- `O[tile_m, 512]` fp32 accumulator: with 1 warpgroup (128 threads) and tile_m=64 that's
  64*512/128 = 256 regs/thread → spills (255 reg limit) → ~12× slowdown.
- smem is 232448 B (227KB). A `[128,512]` bf16 tile = 128KB, so tile_m must be 64.

## Forward — DONE, fused, fast (cooperative QK N-split)

Files: `flash_attn/cute/interface.py`, `flash_attn/cute/flash_fwd_sm90.py`,
`flash_attn/cute/softmax.py`, `flash_attn/cute/named_barrier.py`.

1. `_validate_head_dims`: SM90 range = `8..256` **or exactly 512** (keeps 288/384 rejected; the
   `test_flash_attn_invalid_head_dim` test still passes).
2. `_tile_size_fwd_sm90`: `head_dim>256` → `FwdConfig(tile_m=64, tile_n=64, mma_pv_is_rs=False)`.
   `num_stages=1` (2 stages only fit for `tile_n<=40`; measured slower — smaller tiles cost more in
   per-iteration overhead than double-buffered loads save: the kernel is compute-bound via L2).
3. `_get_tiled_mma`: `pv_n_split = 2 if tile_hdimv > 256 else 1`. PV MMA
   `atom_layout=(tile_m//64, 2, 1)`, `tiler_mn=(64, 256)` → atom N=256, O accumulator
   256→128 regs/thread, no spill.
4. **Cooperative QK N-split** (`self.qk_coop`, on when `tile_hdimv>256 and not mma_pv_is_rs` — the
   default): QK MMA is also N-split `atom_layout=(tile_m//64, 2, 1)`, `tiler_mn=(64, tile_n//2)`,
   so each warpgroup computes only its 32-column half of S — **no redundant QK^T** (the old
   replicated scheme issued 1.5× the useful matmul flops). Requires noRS PV (P via smem):
   - Row-max exchange: `Softmax.compute_local_row_max` (fragment+quad reduce) → publish to a
     `(2, tile_m)` fp32 `sStats` smem buffer (one lane per quad) → `NamedBarrierFwd.SoftmaxStats`
     (256 threads) → `utils.fmax` combine → `Softmax.online_softmax_given_max`. Row_sums stay
     per-warpgroup partial; combined once via `finalize(row_sum_combine_fn=...)` before the
     epilogue (LSE + O normalisation then identical in both warpgroups; epilogue unchanged —
     its column-0 gating means only WG0 writes LSE).
   - P sharing: existing noRS `sP` path (each WG stores its half via `make_tiled_copy_C` over the
     N-split QK MMA), but **double-buffered** (`num_P_stages=2`, stage = KV pipeline-state
     `count % 2`, PV reads `A_idx` = V-state `count % 2`): the store targets the other stage than
     the in-flight PV of the previous block, and stage reuse two iterations later is ordered by the
     intervening `PFull` barrier — so only 2 barriers/iteration (SoftmaxStats + PFull), no PEmpty.
   - Block-sparse still uses the replicated-RS config (its consumer drives `mma_pv_fn` without the
     sP stage index); `mma_pv_is_rs=True` keeps the old replicated path selectable everywhere.

H100 (b2 hq8 hkv4 causal, bench.py): **371→423 (s=4k), 378→446 (8k), 382→456 (16k) TFLOPS**,
outputs bit-matched vs the replicated path's error to torch ref. d=256 unchanged ~658; d=64/96/128/256
all PASS (d=96 exercises the shared noRS code). The earlier attempts that measured worse: 2-stage
tile_n=32 (350), no-overlap (400), pack_gqa (neutral), tile_n=48 (sP swizzle/copy-atom mismatch —
compile error), hoisting the sP store above `wait_group(0)` (MLIR segfault — do not reorder that).

DSL gotcha (cost an hour): nested `@cute.jit` closures DO NOT capture enclosing-scope tensors
(arrive as `None` at trace); bind everything through `functools.partial` like `mask_fn` does.

## Backward — DONE as a correct memory-efficient path; fused kernel is the TODO

The fused SM90 bwd (`flash_bwd_sm90.py`) **cannot fit** head_dim=512 in smem: four `[64,512]` tiles
(Q,K,V,dO) = 256KB **alone** exceed 227KB, before the `[64,512]` fp32 `sdQaccum` (128KB). Its MMAs
already N-split dK/dV/dQ across 2 warpgroups (atoms become 256, so it *compiles* at 512) — it fails
at *launch* with `cudaErrorInvalidValue` (smem over the limit). dK+dV register accumulators
(`[tile_n,512]` each) are also a pressure point.

Current solution (`interface.py`): both `FlashAttnFunc.backward` and
`FlashAttnVarlenFunc.backward` route `head_dim > 256` to `_flash_attn_bwd_large_headdim`
— an exact recompute backward (varlen builds a per-document block-causal mask from
cu_seqlens, so Gemma 4's packed training is covered):
- Blocks over the query dim (`q_block=2048`), so the `s_q×s_k` scores are never fully materialised.
- bf16 tensor-core matmuls (fp32 accumulation, matching the kernel) + fp32 softmax & cross-block
  gradient accumulation. Causal block-skipping (only keys up to the diagonal).
- Handles causal / sliding-window / GQA / fp16 / bf16. Asserts no softcap/return_lse-grad
  (Gemma 4 attention uses neither; sink/score_mod/mask_mod also unsupported on this path).

**torch.compile optimisation (2026-06, extended 2026-07 — now ON BY DEFAULT).** Profiling showed
the recompute bwd is **memory-bound, not compute-bound**: the 5 matmuls are a minority of the time,
the rest is fp32 materialisation, casts, and mask traffic on the `[bm, kmax]` tiles. The per-block
body (`_bwd_large_headdim_block`) runs through `torch.compile(dynamic=True)` and was restructured
(2026-07, measured on H100 individually):

- **LSE reconstruction instead of softmax recompute**: `p = exp(s*scale - lse)` using the LSE the
  forward already saved for autograd. One reduction less (~7%), and it makes zero-padding *exact*:
  each score element is independent of its row, and every pad contribution multiplies a zero
  Q/K/V/dO row (so padded rows/keys have exactly zero gradient, no NaN traps).
- **Padding to a q_block multiple** (zero rows; varlen pad tokens form their own document): every
  block becomes `(bm=q_block, kmax=k·q_block)`, so dynamic-shape inference has almost nothing to
  specialise on. `dev512/test_varlen_recompile.py` (30 random varlen batches, totals 3k-23k):
  **4 unique graphs, all compiled at step 0, zero recompiles after, grads correct** — the silent
  eager-fallback fear that kept compile opt-in is structurally eliminated, so it is now the default
  (`FLASH_ATTENTION_LARGE_HEADDIM_COMPILE=0` opts out).
- **In-register masking (+15-18%, the biggest win)**: pass `(bm,1)`/`(1,kmax)` int32 index and
  doc-id vectors plus static causal/window config into the compiled fn and build the mask with
  broadcast compares + `torch.where` — profiling showed the fused exp/mask kernel at only
  ~1.1 TB/s when it loaded a materialised `bm×kmax` bool tile (34% of total bwd time); the index
  form also deletes the per-block eager mask-construction kernels.
- **bf16 matmul outputs kept bf16** (~5%): torch bf16 matmuls already round to bf16 on store, so
  `.float()` on `s`/`dp`/`dk_c`/`dv_c` was pure bandwidth; upcasts happen in-register (`s.float()`,
  `dp.float()` inside the fused kernels) or during the fp32 `+=` (dk/dv). Bit-identical grads.
- **dQ stays bf16** (written once per query block); dK/dV accumulate fp32 across blocks.
- Layout notes: keep plain 4-D `(b,hq,·,·)` batched matmuls with `repeat_interleave`-expanded K/V
  and `.contiguous()` q/dout/delta upfront (inductor otherwise clones strided slices per block).
  A "smarter" GQA-folded 5-D broadcast variant measured **~40% slower** (per-block operand copies:
  the `(g,bm)` merge can't be a view of a block slice) — don't go back there. `max-autotune`: no
  effect. q_block stays 2048 compiled / 1024 eager.

Net (bench.py bwd, b2/hq8/causal): s=4096 **153**, s=8192 **213**, s=16384 **257 TFLOPS** as the
**default** path — old default eager was 67/83/95 (~2.3-2.7×), old opt-in compile was 136/194/243.
At s≥16k it beats the d=256 fused bwd (~241). All 36 `dev512` tests pass; sliding-window bwd
checked vs torch ref; d=64/96/128/256 regression-checked.

### Fused chunked backward — plan (further perf follow-up)

To make the bwd a fused kernel, head-dim chunk `flash_bwd_sm90.py` by factor 2 (256-wide):
- Load Q/K/V/dO in 256-wide d-chunks (smem ≈ 4×32KB + sdQaccum 64KB + P/dS ≈ 209KB < 227KB).
- `S=Q@K^T` and `dP=dO@V^T` accumulate over the 2 d-chunks (MMA_K), softmax/dS computed once on the
  full `[tile_m,tile_n]`.
- `dV_c=P^T@dO_c`, `dK_c=dS^T@Q_c`, `dQ_c=dS@K_c` emitted per chunk; reload operands per chunk.
- Prefer "chunk outside the q-loop" (recompute S/dS per chunk) to keep dK/dV accumulators at
  `[tile_n,256]` (≈128 regs) instead of `[tile_n,512]`.
This touches `load()`, `mma()` (5 fragment sets), `mma_one_m_block()`, smem layout, the dQ TMA-reduce
and `epilogue_dKV` — large and pipeline-sensitive.

## Benchmark vs the SDPA-512 fallback (the thing this replaces)

Gemma 4's head_dim=512 full-attention currently uses query-tiled SDPA + activation
checkpointing (`GPUPlatform/autotrain/gemma4/attention.py::_packed_sdpa_full`).
`dev512/compare_attn.py` benchmarks FA-512 (coop fwd + compiled recompute bwd — **all
defaults**, no env flag) against it, combined fwd+bwd, B=1 H=8 Hkv=4 D=512 bf16 causal on
one H100 80GB (outputs/grads match within bf16 tol):

| seqlen | FA-512 mem / fwd+bwd | SDPA-tiled mem / fwd+bwd | naive SDPA |
|-------:|---------------------:|-------------------------:|-----------:|
|   4096 |  1.0 GB /   2.7 ms   |   1.6 GB /    28 ms      | 2.8 GB / 20 ms |
|   8192 |  2.0 GB /   7.9 ms   |   3.2 GB /   108 ms      | 9.7 GB / 79 ms |
|  16384 |  3.9 GB /    26 ms   |   6.4 GB /   422 ms      | 36.6 GB / 317 ms |
|  32768 |  7.7 GB /    97 ms   |  13.2 GB /  1690 ms      | OOM |
|  65536 | 14.6 GB /   371 ms   |  28.4 GB /  6728 ms      | OOM |
| 131072 | 30.7 GB /  1457 ms   |  65.3 GB / 26957 ms      | OOM |

~10–18× faster fwd+bwd (~25–28× fwd-only), ~38–53% less memory, no O(H·S²) OOM. 128k context
fits on one 80GB H100 (~31 GB), leaving room for ~256k. Packed varlen (doc_len=2048,
`compare_attn_varlen.py`): 15–24× fwd+bwd, ~39–46% less memory (see CLAUDE.md table).
`gemma4_dynamic_attention.py` is copied from the autotrain repo so the comparison is
self-contained. `dev512/sweep_fwd.py` A/Bs fwd kernel configs; `dev512/ab_block.py` A/Bs
compiled bwd block variants.

## End-to-end logits validation (real Gemma 4)

`dev512/compare_logits_fa4.py` loads `google/gemma-4-31B-it` twice: once with all attention
layers routed through this repo's FA4 varlen kernel (`gemma4_fa4_attention.py`, registered via
transformers `AttentionInterface`), once with the default attention. On a short single-document
prompt the logits match: argmax + top-5 identical, **cosine 0.9997** (bf16 noise; re-verified
2026-07-12 with the cooperative-QK forward). So FA-512 is a verified drop-in for Gemma 4's
attention end-to-end (head_dim=512 global + 256 sliding layers). Needs `HF_TOKEN` + ~62 GB model
on an 80 GB H100.

## Verification

- `dev512/check.py` / `dev512/check_varlen.py` — dense / packed-varlen fwd/bwd vs torch reference (args: `--d --dv --causal --hq --hkv --sq --sk --dtype --bwd`).
- `dev512/bench.py` — TFLOPS for fwd/bwd.
- `dev512/test_hdim512.py` — pytest, 36 cases (dtype × causal × GQA/MHA/MQA × seqlen), all pass.
  Run from `dev512/`: `cd dev512 && pytest test_hdim512.py -q` (so the installed `flash-attn-4`
  cute package is used instead of the FA2-importing top-level `flash_attn/__init__.py`).

Note: symmetric `head_dim=192` *backward* is broken in this tree+deps (`flash_bwd_postprocess.py`
builds an M=192 MMA → "M-mode must be 64") — pre-existing, unrelated to the 512 work.
