"""Sweep SM90 fwd configs for head_dim=512 (Gemma 4 global layers).

Calls _flash_attn_fwd directly so tile_mn / intra_wg_overlap / pack_gqa can be
overridden per run. Each config is checked against the torch reference before
being timed, so a fast-but-wrong config can't win.
"""
import argparse, math, time
import torch
from flash_attn.cute.interface import _flash_attn_fwd


def ref_attn(q, k, v, causal, scale):
    b, s, hq, d = q.shape
    hkv = k.shape[2]
    rep = hq // hkv
    kf = k.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    vf = v.repeat_interleave(rep, dim=2).transpose(1, 2).float()
    qf = q.transpose(1, 2).float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        mask = torch.triu(torch.ones(s, s, device=q.device, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))
    p = scores.softmax(-1)
    return torch.matmul(p, vf).transpose(1, 2)


def bench(fn, iters=30, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s", type=int, default=8192)
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--hq", type=int, default=8)
    ap.add_argument("--hkv", type=int, default=4)
    ap.add_argument("--causal", type=int, default=1)
    ap.add_argument("--check-s", type=int, default=2048, help="seqlen for the correctness check")
    args = ap.parse_args()
    dev, dt, d = "cuda", torch.bfloat16, 512
    causal = bool(args.causal)
    scale = 1.0 / math.sqrt(d)
    torch.manual_seed(0)

    q = torch.randn(args.b, args.s, args.hq, d, device=dev, dtype=dt) / 2
    k = torch.randn(args.b, args.s, args.hkv, d, device=dev, dtype=dt) / 2
    v = torch.randn(args.b, args.s, args.hkv, d, device=dev, dtype=dt) / 2
    qc = torch.randn(1, args.check_s, args.hq, d, device=dev, dtype=dt) / 2
    kc = torch.randn(1, args.check_s, args.hkv, d, device=dev, dtype=dt) / 2
    vc = torch.randn(1, args.check_s, args.hkv, d, device=dev, dtype=dt) / 2
    oref = ref_attn(qc, kc, vc, causal, scale)

    flops = 2 * 2 * args.b * args.hq * args.s * args.s * d
    if causal:
        flops /= 2

    # (label, tile_mn, intra_wg_overlap, pack_gqa, mma_pv_is_rs)
    configs = [
        ("m64n80_RS_replicated (old)", (64, 80), True, None, True),
        ("m64n64_coop_ol (new default)", (64, 64), True, None, False),
        ("m64n64_coop_nool", (64, 64), False, None, False),
        ("m64n64_coop_ol_packgqa", (64, 64), True, True, False),
    ]
    for label, tile_mn, overlap, pack_gqa, pv_rs in configs:
        kw = dict(causal=causal, softmax_scale=scale, tile_mn=tile_mn,
                  intra_wg_overlap=overlap, pack_gqa=pack_gqa, mma_pv_is_rs=pv_rs)
        try:
            oc, _ = _flash_attn_fwd(qc, kc, vc, **kw)
            err = (oc.float() - oref).abs().max().item()
            ref_err = (ref_attn(qc, kc, vc, causal, scale) - oref).abs().max().item()
            if err > max(4e-2, 10 * ref_err + 1e-3):
                print(f"{label:34s}  FAIL max_abs_err={err:.4e}")
                continue
            t = bench(lambda: _flash_attn_fwd(q, k, v, **kw))
            print(f"{label:34s}  {t*1e3:7.3f} ms  {flops/t/1e12:6.1f} TFLOPS  (err {err:.1e})")
        except Exception as e:
            msg = str(e).split(chr(10))[0][:110]
            print(f"{label:34s}  ERROR: {msg}")


if __name__ == "__main__":
    main()
