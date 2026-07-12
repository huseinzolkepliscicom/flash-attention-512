"""A/B the compiled bwd block fn: LSE-reconstruction vs row-softmax recompute."""
import math, time, torch

def block_lse(qb, kf_b, vf_b, dob, delta_b, lse_b, scale, mask):
    s = torch.matmul(qb, kf_b.transpose(-1, -2)).float()
    if mask is not None:
        s = s.masked_fill(mask, float("-inf"))
    p = torch.exp(s * scale - lse_b)
    p_cast = p.to(qb.dtype)
    dp = torch.matmul(dob, vf_b.transpose(-1, -2)).float()
    ds = (p * (dp - delta_b) * scale).to(qb.dtype)
    dv_c = torch.matmul(p_cast.transpose(-1, -2), dob).float()
    dq_b = torch.matmul(ds, kf_b)
    dk_c = torch.matmul(ds.transpose(-1, -2), qb).float()
    return dq_b, dk_c, dv_c

def block_softmax(qb, kf_b, vf_b, dob, delta_b, lse_b, scale, mask):
    s = torch.matmul(qb, kf_b.transpose(-1, -2)).float() * scale
    if mask is not None:
        s = s.masked_fill(mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    p_cast = p.to(qb.dtype)
    dp = torch.matmul(dob, vf_b.transpose(-1, -2)).float()
    ds = (p * (dp - delta_b) * scale).to(qb.dtype)
    dv_c = torch.matmul(p_cast.transpose(-1, -2), dob).float()
    dq_b = torch.matmul(ds, kf_b)
    dk_c = torch.matmul(ds.transpose(-1, -2), qb).float()
    return dq_b, dk_c, dv_c

def main():
    dev, dt = "cuda", torch.bfloat16
    b, hq, d = 2, 8, 512
    scale = 1.0 / math.sqrt(d)
    for name, fn in (("lse", block_lse), ("softmax", block_softmax)):
        cfn = torch.compile(fn, dynamic=True)
        for kmax in (4096, 8192, 16384):
            bm = 2048
            qb = torch.randn(b, hq, bm, d, device=dev, dtype=dt) / 2
            kf = torch.randn(b, hq, kmax, d, device=dev, dtype=dt) / 2
            vf = torch.randn(b, hq, kmax, d, device=dev, dtype=dt) / 2
            dob = torch.randn(b, hq, bm, d, device=dev, dtype=dt) / 2
            delta = torch.randn(b, hq, bm, 1, device=dev, dtype=torch.float32)
            lse = torch.randn(b, hq, bm, 1, device=dev, dtype=torch.float32).abs() + 3
            i = torch.arange(kmax - bm, kmax, device=dev).view(-1, 1)
            j = torch.arange(kmax, device=dev).view(1, -1)
            mask = (j > i).view(1, 1, bm, kmax)
            for _ in range(3):
                cfn(qb, kf, vf, dob, delta, lse, scale, mask)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(10):
                cfn(qb, kf, vf, dob, delta, lse, scale, mask)
            torch.cuda.synchronize()
            t = (time.time() - t0) / 10
            fl = 5 * 2 * b * hq * bm * kmax * d
            print(f"{name:8s} kmax={kmax:6d}: {t*1e3:7.2f} ms  {fl/t/1e12:6.1f} TFLOPS")

if __name__ == "__main__":
    main()
