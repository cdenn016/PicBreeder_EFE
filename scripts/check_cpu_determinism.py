"""CPU determinism check: one fixed input through a fixed transformer-like stack, many passes.

A correct CPU should return bit-identical outputs for identical inputs at a fixed thread count.
Run this before any experiment whose results depend on small logit differences::

    python scripts/check_cpu_determinism.py 8 120

Arguments are the thread count and the number of passes. Prints one JSON line with, per dtype,
the number of passes that differ from the first and the largest difference (a comparison with a
NaN or an infinity counts as an infinite difference). Uses only torch.
See docs/cpu-nondeterminism_2026-12-09.md for the result that motivated it.
"""
import sys, time, json, math, torch, torch.nn.functional as F
threads = int(sys.argv[1]); passes = int(sys.argv[2])
torch.set_num_threads(threads); torch.manual_seed(0)
d, L, B, S, H = 1152, 12, 16, 48, 4
Wq = [torch.randn(d, d) / d**0.5 for _ in range(L)]; Wv = [torch.randn(d, d) / d**0.5 for _ in range(L)]
W1 = [torch.randn(4 * d, d) / d**0.5 for _ in range(L)]; W2 = [torch.randn(d, 4 * d) / (4 * d)**0.5 for _ in range(L)]
head = torch.randn(32000, d) / d**0.5
x0 = torch.randn(B, S, d)
def fwd(dtype):
    x = x0.to(dtype)
    for i in range(L):
        q = (x @ Wq[i].to(dtype).T).view(B, S, H, d // H).transpose(1, 2)
        v = (x @ Wv[i].to(dtype).T).view(B, S, H, d // H).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, q, v, is_causal=True).transpose(1, 2).reshape(B, S, d)
        x = x + a
        x = x + F.gelu(x @ W1[i].to(dtype).T) @ W2[i].to(dtype).T
        x = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(dtype)
    return (x[:, -4:] @ head.to(dtype).T).float()
out = {"torch": torch.__version__, "threads": threads, "passes": passes}
with torch.no_grad():
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        ref = fwd(dt); diffs = []; t0 = time.perf_counter()
        for _ in range(passes - 1):
            diff = float((fwd(dt) - ref).abs().max())
            diffs.append(diff if math.isfinite(diff) else float("inf"))  # NaN > 0 is False: it would count as equal
        out[name] = {"max_abs": float(ref.abs().max()), "n_nonzero": sum(x > 0 for x in diffs), "n_gt_1e-3": sum(x > 1e-3 for x in diffs),
                     "n_gt_1": sum(x > 1 for x in diffs), "max_diff": max(diffs), "sec_per_pass": round((time.perf_counter() - t0) / (passes - 1), 3)}
print(json.dumps(out), flush=True)
