"""
    w15_dsa_indexer.py — DSA 的 K1：lightning indexer 的分数 kernel（Triton）

    对每个历史 toekn，算一个索引分数，供后续 Top-K 选择

形状（decode 一步，T=1）：
    q:        [H=64, D=128]  fp16
    k_cache:  [S, D=128]     uint8（fp8 e4m3 的位模式，存着但按 fp16 解）
    k_scale:  [S]            fp32（per-token，因为 block=128 = D）
    w:        [H=64]         fp32（weights_proj 的输出，已乘 n_heads**-0.5）

算：
    score[s] = sum_h(w[h]) * ReLU( q[h] · (k[s] * k_scale[s]))
    四步：
        1、反量化：k[s] * k_scale[s]，把 FP8 的 k 还原成近似的 FP16 值
        2、点积：q[h] · k[s]，第 h 个索引头的 query 和 key 的 128 维点积
        3、ReLU，负相关信号清零
        4、加权求和


现在 K1 里面加了 top-k 的直方图，K1算完的分数，可以不用写回显存就统计，把 score 按值大小分到 4096 个段里 数个数 

"""

import torch
import triton
import triton.language as tl

PEAK_GBS = 221.4
H = 64          # Lightning Indexer 的索引头
D = 128
NBIN = 4096     # 直方图桶数：12 位分桶，8 位太粗（阈值桶里会挤几千个元素）
SHIFT = 20      # 32 - 12，右移多少位得到桶号


@triton.jit
def _f2u(x):
    # float32 -> uint32 的单调映射：正数置符号位、负数取反，保证 float 的大小序 == uint 的大小序
    xi = x.to(tl.int32, bitcast=True)
    return tl.where(xi < 0, ~xi, xi ^ -2147483648).to(tl.uint32)


@triton.jit
def indexer_kernel(q_ptr, k_ptr, ks_ptr, w_ptr, out_ptr,
                   S, BLOCK_S: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                   hist_ptr=None, HIST: tl.constexpr = False,
                   SHIFT: tl.constexpr = 20):
    pid = tl.program_id(0)          # grid(S/BLOCK_S)  每个 program 负责 BLOCK_S 个 token 的分数
    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)

    # 这里每个program都加载的这个q，被加载了多次，但第一次HBM读，其余都是在L2里面
    # q 是 [64,128]
    q = tl.load(q_ptr + offs_h[:, None] * D + offs_d[None, :])      # [H, D] fp16
    w = tl.load(w_ptr + offs_h)                                     # [H]

    # 当前 program 负责的 token 范围，BLOCK_S = 256
    offs_s = pid * BLOCK_S + tl.arange(0, BLOCK_S)
    mask_s = offs_s < S
    # fp8 的 load 不吃 mask，某些 Triton 版本对 FP8 的 masked load 支持不好
    # 改用夹取，避免 OOB（越界访问）
    safe_s = tl.minimum(offs_s, S - 1)       

    k = tl.load(k_ptr + safe_s[:, None] * D + offs_d[None, :])      # [BLOCK_S, D] fp8e4m3
    ks = tl.load(ks_ptr + safe_s)                                   # [BLOCK_S] fp32

    # 反量化 k.to(tl.float16)：FP8 → FP16
    kf = (k.to(tl.float16) * ks[:, None].to(tl.float16))            # [BLOCK_S, D] fp16
    logits = tl.dot(q, tl.trans(kf))                                # [H, BLOCK_S] fp32
    logits = tl.maximum(logits, 0.0)                                # ReLU
    # logits形状 [H, BLOCK_S]， w 形状 [64]，升维到[64,1]，再广播到 [64,256] 和 logits 逐元素相乘
    # 然后[64, 256]，这里64是索引头编号，不是主注意力query/kv头的编号
    # 256是历史token编号，所以沿着 dim0 求和，得到每个 token 的分数
    score = tl.sum(logits * w[:, None], 0)                          # [BLOCK_S]
    tl.store(out_ptr + offs_s, score, mask=mask_s)
    # 可选：顺手把 score 的分桶直方图累加掉（HIST=True 时才编进 kernel）。
    # 这样 top-k 的第一步就不用再单独 launch 一个 kernel、也不用再读一遍 score。
    if HIST:
        tl.atomic_add(hist_ptr + (_f2u(score) >> SHIFT).to(tl.int32), 1, mask=mask_s)


def build_case(S, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(H, D, generator=g, device="cuda", dtype=torch.float16)
    k = (torch.randn(S, D, generator=g, device="cuda") * 0.5).to(torch.float16)
    k_scale = (k.abs().amax(dim=1) / 448.0).clamp_min(1e-6)         # e4m3 上限 448
    k_fp8 = (k.float() / k_scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    k_bits = k_fp8.contiguous()
    w = torch.randn(H, generator=g, device="cuda") * 64 ** -0.5
    return q, k_bits, k_scale.contiguous(), w.contiguous()


def ref_index_score(q, k_bits, k_scale, w):
    kf = k_bits.to(torch.float32) * k_scale[:, None]
    logits = q.float() @ kf.T                                       # [H, S]
    return (torch.relu(logits) * w[:, None]).sum(0)                 # [S]


NCU = "/usr/local/cuda/bin/ncu"
_UNIT = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}   # ncu 的时间默认是 ns


def run_ncu_once(S, BLOCK_S=256, num_warps=8):
    """给 ncu 子进程用：只建 case + 打一次 kernel（不做 ref、不计时）"""
    q, k_bits, k_scale, w = build_case(S)
    out = torch.empty(S, device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(S, BLOCK_S),)
    indexer_kernel[grid](q, k_bits, k_scale, w, out, S, BLOCK_S, H, D, num_warps=num_warps)
    torch.cuda.synchronize()


def measure_ncu(S, BLOCK_S=256, num_warps=8, kernel="indexer_kernel"):
    """跑一次 ncu，返回 (dram_bytes, duration_us)；两者来自同一次 launch。"""
    import csv
    import io
    import subprocess
    import sys

    code = f"import w15_dsa_indexer as m; m.run_ncu_once({S}, {BLOCK_S}, {num_warps})"
    out = subprocess.run(
        [NCU, "--csv", "--target-processes", "all", "-k", kernel, "--launch-count", "1",
         "--metrics", "dram__bytes_read.sum,gpu__time_duration.sum", sys.executable, "-c", code],
        capture_output=True, text=True, check=True).stdout

    MET = ("dram__bytes_read.sum", "gpu__time_duration.sum")
    got = {r[-3]: r for r in csv.reader(io.StringIO(out)) if len(r) >= 3 and r[-3] in MET}
    return (float(got[MET[0]][-1].replace(",", "")),
            float(got[MET[1]][-1].replace(",", "")) * _UNIT[got[MET[1]][-2]])


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def run(S, BLOCK_S=256, num_warps=8):
    q, k_bits, k_scale, w = build_case(S)
    out = torch.empty(S, device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(S, BLOCK_S),)

    def launch():
        indexer_kernel[grid](q, k_bits, k_scale, w, out, S, BLOCK_S, H, D, num_warps=num_warps)

    launch()
    torch.cuda.synchronize()

    ref = ref_index_score(q, k_bits, k_scale, w)
    diff = (out - ref).abs()
    rel = (diff.norm() / ref.norm()).item()     # 全局 L2 相对误差（逐元素 rel 在分数过零处会爆）
    mx = diff.max().item()

    ms = bench(launch)
    ok = "PASS" if rel < 3e-3 else "FAIL"
    print(f"S={S:>6}  {ms*1e3:7.1f} us  max|diff|={mx:.3e}  rel={rel:.3e}  {ok}")
    return ok == "PASS"


if __name__ == "__main__":
    import sys

    print(torch.cuda.get_device_name(0))
    print(f"indexer: H={H} D={D} (q 一次 16 KB，k 每 token 128 B fp8 + 4 B scale)")
    if "--ncu" in sys.argv:
        # S 上限 32768：k 4 MB + q 1 MB 已远超工作集，32 MB 时才真的压 DRAM
        print(f"{'S':>7} {'dram_MB':>9} {'dur_us':>9} {'GB/s':>7} {'%of221':>7}")
        for S in (512, 4096, 16384, 32768):
            b, us = measure_ncu(S)
            gbps = b / (us * 1e-6) / 1e9
            print(f"{S:>7} {b / 2 ** 20:>9.2f} {us:>9.1f} {gbps:>7.1f} "
                  f"{gbps / PEAK_GBS * 100:>6.1f}%")
    else:
        oks = [run(S) for S in (512, 1024, 4096, 16384)]
        print("结论：", "全部 PASS" if all(oks) else "有 FAIL")
