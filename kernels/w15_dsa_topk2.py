"""
    把 top-k 拆成  直方图 + 阈值 + 压缩  三步，直方图那一步可以合进 indexer kernel

    为什么要重写：torch.topk 在 S=16384 上是 65~80 us（只读 64 KB），因为 CUB radix select
    要多次 pass + 多次 launch
    这里改成 256 桶直方图 + 一次并行压缩，只读两遍 score

三个 kernel：
    hist_kernel    : score -> hist[256]        （真正要合进 indexer 的就是这一段）
    thr_kernel     : hist[256] -> thr_bin      （单 CTA，256 个桶顺序扫）
    compact_kernel : score + thr_bin -> sel    （并行压缩，原子计数分配槽位）

    阈值取的是 桶边界，所以选出来的个数可能略多于/少于 k，最后用原子计数截到 k
"""
import torch
import triton
import triton.language as tl

NBIN = 4096          # 12 位分桶：8 位太粗，桶里挤着几千个元素时会退化成随机挑选


@triton.jit
def _f2u(x):
    # float32 -> uint32 的单调映射：正数置符号位、负数取反，保证 float 的大小序 == uint 的大小序
    xi = x.to(tl.int32, bitcast=True)
    return tl.where(xi < 0, ~xi, xi ^ -2147483648).to(tl.uint32)


@triton.jit
def hist_kernel(score_ptr, hist_ptr, S, BLOCK: tl.constexpr, SHIFT: tl.constexpr = 20):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < S
    x = tl.load(score_ptr + offs, mask=mask, other=0.0)
    b = (_f2u(x) >> SHIFT).to(tl.int32)
    tl.atomic_add(hist_ptr + b, 1, mask=mask)


@triton.jit
def thr_kernel(hist_ptr, thr_ptr, K, NBIN: tl.constexpr):
    """找阈值桶 b*：让「桶号 >= b*」的元素个数刚好 >= K

    above[b] = 严格大于桶 b 的元素数 = total - cum[b]，它随 b 单调不增
    所以最大的满足 above[b] >= K 的 b，再加 1，就是 b*
    """
    offs = tl.arange(0, NBIN)
    c = tl.load(hist_ptr + offs).to(tl.int32)
    cum = tl.cumsum(c, 0)                       # 低位 -> 高位的累计（含自己）
    total = tl.sum(c, 0)
    above = total - cum                         # 严格大于桶 b 的元素个数
    b = tl.max(tl.where(above >= K, offs, -1), 0) + 1
    b = tl.minimum(b, NBIN - 1)
    tl.store(thr_ptr, b)


@triton.jit
def compact_kernel(score_ptr, sel_ptr, cnt_ptr, thr_ptr, S, K, BLOCK: tl.constexpr, SHIFT: tl.constexpr = 20):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < S
    x = tl.load(score_ptr + offs, mask=mask, other=0.0)
    key = _f2u(x)
    thr = tl.load(thr_ptr).to(tl.uint32) << SHIFT
    keep = mask & (key >= thr)
    n = tl.sum(keep.to(tl.int32), 0)
    base = tl.atomic_add(cnt_ptr, n)
    rank = tl.cumsum(keep.to(tl.int32), 0) - 1
    room = K - base
    take = keep & (rank < room)
    tl.store(sel_ptr + base + rank, offs.to(tl.int32), mask=take)


def topk2(score, k, block=1024, hist=None, thr=None, cnt=None, sel=None):
    """两阶段近似 top-k。缓冲区全部由调用方复用：每轮只做 hist.zero_()

    返回 (sel, cnt, hist)：`cnt` 是 device 上的计数，**不要在这里 .item()**——
    一次 D2H 同步 ~15 us，会让整个函数从 40 us 变 180 us（实测）
    """
    S = score.numel()
    if hist is None:
        hist = torch.zeros(NBIN, device=score.device, dtype=torch.int32)
    if thr is None:
        thr = torch.zeros(1, device=score.device, dtype=torch.int32)
    if cnt is None:
        cnt = torch.zeros(1, device=score.device, dtype=torch.int32)
    if sel is None:
        sel = torch.empty(k, device=score.device, dtype=torch.int32)
    hist.zero_()
    cnt.zero_()
    hist_kernel[(triton.cdiv(S, block),)](score, hist, S, block)
    thr_kernel[(1,)](hist, thr, k, NBIN)
    compact_kernel[(triton.cdiv(S, block),)](score, sel, cnt, thr, S, k, block)
    return sel, cnt, hist


if __name__ == "__main__":
    dev = "cuda"
    k = 2048

    def med(fn, it=30):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(it):
            s0 = torch.cuda.Event(True)
            s1 = torch.cuda.Event(True)
            s0.record()
            fn()
            s1.record()
            torch.cuda.synchronize()
            ts.append(s0.elapsed_time(s1))
        ts.sort()
        return ts[len(ts) // 2] * 1000

    for S in (4096, 16384, 32768):
        score = torch.randn(S, device=dev)
        ref = torch.topk(score, k, sorted=False).indices

        hist = torch.zeros(NBIN, device=dev, dtype=torch.int32)
        thr = torch.zeros(1, device=dev, dtype=torch.int32)
        cnt = torch.zeros(1, device=dev, dtype=torch.int32)
        sel = torch.empty(k, device=dev, dtype=torch.int32)
        g = (triton.cdiv(S, 1024),)

        t_hist = med(lambda: hist_kernel[g](score, hist, S, 1024))
        t_thr = med(lambda: thr_kernel[(1,)](hist, thr, k, NBIN))
        thr_kernel[(1,)](hist, thr, k, NBIN)
        t_comp = med(lambda: compact_kernel[g](score, sel, cnt, thr, S, k, 1024))
        t_ref = med(lambda: torch.topk(score, k, sorted=False))
        t_all = med(lambda: topk2(score, k, hist=hist, thr=thr, cnt=cnt, sel=sel))

        sel_buf, cnt_buf, _ = topk2(score, k, hist=hist, thr=thr, cnt=cnt, sel=sel)
        n = int(cnt_buf.item())
        inter = torch.isin(sel_buf[:min(n, k)].long(), ref).float().mean().item()
        print(f"S={S:>6}  重合 {inter*100:5.1f}%  | torch.topk {t_ref:6.1f}"
              f"  | topk2 {t_all:6.1f} = hist {t_hist:5.1f} + thr {t_thr:5.1f} + comp {t_comp:5.1f}")