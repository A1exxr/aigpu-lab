"""
    w15_dsa_topk.py — DSA 的 K2：从 S 个分数里选 top-k（k=2048）

输入：score[S] fp32（K1 的输出，T=1）
输出：idx[k] int32（集合正确即可，顺序不重要）

算法：基数选择（radix select），4 轮 8-bit
    1) float -> uint32 单调映射：正数 u = b | 0x80000000，负数 u = ~b
       （把 float 的位模式重映射，使“浮点更大”等价于“无符号整数更大”）
    2) 第 1 轮看 bit31..24，对全部元素做 256 桶直方图；从 255 往 0 累加，
       跨过 k 的那一桶就是这一位的值
    3) 后面 3 轮只看"高 8 位等于已定前缀"的元素
    4) 4 轮后得到第 k 大的确切值 thr
    5) 第二遍：> thr 的全要；== thr 的补到正好 k 个

基数选择：
    比如 S = 16384 个 token 的 Indexer 分数，要选出最大的 2048 个
    最朴素的做法：排序
        把 16384 个分数从大到小排一遍，取前 2048 个
        排序是 O(S logS)，S很大时就慢，而且我们不需要完整排序，只需要知道“第 2048 大的值是多少”，然后比它大的全要

    基数选择的思路：像查字典一样逐位缩小范围
        不直接比较分数，而是看分数的二进制位，从最高位开始，一位一位的确定第2048大的值

        想象在字典里找第 2048 个单词，你不会把所有单词排一遍，而是：
            先看首字母：A 开头的有多少个？B 开头有多少个？……累加到某个字母时超过 2048，说明目标在这个字母里。
            再看第二个字母：在这个字母开头的单词里，第二个字母是 a 的有多少？b 的有多少？……再缩小。
            继续看第三个字母、第四个字母……
        每看一位，范围就缩小一次，4 次之后就能精确定位到那个单词


    例子：假设只有 8 个分数，要选第 3 大的。为了简单，假设分数已经映射成 8 位整数
        u = [240, 224, 208, 192, 176, 160, 144, 128]

        第 1 轮：看高 4 位（简化成 4 位一轮，实际是 8 位）
            240 = 1111 0000  → 高 4 位 = 1111 = 15
            224 = 1110 0000  → 高 4 位 = 1110 = 14
            208 = 1101 0000  → 高 4 位 = 1101 = 13
            192 = 1100 0000  → 高 4 位 = 1100 = 12
            176 = 1011 0000  → 高 4 位 = 1011 = 11
            160 = 1010 0000  → 高 4 位 = 1010 = 10
            144 = 1001 0000  → 高 4 位 = 1001 = 9
            128 = 1000 0000  → 高 4 位 = 1000 = 8

        做直方图：高 4 位是 15 的有 1 个，14 的有 1 个，13 的有 1 个
            高4位=15：1 个  → 累计 1
            高4位=14：1 个  → 累计 2
            高4位=13：1 个  → 累计 3  ← 超过 3 了
            
            所以第 3 大的数，高 4 位是 13。前面 15 和 14 各 1 个，已经占了 2 个，还差 1 个，在 13 这一组里
            记录：prefix = 13，remain = 3 - 2 = 1（在 13 这组里找第 1 大）

        第 2 轮：在高 4 位 = 13 的数里，看低 4 位
            高 4 位 = 13 的数只有 208 = 1101 0000，低 4 位 = 0000 = 0
            直方图：低 4 位 = 0 的有 1 个。从高往低累加，累计 1 ≥ remain=1，所以低 4 位 = 0
            记录：prefix = 13 0 = 208（高 4 位 + 低 4 位拼起来），remain = 1 - 0 = 1
            结束：第 3 大的值 = 208

    这里真实的分数是32位，不是8位，32 位一次看 8 位，分 4 轮：
    轮次	               看哪 8 位	                确定什么
    第 1 轮	            bit 31~24（最高 8 位）	    第 k 大的高 8 位
    第 2 轮	            bit 23~16	               在“高 8 位匹配”的数里，确定次高 8 位
    第 3 轮	            bit 15~8	               继续
    第 4 轮	            bit 7~0（最低 8 位）	    确定最低 8 位
    4 轮后，32 位全部确定，就是第 k 大的确切值 thr

    多个 program 并行写 idx，通过 atomic_add 预订连续空间，不冲突



判据：与 torch.topk 的集合一致（tie 允许不同）
"""
import torch
import triton
import triton.language as tl

K = 2048


@triton.jit
def hist_kernel(u_ptr, hist_ptr, n, shift, prefix, HAS_PREFIX: tl.constexpr,
                BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    u = tl.load(u_ptr + offs, mask=m, other=0)
    if HAS_PREFIX:
        m = m & ((u >> (shift + 8)) == prefix)
    digit = (u >> shift) & 0xFF
    tl.atomic_add(hist_ptr + digit, 1, mask=m)


# 输出 > thr 的索引   threshold 阈值
@triton.jit
def emit_gt_kernel(u_ptr, idx_ptr, cnt_ptr, n, thr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    u = tl.load(u_ptr + offs, mask=m, other=0)
    take = m & (u > thr)                                        # 这个元素严格大于阈值
    pos = tl.atomic_add(cnt_ptr, tl.sum(take.to(tl.int32)))
    # 组内前缀和，保证同一 CTA 内的位置连续、不重复
    loc = tl.cumsum(take.to(tl.int32), 0) - take.to(tl.int32)
    tl.store(idx_ptr + pos + loc, offs, mask=take)


# 输出 == thr 的索引 补到k个
@triton.jit
def emit_eq_kernel(u_ptr, idx_ptr, cnt_ptr, eq_cnt_ptr, n, thr, k, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    u = tl.load(u_ptr + offs, mask=m, other=0)
    eq = m & (u == thr)
    n_eq = tl.sum(eq.to(tl.int32))
    base = tl.atomic_add(eq_cnt_ptr, n_eq)          # 本 CTA 在"等于 thr"队列里的起点
    # 只要前 (k - 已收) 个
    gt = tl.load(cnt_ptr)
    room = tl.maximum(k - gt - base, 0)
    loc = tl.cumsum(eq.to(tl.int32), 0) - eq.to(tl.int32)
    take = eq & (loc < room)
    tl.store(idx_ptr + gt + base + loc, offs, mask=take)


# 浮点 ——> uint32 单调映射   最小的负数映射到最小的 u，最大的正数映射到最大的 u
# 单调性成立，浮点比较变成无符号整数比较
def to_u32(x):
    b = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(b < 0x80000000, b | 0x80000000, b ^ 0xFFFFFFFF)


def from_bits(x):
    return x.view(torch.float32)


def triton_topk(score, k=K, BLOCK=1024):
    n = score.numel()
    u = to_u32(score).contiguous()
    grid = (triton.cdiv(n, BLOCK),)
    # 256个桶，hist[d] = 最高 8 位等于 d 的元素数
    hist = torch.zeros(256, device=score.device, dtype=torch.int32) 
    prefix, remain = 0, k
    # 4轮基数选择
    for shift in (24, 16, 8, 0):
        # 直方图交给 torch.bincount：Triton 里每元素 atomic_add 到 256 个全局桶
        # 会被串行化（实测 1.8 ms），这里先用 bincount 把算法跑通
        # shift=24时，所有 S 个元素的最高 8 位
        # 第2-4轮时，只保留高位等于prefix的元素
        d_all = (u >> shift) & 0xFF      
        if shift < 24:
            d_all = d_all[(u >> (shift + 8)) == prefix]
        hist = torch.bincount(d_all, minlength=256)[:256]
        rev = torch.cumsum(hist.flip(0), 0)                 # 从高到低的累积 rev[j] = sum_{d >= 255-j}
        idx = int(torch.nonzero(rev >= remain)[0])
        acc = int(rev[idx - 1]) if idx > 0 else 0
        digit = 255 - idx
        prefix = digit if shift == 24 else (prefix << 8) | digit
        remain -= acc
    thr = prefix  # 4 轮后 prefix 就是完整的 32 位

    idx = torch.empty(k, device=score.device, dtype=torch.int32)
    cnt = torch.zeros(1, device=score.device, dtype=torch.int32)
    emit_gt_kernel[grid](u, idx, cnt, n, thr, BLOCK)
    eq_cnt = torch.zeros(1, device=score.device, dtype=torch.int32)
    emit_eq_kernel[grid](u, idx, cnt, eq_cnt, n, thr, k, BLOCK)
    return idx


def ref_topk(score, k=K):
    return torch.topk(score, k).indices.to(torch.int32)


def topk(score, k=K, backend="torch"):
    """K2 的唯一入口：K3 只调这个

    backend="torch"  : torch.topk（CUB radix select，单 kernel、零同步）—— 默认，快
    backend="triton" : 本文件的基数选择，驱动方式是多 kernel + 逐轮 device->host 同步，慢 1~2 个数量级
                       （正确性已验证；将来换成 CUDA 单 kernel 时替换这一支）
    """
    if backend == "torch":
        return torch.topk(score, min(k, score.numel())).indices.to(torch.int32)
    if backend == "triton":
        return triton_topk(score, min(k, score.numel()))
    raise ValueError(f"unknown backend: {backend}")


def bench(fn, iters=30, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def run(S, k=K):
    g = torch.Generator(device="cuda").manual_seed(0)
    score = torch.randn(S, generator=g, device="cuda", dtype=torch.float32)

    got = topk(score, k, backend="triton")
    ref = ref_topk(score, k)
    ok = set(got.tolist()) == set(ref.tolist())
    ok_t = set(topk(score, k, backend="torch").tolist()) == set(ref.tolist())

    ms = bench(lambda: topk(score, k, backend="triton"))
    ms_ref = bench(lambda: topk(score, k, backend="torch"))
    nbytes = 4 * S * 4 + 2 * S * 4          # 4 轮直方图 + 两遍输出
    gbs = nbytes / (ms * 1e-3) / 1e9
    print(f"S={S:>7}  我们 {ms*1e3:8.1f} us | torch.topk {ms_ref*1e3:7.1f} us "
          f"({ms/ms_ref:5.1f}×) | {gbs:6.1f} GB/s | 交集={len(set(got.tolist()) & set(ref.tolist()))}/{k} "
          f"{'PASS' if ok else 'FAIL'} | torch {'PASS' if ok_t else 'FAIL'}")
    return ok and ok_t


if __name__ == "__main__":
    print(torch.cuda.get_device_name(0))
    oks = [run(S) for S in (4096, 16384, 65536)]
    print("结论：", "全部 PASS" if all(oks) else "有 FAIL")
