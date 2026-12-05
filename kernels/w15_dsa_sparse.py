"""
    w15_dsa_sparse.py — DSA 的 K3：稀疏 MLA（只对 Top-K 选中的 2048 个 token 做注意力）

    K1 给分数、K2 给 2048 个下标，这里拿下标去 cache 里 gather，剩下的与 w14 的稠密版逐行相同

    和 w14_mla_paged.py 的区别：
        稠密版循环的是"第几个 token"，offz_kv = kv_start + arange(BLOCK_KV)
        稀疏版循环的是"第几个被选中的 token"，sel = load(idx_ptr + j0 + arange(BLOCK_KV))
        分页映射一行没改：page = sel // BLOCK_N, slot = sel % BLOCK_N, row = phys*BLOCK_N + slot

    判据：
        1) 与 torch 参考（只在这 2048 个下标上做 softmax）rel < 3e-3
        2) 字节 = n_sel * 1152 B（fp16 的 576 维），与 S_kv 无关
"""
import math

import torch
import triton
import triton.language as tl

from w14_mla_paged import (
    build_case,
    mla_combine_kernel,
    KV_DIM,
    KV_LORA_RANK,
    QK_ROPE_HEAD_DIM,
    NUM_HEADS,
)

PEAK_GBS = 221.4
BLOCK_M = 32
TOP_K = 2048


# ---------------------------------------------------------------- 尺子
def ref_sparse(q_abs, q_rope, kv_cache, sel, scale):
    '''
        这里 sel 就是top-k 选出来的 2048 个下标
    '''
    kv = kv_cache[sel]                                    # [n_sel, 576]
    scores = q_abs @ kv[:, :KV_LORA_RANK].T + q_rope @ kv[:, KV_LORA_RANK:].T
    probs = torch.softmax(scores.float() * scale, dim=-1)
    return probs @ kv[:, :KV_LORA_RANK].float()


# ---------------------------------------------------------------- kernel
@triton.jit
def mla_sparse_kernel(
    kv_ptr, block_table_ptr, idx_ptr,
    q_abs_ptr, q_rope_ptr,
    partial_o_ptr, partial_m_ptr, partial_l_ptr,
    n_sel, s_kv, scale,
    BLOCK_KV: tl.constexpr,
    KV_LORA_RANK: tl.constexpr, QK_ROPE_HEAD_DIM: tl.constexpr, KV_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr,
    PAGED: tl.constexpr, BLOCK_N: tl.constexpr, NSTAGES: tl.constexpr,
):
    pid_m = tl.program_id(0)                    
    split_id = tl.program_id(1)
    h0 = pid_m * BLOCK_M

    per_split = tl.cdiv(n_sel, NUM_SPLITS)          # 切的是被选中的下标列表
    j_lo = split_id * per_split
    j_hi = tl.minimum(j_lo + per_split, n_sel)

    offs_m = tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, KV_LORA_RANK)
    offs_r = tl.arange(0, QK_ROPE_HEAD_DIM)

    q_abs = tl.load(q_abs_ptr + (h0 + offs_m)[:, None] * KV_LORA_RANK + offs_c[None, :])
    q_rope = tl.load(q_rope_ptr + (h0 + offs_m)[:, None] * QK_ROPE_HEAD_DIM + offs_r[None, :])

    running_max = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, KV_LORA_RANK], dtype=tl.float32)

    for j0 in range(j_lo, j_hi, BLOCK_KV):
        offs_j = j0 + tl.arange(0, BLOCK_KV)
        mask_j = offs_j < j_hi

        # 从 Top-K 下标里取 逻辑 token 号
        sel = tl.load(idx_ptr + offs_j, mask=mask_j, other=0)

        if PAGED:
            page = sel // BLOCK_N
            slot = sel % BLOCK_N
            phys = tl.load(block_table_ptr + page, mask=mask_j, other=0)
            row = phys * BLOCK_N + slot
        else:
            row = sel

        kv_blk = tl.load(kv_ptr + row[:, None] * KV_DIM + offs_c[None, :], mask=mask_j[:, None], other=0.0)
        krope_blk = tl.load(kv_ptr + row[:, None] * KV_DIM + (KV_LORA_RANK + offs_r)[None, :], mask=mask_j[:, None], other=0.0)

        scores = tl.dot(q_abs, tl.trans(kv_blk)) + tl.dot(q_rope, tl.trans(krope_blk))
        scores *= scale
        scores = tl.where(mask_j[None, :], scores, -float("inf"))

        m_new = tl.maximum(running_max, tl.max(scores, 1))
        alpha = tl.exp(running_max - m_new)
        probs = tl.exp(scores - m_new[:, None])
        running_sum = running_sum * alpha + tl.sum(probs, 1)
        acc = acc * alpha[:, None] + tl.dot(probs.to(tl.float16), kv_blk)
        running_max = m_new

    tl.store(partial_o_ptr + (h0 + offs_m)[:, None] * NUM_SPLITS * KV_LORA_RANK + split_id * KV_LORA_RANK + offs_c[None, :], acc)
    tl.store(partial_m_ptr + (h0 + offs_m) * NUM_SPLITS + split_id, running_max)
    tl.store(partial_l_ptr + (h0 + offs_m) * NUM_SPLITS + split_id, running_sum)


# ---------------------------------------------------------------- 实测带宽（ncu）
NCU = "/usr/local/cuda/bin/ncu"
_UNIT = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}   # ncu 的时间默认是 ns


def run_ncu_once(S_kv=4096, k=TOP_K, num_splits=6, nstages=1, paged=True):
    """给 ncu 子进程用：直接跑一遍 run()，ncu 只采第 1 次 mla_sparse_kernel"""
    run(S_kv=S_kv, k=k, num_splits=num_splits, nstages=nstages, paged=paged)


def measure_ncu(S_kv=4096, k=TOP_K, num_splits=6, nstages=1, paged=True,
                kernel="mla_sparse_kernel"):
    """跑一次 ncu，返回 (dram_bytes, duration_us)；两者来自同一次 launch。"""
    import csv
    import io
    import subprocess
    import sys

    import pathlib
    code = (f"import {pathlib.Path(__file__).stem} as m; "
            f"m.run_ncu_once({S_kv}, {k}, {num_splits}, {nstages}, {paged})")
    out = subprocess.run(
        [NCU, "--csv", "--target-processes", "all", "-k", kernel, "--launch-count", "1",
         "--metrics", "dram__bytes_read.sum,gpu__time_duration.sum", sys.executable, "-c", code],
        capture_output=True, text=True, check=True).stdout

    MET = ("dram__bytes_read.sum", "gpu__time_duration.sum")
    got = {r[-3]: r for r in csv.reader(io.StringIO(out)) if len(r) >= 3 and r[-3] in MET}
    return (float(got[MET[0]][-1].replace(",", "")),
            float(got[MET[1]][-1].replace(",", "")) * _UNIT[got[MET[1]][-2]])


# ---------------------------------------------------------------- 驱动
def run(S_kv=4096, k=TOP_K, block_kv=32, num_splits=6, nstages=1, paged=True, seed=0, case=None, num_warps=4):
    if case is None:
        case = build_case(S_kv, block_n=16, shuffle=True, seed=seed)
    dev = "cuda"
    q_abs = case["q_nope_absorbed"].to(dev)
    q_rope = case["q_rope"].to(dev)
    scale = case["scale"]
    num_heads = case["num_heads"]

    # 用一个"确定会选中一部分"的下标集合：取分数最高的 k 个（等价于 K2 的输出）
    kv_full = case["kv_cache"].to(dev)
    dense_scores = (q_abs.float() @ kv_full[:, :KV_LORA_RANK].float().T
                    + q_rope.float() @ kv_full[:, KV_LORA_RANK:].float().T)
    sel = torch.topk(dense_scores.mean(0), k).indices.to(torch.int32)
    sel = sel.sort().values.contiguous()          # 排序只是为了访存好看，不影响正确性

    ref = ref_sparse(q_abs, q_rope, kv_full, sel.long(), scale)

    if paged:
        kv = case["pages"].to(dev).view(-1, KV_DIM)
        table = case["block_table"].to(dev)
        block_n = case["block_n"]
    else:
        kv = kv_full
        table = torch.zeros(1, dtype=torch.int32, device=dev)
        block_n = 16

    m = num_heads * num_splits
    part_o = torch.empty(num_heads, num_splits, KV_LORA_RANK, device=dev, dtype=torch.float32)
    part_m = torch.empty(num_heads, num_splits, device=dev, dtype=torch.float32)
    part_l = torch.empty(num_heads, num_splits, device=dev, dtype=torch.float32)
    out = torch.empty(num_heads, KV_LORA_RANK, device=dev, dtype=torch.float16)

    grid = (triton.cdiv(num_heads, BLOCK_M), num_splits)
    pads = triton.next_power_of_2(num_splits)

    def launch():
        mla_sparse_kernel[grid](
            kv, table, sel, q_abs, q_rope, part_o, part_m, part_l,
            k, S_kv, scale, block_kv,
            KV_LORA_RANK, QK_ROPE_HEAD_DIM, KV_DIM, num_splits, BLOCK_M,
            paged, block_n, nstages,
            num_warps=num_warps,
        )
        mla_combine_kernel[(num_heads,)](part_o, part_m, part_l, out,
                                         KV_LORA_RANK, num_splits, pads)

    launch()
    torch.cuda.synchronize()

    got = out.float()
    diff = (got - ref).abs()
    rel = (diff.norm() / ref.norm()).item()

    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    ts = []
    for _ in range(30):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); launch(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    ms = ts[len(ts) // 2]

    ok = rel < 3e-3
    print(f"S_kv={S_kv:>7} 选{k:>5}  {ms*1e3:7.1f} us  "
          f"max|diff|={diff.max().item():.3e}  rel={rel:.3e}  {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import sys

    print(torch.cuda.get_device_name(0))
    print(f"稀疏 MLA：只读 {TOP_K} 行 × {KV_DIM} 维 fp16 = {TOP_K*KV_DIM*2/1e6:.2f} MB（与 S_kv 无关）")
    if "--ncu" in sys.argv:
        # 上限 32768：WSL 只有 5 GB 主机内存，build_case(65536) 会被 OOM killer 杀掉
        print(f"{'S_kv':>7} {'dram_MB':>9} {'dur_us':>9} {'GB/s':>7} {'%of221':>7}")
        for s_kv in (4096, 16384, 32768):
            b, us = measure_ncu(s_kv)
            gbps = b / (us * 1e-6) / 1e9
            print(f"{s_kv:>7} {b / 2 ** 20:>9.2f} {us:>9.1f} {gbps:>7.1f} "
                  f"{gbps / PEAK_GBS * 100:>6.1f}%")
    else:
        oks = [run(S_kv=s) for s in (4096, 16384, 32768)]
        print("结论：", "全部 PASS" if all(oks) else "有 FAIL")
