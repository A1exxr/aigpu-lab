#!/usr/bin/env python3
""" w14-b — MLA decode（吸收形态）+ 分页 KV；只动 地址怎么算 这一处

w14-a（连续 KV）cache 是 [S_kv, 576] 的连续张量，一行一个 token
这要求每个请求的 KV cache 必须是一整块连续内存，但真实推理服务里：
    多个请求的序列长度不同，预先分配固定大小的连续块会浪费
    序列生成过程中不断变长，连续块可能要反复 realloc / 搬移
    显存碎片化，大块连续内存难找

    kv_blk    = tl.load(kv_cache_ptr + offs_kv[:, None] * stride_row + offs_c[None, :])
    krope_blk = tl.load(k_rope_ptr    + offs_kv[:, None] * stride_krope + offs_r[None, :])


w14-b 把 cache 切成固定大小的页（page），每页存 BLOCK_N 个 token 的 KV
    分页 KV，cache 存成 [num_pages, BLOCK_N, 576]
    page = offs_kv // BLOCK_N                       # 这条 key 落在第几个逻辑页
    off  = offs_kv %  BLOCK_N                       # 页内第几行
    phys = tl.load(block_table_ptr + page, ...)     # 逻辑页 → 物理页
    row  = phys * BLOCK_N + off                     # 物理行号
    kv_blk    = tl.load(kv_cache_ptr + row[:, None] * KV_DIM + offs_c[None, :])

softmax / dot / split-KV / combine 不变 —— 分页只影响“从哪读”，不影响“算什么”
"""
import math

import torch
import triton
import triton.language as tl

from mla_oracle import build_weights

# 真实尺寸（DeepSeek-V2）
HIDDEN = 5120
NUM_HEADS = 128
Q_LORA_RANK = 1536
KV_LORA_RANK = 512        # d_c
QK_ROPE_HEAD_DIM = 64     # d_h^R
QK_NOPE_HEAD_DIM = 128    # d_h
V_HEAD_DIM = 128          # d_v
KV_DIM = KV_LORA_RANK + QK_ROPE_HEAD_DIM          # 576，cache 一行
PEAK_GBS = 221.4
BLOCK_M = 32


# ---------------------------------------------------------------- 尺子
def _rmsnorm(x, gamma, eps=1e-6):
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma


def _rope(x, positions, base=10000.0):
    """interleaved（相邻两两配对）的 RoPE"""
    dim = x.shape[-1]
    half = dim // 2
    inv_freq = base ** (-torch.arange(0, half, dtype=torch.float64) / half)
    ang = positions.reshape(-1, 1).to(torch.float64) * inv_freq.reshape(1, -1)
    cos, sin = ang.cos(), ang.sin()
    x_even, x_odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def ref_decode(q_nope_absorbed, q_rope, kv_latent, k_rope, w_vc, o_proj, scale):
    scores = q_nope_absorbed @ kv_latent.T + q_rope @ k_rope.T
    probs = torch.softmax(scores * scale, dim=-1)
    latent_out = probs @ kv_latent
    v = torch.einsum("hk,hkd->hd", latent_out, w_vc)
    return v.reshape(-1) @ o_proj.T


def build_case(S_kv, block_n=16, shuffle=True, seed=0):
    """
        和 w14 的 build_case 同一条链路，多出三件事：
        把连续 cache 打散成页 ——> 造 block_table ——> 造 乱序 页表
    """
    num_heads, hidden, q_lora = NUM_HEADS, HIDDEN, Q_LORA_RANK
    raw = build_weights(num_heads, QK_NOPE_HEAD_DIM, KV_LORA_RANK, QK_ROPE_HEAD_DIM,
                        hidden, seed=seed, q_lora=q_lora)
    g = torch.Generator().manual_seed(seed + 1)

    kv_a_proj_with_mqa = torch.cat([raw["W_DKV"], raw["W_KR"]], dim=0)   # [576, hidden]
    q_b_proj = torch.cat([raw["W_UQ"], raw["W_QR"]], dim=0)              # [H*192, q_lora]
    q_a_proj = raw["W_DQ"]
    o_proj = raw["W_O"]
    kv_b_proj = torch.cat([raw["W_UK"], raw["W_UV"]], dim=0)             # [H*256, 512]

    gamma_kv = torch.rand(KV_LORA_RANK, generator=g, dtype=torch.float64) * 0.2 + 0.9
    gamma_q = torch.rand(q_lora, generator=g, dtype=torch.float64) * 0.2 + 0.9

    kv_b = kv_b_proj.view(num_heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)
    w_kc = kv_b[:, :QK_NOPE_HEAD_DIM, :].transpose(1, 2)                 # [H, 512, 128]
    w_vc = kv_b[:, QK_NOPE_HEAD_DIM:, :].transpose(1, 2)                 # [H, 512, 128]

    h_all = torch.randn(S_kv + 1, hidden, generator=g, dtype=torch.float64) * 0.5
    h_past, h_q = h_all[:S_kv], h_all[S_kv:]

    kv_a_out = h_past @ kv_a_proj_with_mqa.T                             # [S_kv, 576]
    compressed_kv, k_pe = torch.split(kv_a_out, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)
    kv_latent = _rmsnorm(compressed_kv, gamma_kv)                        # [S_kv, 512]
    k_rope = _rope(k_pe, torch.arange(S_kv))                             # [S_kv, 64]
    kv_cache = torch.cat([kv_latent, k_rope], dim=1)                     # [S_kv, 576] 逻辑顺序

    c_q = _rmsnorm(h_q @ q_a_proj.T, gamma_q)
    q_out = (c_q @ q_b_proj.T).view(num_heads, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    q_nope, q_pe = torch.split(q_out, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)
    q_rope = _rope(q_pe, torch.tensor([S_kv]))
    q_nope_absorbed = torch.einsum("hd,hkd->hk", q_nope, w_kc)           # [H, 512]

    scale = 1.0 / math.sqrt(QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    ref = ref_decode(q_nope_absorbed, q_rope, kv_latent, k_rope, w_vc, o_proj, scale)


    # ---------------- 分页：逻辑页号 与 物理页表 ----------------
    # 逻辑行 i 属于第 i // block_n 页、页内第 i % block_n 槽
    n_pages = (S_kv + block_n - 1) // block_n                       # S_kv 个历史 token 需要多少页
    idx = torch.arange(S_kv)                                        # 逻辑行号 0 1 ... S_kv-1 ———— 就是token号
    logical_page = idx // block_n                                   # 第几个逻辑页
    slot = idx % block_n                                            # 页内第几个槽

    # 恒等页表：物理页号 == 逻辑页号 ———— 分页布局但页表不打乱的对照组
    table_identity = torch.arange(n_pages, dtype=torch.int32)      
    # 乱序页表：物理页号打乱（要保证是 0..n_pages-1 的一个排列）
    if shuffle:
        # torch.randperm(n)，生成 0 到 n-1 的一个随机排列，返回一个长度为 n 的一维张量
        # 这里就是生成一个 模拟页表，里面放的就是 打乱的物理页号
        # 比如 [3, 0, 5, 1, ...] 逻辑页 0 放物理页 perm[0]，逻辑页 1 放物理页 perm[1]，
        perm = torch.randperm(n_pages, generator=g).to(torch.int32)     
    else:
        perm = table_identity.clone()

    kv_half = kv_cache.half()       # build_case算出来的是fp64的，转成fp16版本 —— [S_kv, 576]，fp16
    # pages 是分页后的 KV 数据本体 ———— 物理页存储的数据 ———— 不是页表，页表是 block_table = perm  形状是 [n_pages]
    pages = torch.zeros(n_pages, block_n, KV_DIM, dtype=torch.float16)   # [npages, block_n, 576] [物理页的数量, 页大小, 每个token维度]  
    # perm[logical_page]:把逻辑页号翻译成物理页号
    # 这是 Pytorch 的高级索引赋值，用两个 [512] 的整数数组去索引 pages 的前两维，得到一个 [512, 576] 的“视图”
    # 赋值就是把这 512 行数据散射（scatter）到 pages 的对应位置  ————> pages[idx1, idx2] = value
    pages[perm[logical_page], slot] = kv_half                            # 按乱序把数据存进去


    # 物理布局和逻辑顺序完全一致
    pages_id = torch.zeros(n_pages, block_n, KV_DIM, dtype=torch.float16)
    pages_id[table_identity[logical_page], slot] = kv_half

    return dict(
        kv_cache=kv_half.contiguous(),                                  # [S_kv, 576] 连续版
        k_rope=k_rope.half().contiguous(),                              # [S_kv, 64]
        pages=pages.contiguous(),                                       # [n_pages, block_n, 576] 乱序
        pages_id=pages_id.contiguous(),                                 # [n_pages, block_n, 576] 恒等
        block_table=perm.contiguous(),                                  # 乱序表
        block_table_id=table_identity.contiguous(),                     # 恒等表
        block_n=block_n,
        q_nope_absorbed=q_nope_absorbed.half().contiguous(),
        q_rope=q_rope.half().contiguous(),
        w_vc=w_vc.half().contiguous(),
        o_proj=o_proj.half().contiguous(),
        ref=ref, scale=scale, S_kv=S_kv, num_heads=num_heads, hidden=hidden,
    )


# ---------------------------------------------------------------- kernel
@triton.jit
def mla_decode_kernel(
    kv_cache_ptr, k_rope_ptr, block_table_ptr,
    q_abs_ptr, q_rope_ptr,
    partial_o_ptr, partial_m_ptr, partial_l_ptr,
    stride_kv, stride_krope,
    s_kv, scale,
    BLOCK_KV: tl.constexpr,
    KV_LORA_RANK: tl.constexpr, QK_ROPE_HEAD_DIM: tl.constexpr, KV_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr,
    PAGED: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)                    # grid(4,6)
    split_id = tl.program_id(1)
    h0 = pid_m * BLOCK_M

    per_split = tl.cdiv(s_kv, NUM_SPLITS)
    kv_lo = split_id * per_split
    kv_hi = tl.minimum(kv_lo + per_split, s_kv)

    offs_m = tl.arange(0, BLOCK_M)
    offs_c = tl.arange(0, KV_LORA_RANK)
    offs_r = tl.arange(0, QK_ROPE_HEAD_DIM)

    q_abs = tl.load(q_abs_ptr + (h0 + offs_m)[:, None] * KV_LORA_RANK + offs_c[None, :])
    q_rope = tl.load(q_rope_ptr + (h0 + offs_m)[:, None] * QK_ROPE_HEAD_DIM + offs_r[None, :])

    running_max = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, KV_LORA_RANK], dtype=tl.float32)

    for kv_start in range(kv_lo, kv_hi, BLOCK_KV):
        offs_kv = kv_start + tl.arange(0, BLOCK_KV)
        kv_mask = offs_kv < kv_hi

        if PAGED:
            # ---- 分页：逻辑序号 → 物理行号 ----
            # 这里 offs_kv 就是 逻辑行号/token号
            page = offs_kv // BLOCK_N                                       # 这条 key 落在第几个逻辑页；  page 形状是 [BLOCK_KV]，每个 token 的逻辑页号
            slot = offs_kv % BLOCK_N                

            # 这里 block_table 是运行时才确定的数据，不是编译期常量，所以要load读进来
            # block_table = perm，  形状 [n_pages]，里面只有物理页号
            phys = tl.load(block_table_ptr + page, mask=kv_mask, other=0)   # 逻辑页 → 物理页        [BLOCK_KV]，每个 token 的物理页号
            row = phys * BLOCK_N + slot                                     # 物理行号  [物理页号*BLOCK_N, 576]
            
            kv_blk = tl.load(kv_cache_ptr + row[:, None] * KV_DIM + offs_c[None, :], mask=kv_mask[:, None], other=0.0)
            # k_rope 就在同一行的后 64 列，不再单独一个张量
            krope_blk = tl.load(kv_cache_ptr + row[:, None] * KV_DIM + (KV_LORA_RANK + offs_r)[None, :], mask=kv_mask[:, None], other=0.0)
        else:
            kv_blk = tl.load(kv_cache_ptr + offs_kv[:, None] * stride_kv + offs_c[None, :], mask=kv_mask[:, None], other=0.0)
            krope_blk = tl.load(k_rope_ptr + offs_kv[:, None] * stride_krope + offs_r[None, :], mask=kv_mask[:, None], other=0.0)

        scores = tl.dot(q_abs, tl.trans(kv_blk))
        scores += tl.dot(q_rope, tl.trans(krope_blk))
        scores *= scale
        scores = tl.where(kv_mask[None, :], scores, -float("inf"))

        m_new = tl.maximum(running_max, tl.max(scores, 1))
        alpha = tl.exp(running_max - m_new)
        probs = tl.exp(scores - m_new[:, None])
        running_sum = running_sum * alpha + tl.sum(probs, 1)
        acc = acc * alpha[:, None] + tl.dot(probs.to(tl.float16), kv_blk)
        running_max = m_new

    tl.store(partial_o_ptr + (h0 + offs_m)[:, None] * NUM_SPLITS * KV_LORA_RANK
             + split_id * KV_LORA_RANK + offs_c[None, :], acc)
    tl.store(partial_m_ptr + (h0 + offs_m) * NUM_SPLITS + split_id, running_max)
    tl.store(partial_l_ptr + (h0 + offs_m) * NUM_SPLITS + split_id, running_sum)


@triton.jit
def mla_combine_kernel(partial_o_ptr, partial_m_ptr, partial_l_ptr, latent_out_ptr,
                       KV_LORA_RANK: tl.constexpr, NUM_SPLITS: tl.constexpr,
                       SPLITS_PAD: tl.constexpr):
    head_id = tl.program_id(0)
    offs_c = tl.arange(0, KV_LORA_RANK)
    offs_s = tl.arange(0, SPLITS_PAD)
    s_mask = offs_s < NUM_SPLITS

    base = head_id * NUM_SPLITS
    part_m = tl.load(partial_m_ptr + base + offs_s, mask=s_mask, other=-float("inf"))
    part_l = tl.load(partial_l_ptr + base + offs_s, mask=s_mask, other=0.0)
    part_o = tl.load(partial_o_ptr + base * KV_LORA_RANK
                     + offs_s[:, None] * KV_LORA_RANK + offs_c[None, :],
                     mask=s_mask[:, None], other=0.0)

    m_all = tl.max(part_m, 0)
    weight = tl.exp(part_m - m_all)
    l_all = tl.sum(weight * part_l, 0)
    merged = tl.sum(weight[:, None] * part_o, 0) / l_all
    tl.store(latent_out_ptr + head_id * KV_LORA_RANK + offs_c, merged.to(tl.float16))


# ---------------------------------------------------------------- 驱动
# ---------------------------------------------------------------- 性能测试脚手架
PEAK_GBS = 221.4          # 4060 实测峰值；标称 272、ncu 口径 262，一律用 221.4
_L2 = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")


def bench(fn, rounds=5, iters=1, flush=True, warmup=5):
    """返回 (median_ms, min_ms, max_ms)。
       flush=True,  iters=1  -> 冷态：每轮先冲 L2，和 ncu 的 dram 口径可比
       flush=False, iters=50 -> 热态：L2 全命中，看 launch + 计算 + 依赖链
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        if flush:
            _L2.zero_()                       # 在计时窗口之外
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / iters)
    ts.sort()
    return ts[len(ts) // 2], ts[0], ts[-1]


# num_splits=6：24 CTA = 24 SM 整数波；加到 8 / 12 只会多出半波
def run(case, paged=True, table_key="block_table", pages_key="pages",
        block_kv=32, num_splits=6, return_once=False):
    dev = "cuda"
    q_abs = case["q_nope_absorbed"].to(dev)
    q_rope = case["q_rope"].to(dev)
    num_heads, s_kv = case["num_heads"], case["S_kv"]

    if paged:
        '''
            kernel 拿到的 kv_cache_ptr 是一个一维指针，只能按第几行、第几列来访问
            [n_pages, BLOCK_N, 576] 是三维的，triton里没有三维数组的概念 
            kernel 里没法直接写 pages[phys][slot][c]
            所以把 kv 拍平成 [n_pages * BLOCK_N, 576]
            二维索引 [row, c] 就是线性地址 row * 576 + c，kernel 可以直接算

            不拍平也可以做，就把三维索引展开：
                addr = phys * (BLOCK_N * KV_DIM) + slot * KV_DIM + c

            但正常做法，就是这样拍平成二维或一维
        '''     
        kv = case[pages_key].to(dev).view(-1, KV_DIM)     # 拍平成 [n_pages*BLOCK_N, 576]
        krope = case["k_rope"].to(dev)                    # 占位，PAGED 分支不用
        table = case[table_key].to(dev)
        stride_row, stride_krope = KV_DIM, QK_ROPE_HEAD_DIM
    else:
        kv = case["kv_cache"].to(dev)
        krope = case["k_rope"].to(dev)
        table = case["block_table_id"].to(dev)            # 占位，非 PAGED 分支不用
        stride_row, stride_krope = case["kv_cache"].stride(0), case["k_rope"].stride(0)

    partial_o = torch.empty(num_heads, num_splits, KV_LORA_RANK, device=dev, dtype=torch.float32)
    partial_m = torch.full((num_heads, num_splits), -float("inf"), device=dev)
    partial_l = torch.zeros(num_heads, num_splits, device=dev)
    latent_out = torch.empty(num_heads, KV_LORA_RANK, device=dev, dtype=torch.float16)
    grid = (num_heads // BLOCK_M, num_splits)

    def once():
        mla_decode_kernel[grid](
            kv, krope, table, q_abs, q_rope,
            partial_o, partial_m, partial_l,
            stride_row, stride_krope,
            s_kv, case["scale"],
            BLOCK_KV=block_kv, num_warps=8, num_stages=2,
            KV_LORA_RANK=KV_LORA_RANK, QK_ROPE_HEAD_DIM=QK_ROPE_HEAD_DIM,
            KV_DIM=KV_DIM, NUM_SPLITS=num_splits, BLOCK_M=BLOCK_M,
            PAGED=paged, BLOCK_N=case["block_n"],
        )
        mla_combine_kernel[(num_heads,)](
            partial_o, partial_m, partial_l, latent_out,
            KV_LORA_RANK=KV_LORA_RANK, NUM_SPLITS=num_splits,
            SPLITS_PAD=triton.next_power_of_2(num_splits),
        )

    once()
    torch.cuda.synchronize()
    latent = latent_out.clone()

    if return_once:
        return latent, once

    med, _, _ = bench(once)
    return latent, med


def epilogue(latent, case):
    dev = "cuda"
    v = torch.einsum("hk,hkd->hd", latent.float(), case["w_vc"].to(dev).float())
    return (v.reshape(-1) @ case["o_proj"].to(dev).float().T).cpu().double()


# ---------------------------------------------------------------- 实测带宽（ncu）
NCU = "/usr/local/cuda/bin/ncu"
_UNIT = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}   # ncu 的时间默认是 ns


def measure_ncu(s_kv, paged, ns, kernel="mla_decode_kernel"):
    """跑一次 ncu，返回 (dram_bytes, duration_us)；两者必须来自同一次 launch。"""
    import csv
    import io
    import subprocess
    import sys

    code = (f"import torch, w14_mla_paged as m; c = m.build_case({s_kv}, block_n=16, shuffle=True); "
            f"_, once = m.run(c, paged={paged}, num_splits={ns}, return_once=True); "
            "once(); torch.cuda.synchronize()")
    out = subprocess.run(
        [NCU, "--csv", "--target-processes", "all", "-k", kernel, "--launch-count", "1",
         "--metrics", "dram__bytes_read.sum,gpu__time_duration.sum", sys.executable, "-c", code],
        capture_output=True, text=True, check=True).stdout

    MET = ("dram__bytes_read.sum", "gpu__time_duration.sum")
    got = {r[-3]: r for r in csv.reader(io.StringIO(out)) if len(r) >= 3 and r[-3] in MET}
    return (float(got[MET[0]][-1].replace(",", "")),
            float(got[MET[1]][-1].replace(",", "")) * _UNIT[got[MET[1]][-2]])


def main():
    import sys

    torch.manual_seed(0)
    print(torch.cuda.get_device_name(0))

    if "--ncu" in sys.argv:
        # S 上限 32768：KV 37.7 MB 已超 L2(24 MB)，DRAM 会被真读。
        # 65536 会让 build_case 在 CPU 侧同时持三份 75 MB 张量，WSL 5 GB 主机内存
        # 直接 OOM killer（rc=9），与 GPU 无关。
        cases = [(512, True, 6), (4096, True, 6), (16384, True, 6), (32768, True, 6)]
        print(f"{'S_kv':>7} {'paged':>5} {'splits':>6} {'dram_MB':>9} {'dur_us':>9} "
              f"{'GB/s':>7} {'%of221':>7}")
        rows = []
        for s_kv, paged, ns in cases:
            b, us = measure_ncu(s_kv, paged, ns)
            gbps = b / (us * 1e-6) / 1e9
            rows.append(dict(S=s_kv, paged=int(paged), splits=ns, dram_mb=round(b / 2 ** 20, 2),
                             dur_us=round(us, 1), gbps=round(gbps, 1),
                             pct_of_peak=round(gbps / PEAK_GBS * 100, 1)))
            r = rows[-1]
            print(f"{s_kv:>7} {int(paged):>5} {ns:>6} {r['dram_mb']:>9} "
                  f"{r['dur_us']:>9} {r['gbps']:>7} {r['pct_of_peak']:>6}%")
        write_csv("results/mla_perf_ncu.csv", rows)
        return

    # 不带 --ncu：只报正确性与延迟，带宽必须走 --ncu（名义带宽会骗人）
    print(f"DeepSeek-V2 hidden={HIDDEN} heads={NUM_HEADS} q_lora={Q_LORA_RANK} "
          f"BLOCK_N=16 BLOCK_M={BLOCK_M} BLOCK_KV=32")
    print(f"{'S_kv':>6} {'paged':>5} {'splits':>6} {'cold_us':>9} {'hot_us':>8} {'rel':>9}")
    rows = []
    for s_kv in (512, 1024, 2048, 4096, 8192, 16384):
        case = build_case(s_kv, block_n=16, shuffle=True)
        ref = case["ref"].flatten()
        for paged in (False, True):
            for ns in (4, 6, 8):
                latent, once = run(case, paged=paged, num_splits=ns, return_once=True)
                rel = ((epilogue(latent, case) - ref).abs().max() / ref.abs().max()).item()
                cold, _, _ = bench(once, rounds=5, iters=1, flush=True)
                hot, _, _ = bench(once, rounds=5, iters=50, flush=False)
                rows.append(dict(S=s_kv, paged=int(paged), splits=ns,
                                 cold_us=round(cold * 1000, 1), hot_us=round(hot * 1000, 2),
                                 rel=f"{rel:.1e}"))
                r = rows[-1]
                print(f"{s_kv:>6} {int(paged):>5} {ns:>6} {r['cold_us']:>9} "
                      f"{r['hot_us']:>8} {r['rel']:>9}")
    write_csv("results/mla_perf_latency.csv", rows)


def write_csv(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
