#!/usr/bin/env python3
"""w14-b — MLA decode（吸收形态）+ 分页 KV；只动 地址怎么算 这一处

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
    row  = phys * BLOCK_N + off                      # 物理行号
    kv_blk    = tl.load(kv_cache_ptr + row[:, None] * KV_DIM + offs_c[None, :])

softmax / dot / split-KV / combine 不变 —— 分页只影响“从哪读”，不影响“算什么”

三个验收：
    [1] 恒等页表：分页 kernel 的输出 vs 连续 kernel 的输出，要求 torch.equal 逐位相同
    [2] 乱序页表：分页 kernel 的输出 vs fp64 参考，要求 rel < 3e-3
    [3] 计时：分页 vs 连续，差值就是 跨页的代价

跑法（WSL）：
    /home/alex/miniconda3/envs/triton/bin/python kernels/w14_mla_paged.py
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
    """和 w14 的 build_case 同一条链路，多出三件事：
       ① 把连续 cache 打散成页 ② 造 block_table ③ 造「乱序」页表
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
        # 0 到 npages-1 的随机排列
        # 比如 [3, 0, 5, 1, ...] 逻辑页 0 放物理页 perm[0]，逻辑页 1 放物理页 perm[1]，
        perm = torch.randperm(n_pages, generator=g).to(torch.int32)     
    else:
        perm = table_identity.clone()

    kv_half = kv_cache.half()       # build_case算出来的是fp64的，转成fp16版本 —— [S_kv, 576]，fp16
    # pages 是分页后的 KV 数据本体 ———— 物理页存储的数据 ———— 不是页表，页表是 block_table = perm  形状是 [n_pages]
    pages = torch.zeros(n_pages, block_n, KV_DIM, dtype=torch.float16)   # [npages, block_n, 576]
    # perm[logical_page]:把逻辑页号翻译成物理页号
    pages[perm[logical_page], slot] = kv_half                            # 按乱序把数据存进去


    # 恒等页表版本（同样是分页布局，只是表是身份映射）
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
            page = offs_kv // BLOCK_N                                       # 这条 key 落在第几个逻辑页
            slot = offs_kv % BLOCK_N                
            phys = tl.load(block_table_ptr + page, mask=kv_mask, other=0)   # 逻辑页 → 物理页
            row = phys * BLOCK_N + slot                                     # 物理行号
            kv_blk = tl.load(kv_cache_ptr + row[:, None] * KV_DIM + offs_c[None, :],
                             mask=kv_mask[:, None], other=0.0)
            # k_rope 就在同一行的后 64 列，不再单独一个张量
            krope_blk = tl.load(kv_cache_ptr + row[:, None] * KV_DIM
                                + (KV_LORA_RANK + offs_r)[None, :],
                                mask=kv_mask[:, None], other=0.0)
        else:
            # ---- 连续：原来的写法 ----
            kv_blk = tl.load(kv_cache_ptr + offs_kv[:, None] * stride_kv + offs_c[None, :],
                             mask=kv_mask[:, None], other=0.0)
            krope_blk = tl.load(k_rope_ptr + offs_kv[:, None] * stride_krope + offs_r[None, :],
                                mask=kv_mask[:, None], other=0.0)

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
def run(case, paged=True, table_key="block_table", pages_key="pages",
        block_kv=32, num_splits=None):
    dev = "cuda"
    q_abs = case["q_nope_absorbed"].to(dev)
    q_rope = case["q_rope"].to(dev)
    num_heads, s_kv = case["num_heads"], case["S_kv"]
    if num_splits is None:
        num_splits = 6                      # 24 CTA = 24 SM 整数波；加到 8 / 12 只会多出半波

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

    def bench():
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(50):
            once()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / 50

    for _ in range(10):
        bench()
    ts = sorted(bench() for _ in range(5))
    return latent, ts[len(ts) // 2]


def epilogue(latent, case):
    dev = "cuda"
    v = torch.einsum("hk,hkd->hd", latent.float(), case["w_vc"].to(dev).float())
    return (v.reshape(-1) @ case["o_proj"].to(dev).float().T).cpu().double()


def main():
    torch.manual_seed(0)
    assert torch.cuda.is_available(), "需要 GPU"
    print(torch.cuda.get_device_name(0))
    print(f"DeepSeek-V2  hidden={HIDDEN}  heads={NUM_HEADS}  q_lora={Q_LORA_RANK}  "
          f"BLOCK_N=16  BLOCK_M={BLOCK_M}  BLOCK_KV=32  NUM_SPLITS=6")

    for s_kv in (512, 1024, 4096):
        case = build_case(s_kv, block_n=16, shuffle=True)
        ref = case["ref"].flatten()

        # 连续版（对照组）
        latent_c, t_c = run(case, paged=False)
        out_c = epilogue(latent_c, case)
        rel_c = (out_c - ref).abs().max().item() / ref.abs().max().item()

        # 分页 + 恒等页表
        latent_i, _ = run(case, paged=True, table_key="block_table_id", pages_key="pages_id")
        same = torch.equal(latent_i, latent_c)

        # 分页 + 乱序页表
        latent_p, t_p = run(case, paged=True, table_key="block_table", pages_key="pages")
        out_p = epilogue(latent_p, case)
        rel_p = (out_p - ref).abs().max().item() / ref.abs().max().item()

        n_groups = NUM_HEADS // BLOCK_M
        nbytes = (n_groups * s_kv * KV_DIM * 2
                  + NUM_HEADS * (KV_LORA_RANK + QK_ROPE_HEAD_DIM) * 2
                  + case["hidden"] * 2)

        print(f"\nS_kv={s_kv:5d}")
        print(f"  [1] 恒等页表 vs 连续      latent_out 逐位相同 = {same}")
        print(f"  [2] 乱序页表 vs fp64 参考 rel = {rel_p:.1e}   (连续版 rel = {rel_c:.1e})")
        print(f"  [3] 连续 {t_c*1000:7.1f} us | 分页 {t_p*1000:7.1f} us   "
              f"跨页代价 {(t_p/t_c-1)*100:+5.1f}%")
        print(f"      分页带宽 {nbytes/(t_p*1e-3)/1e9:6.1f} GB/s "
              f"({nbytes/(t_p*1e-3)/1e9/PEAK_GBS*100:5.1f}% of {PEAK_GBS})")


if __name__ == "__main__":
    main()
