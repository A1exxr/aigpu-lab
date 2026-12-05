#!/usr/bin/env python3
"""w14-a — MLA decode（吸收形态）Triton 骨架，命名对齐 DeepSeek 官方实现

本文件只做三件事：
  1) 造尺子：ref_decode() 用 torch 算同一件事（fp64），是唯一判据来源
  2) 骨架：mla_decode_kernel / mla_combine_kernel 的 grid、参数、split-KV 框架齐全
  3) 计分板：ms / 有效带宽 / 占实测带宽百分比 / max|diff|

命名对照（论文符号 ↔ 官方命名 ↔ 本文件变量）
    论文                     官方（DeepSeek-V2 inference / HF）       本文件
    d_c                      kv_lora_rank = 512                      kv_lora_rank
    d_h^R                    qk_rope_head_dim = 64                   qk_rope_head_dim
    d_h                      qk_nope_head_dim = 128                  qk_nope_head_dim
    d_v                      v_head_dim = 128                        v_head_dim
    c^KV（576 维那行）       kv_a_proj_with_mqa 的输出                kv_cache[:, :]
      ├─ 前 512              kv_lora_rank 部分                        kv_cache[:, :512]
      └─ 后 64               k_rope（写入时已旋转）                    kv_cache[:, 512:]
    W^DKV                    kv_a_proj_with_mqa.weight               kv_a_proj_with_mqa
    W^UK / W^UV              kv_b_proj.weight 切出来的 w_kc / w_vc   w_kc / w_vc
    W^DQ / W^UQ              q_a_proj / q_b_proj                     q_a_proj / q_b_proj
    W^O                      o_proj.weight                           o_proj
    q~ = W^UK^T (W^UQ c^Q)   解码时 q_nope @ w_kc                      q_nope_absorbed
    分母                     1/sqrt(qk_nope_head_dim + qk_rope_head_dim)   scale

形状（decode，s_q = 1）：
    kv_cache        : [S_kv, 576]  fp16     KV cache 本体（latent 512 + 已旋转 k_rope 64）
    q_nope_absorbed : [H, 512]     fp16     把 W^UK 吸收后的 query，和 latent 同维，可以直接点积
    q_rope          : [H, 64]      fp16     已旋转的 RoPE query
    out             : [hidden]     fp16

跑法（WSL）：
    /home/alex/miniconda3/envs/triton/bin/python kernels/w14_mla_decode.py
"""
import math
import sys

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
PEAK_GBS = 221.4          # 4060 实测带宽天花板
BLOCK_M = 32              # 一个 program 管 32 个 head


# ---------------------------------------------------------------- 尺子
def _rmsnorm(x, gamma, eps=1e-6):
    """ 标准 RMSNorm 
        q_a_layernorm 和 kv_a_layernorm
    """
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gamma


def _rope(x, positions, base=10000.0):
    """ interleaved(相邻两两配对) 的 RoPE，
        第 2i 和 第 2i+1 维组成一对 (x[2i], x[2i+1]) 用角度 θ_i = pos · 10000^(-2i/d) 旋转
        x: [..., dim]（dim 必须偶数）；positions: [N] 或 [1]
    """
    dim = x.shape[-1]
    half = dim // 2
    inv_freq = base ** (-torch.arange(0, half, dtype=torch.float64) / half)   #  表达式就等价于 10000^(-2i/d)； 形状 [half]
    ang = positions.reshape(-1, 1).to(torch.float64) * inv_freq.reshape(1, -1)  # [N, half]
    cos, sin = ang.cos(), ang.sin()
    x_even, x_odd = x[..., 0::2], x[..., 1::2]                # 相邻配对
    out = torch.empty_like(x)
    out[..., 0::2] = x_even * cos - x_odd * sin
    out[..., 1::2] = x_even * sin + x_odd * cos
    return out


def build_case(S_kv, seed=0):
    """全链路从 hidden_states 推出来（权重随机、输入随机），返回官方命名的张量与 fp64 参考

    严格照官方 forward 的顺序：
        h ──kv_a_proj_with_mqa──▶ [576] ──split──▶ latent(512) / k_pe(64)
        latent ──kv_a_layernorm──▶ 写进 cache（norm 必须在写之前，否则 ROI 折不进 query）
        k_pe   ──RoPE(位置 t)───▶ 写进 cache 的后 64 维
        h ──q_a_proj──▶ q_a_layernorm ──q_b_proj──▶ [H*192] ──split──▶ q_nope / q_pe
        吸收：q~ = q_nope @ w_kc
    """
    num_heads, hidden, q_lora = NUM_HEADS, HIDDEN, Q_LORA_RANK

    # build_weights返回一个字典，是oracle造出来的随机权重
    # key是论文符号，value是随机初始化但形状正确的矩阵
    # W^DKV、W^KR、W^UK、W^UV、W^DQ、W^UQ、W^QR、W^O
    raw = build_weights(num_heads, QK_NOPE_HEAD_DIM, KV_LORA_RANK, QK_ROPE_HEAD_DIM,
                        hidden, seed=seed, q_lora=q_lora)
    g = torch.Generator().manual_seed(seed + 1)

    # 官方命名：nope 与 rope 拼在同一个 Linear 里
    # 对齐 cache 的 576 维行，官方的是一个 [576, 5120] 的 Linear
    # 输入 h，输出 [b, s, 576]，前 512 是 latent、后 64 是 k_rope，在最后一维连续
    kv_a_proj_with_mqa = torch.cat([raw["W_DKV"], raw["W_KR"]], dim=0)  # [512 + 64, hidden] = [576, 5120]
    
    # 对齐 每头192维（128维的q_c，64维的q_r），因为 q 是每头独立的，输出就必须按头组织
    q_b_proj = torch.cat([raw["W_UQ"], raw["W_QR"]], dim=0)             # [H*128 + H*64, q_lora] = [H*192, 1536]
    q_a_proj = raw["W_DQ"]                                              # [q_lora_rank, hidden]
    o_proj = raw["W_O"]                                                 # [hidden, num_heads*v_head_dim]
    
    # 对齐 每头256维(128 维 K 内容 + 128 维 V)
    kv_b_proj = torch.cat([raw["W_UK"], raw["W_UV"]], dim=0)  # [H*128 + H*128, kv_lora] = [H*256, 512]

    # 两个 RMSNorm 的 gamma（真实权重里有，oracle 没建，这里固定种子随机）
    gamma_kv = torch.rand(KV_LORA_RANK, generator=g, dtype=torch.float64) * 0.2 + 0.9
    gamma_q = torch.rand(q_lora, generator=g, dtype=torch.float64) * 0.2 + 0.9


    # 权重加载时切一次（对齐官方 model.py 里的 w_kc / w_vc）
    kv_b = kv_b_proj.view(num_heads, QK_NOPE_HEAD_DIM + V_HEAD_DIM, KV_LORA_RANK)   # [H, 256, 512]
    # kv_b_proj 是按 [out, in] 存，这里要按[in, out]用； w_kc和w_vc就是w_uk和w_uv
    w_kc = kv_b[:, :QK_NOPE_HEAD_DIM, :].transpose(1, 2)                            # [H, 512, 128]
    w_vc = kv_b[:, QK_NOPE_HEAD_DIM:, :].transpose(1, 2)                            # [H, 512, 128]


    # 历史 S_kv 个 token 的 hidden + 当前这 1 个 query 的 hidden
    # hidden 是 hidden state 隐状态，是模型内部每一层输出的那个向量
    h_all = torch.randn(S_kv + 1, hidden, generator=g, dtype=torch.float64) * 0.5
    h_past, h_q = h_all[:S_kv], h_all[S_kv:]


    # ---- KV 侧：一次投出 576 维，再按 512 + 64 切 ----
    # 对历史 token 的 hidden 做下投影，直接生成 KV 的低秩表示，不是先有KV再降维，而是直接从hidden里面投影出576维，跳过完整的K/V生成，直接投影 latent
    # 因为Pytorch 的 nn.Linear权重存储格式是[out_features, in_features]，所以要转置
    kv_a_out = h_past @ kv_a_proj_with_mqa.T                 # [S_kv, hidden][hidden, 576] = [S_kv, 576];  .T是转置的意思
    # split：沿着dim=-1，最后一维，把张量切成两块，第一块512维，第二块64维
    # 前 512 维是 KV 的压缩表示（latent 的原始值，还没有归一化）；后 64 维是位置 key 的原始值（还没做 RoPE）    
    compressed_kv, k_pe = torch.split(kv_a_out, [KV_LORA_RANK, QK_ROPE_HEAD_DIM], dim=-1)

    # 对前 512 做 RMSNorm，再和后 64 的 RoPE 结果拼接
    kv_latent = _rmsnorm(compressed_kv, gamma_kv)            # [S_kv, 512] 写 cache 前先 norm
    k_rope = _rope(k_pe, torch.arange(S_kv))                 # [S_kv, 64] 位置 0..S_kv-1
    kv_cache = torch.cat([kv_latent, k_rope], dim=1)         # [S_kv, 576]  KV cache 本体


    # ---- Q 侧：一次投出 H*192，再按 128 + 64 切 ----
    '''
        整个 MLA 模型 从 embedding 之后、进入第一层 Transformer 开始，hidden 宽度就是 5120，每一层的输入输出都是 [*, 5120]
        他们词表里 toke n的形状就是[1, 5120]
        所以第一层 input_ids[1, seq_len] ————> embedding后，每个 token 的表示是 [1, 5120] ..... ————>其中 q 形状是[128, 192] 128个头，每个头 128 维 nope + 64 维 rope

        q [128, 192] 是 MLA 内部的中间量，不是 MLA 的输出
        MLA 层的输出是 o_proj [1, 5120]，和输入同宽，用来做残差相加

        所以这里 hidden = 5120
    '''

    # Q 的路径： h ——— w_dq ———> c_q(1536维) ——— w_uq ———> q_c(H * 192)
    #                           c_q ——— w_qr ———> q_r (H * 64)        

    # 这里直接进行了RMSNorm，官方：保持其尺度稳定（keeps its scale stable），否则训练会明显不稳定
    # 然后再分成 nope 和 rope
    c_q = _rmsnorm(h_q @ q_a_proj.T, gamma_q)               # 将h进行压缩，并归一化，[1, 5120] ——> [1, q_lora_rank]     latent c_q

    # 把 1536 维的 c_q 升维到 24576 维(128 头 × 192 维)，[1, 1536] @ [H*192, 1536]^T = [1, 24576]，再重新排列成 [128, 192]
    q_out = (c_q @ q_b_proj.T).view(num_heads, QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    # 前128维是不带位置的内容query，后64维是带位置的query，但还没RoPE
    q_nope, q_pe = torch.split(q_out, [QK_NOPE_HEAD_DIM, QK_ROPE_HEAD_DIM], dim=-1)
    q_rope = _rope(q_pe, torch.tensor([S_kv]))               # 当前 token 的位置 = S_kv
    
    '''
        吸收：q_nope_absorbed = q_nope @ w_kc  → [H, kv_lora_rank]
        批量矩阵乘法的 einsum 写法：对每个头 h，把 [128] 的 q_nope[h] 乘上 [512,128] 的 w_kc[h]
        @语义是对中间维度求和，而 @ 对 3D 张量的语义是“最后两维做矩阵乘”，这里不匹配
        q_nope 形状是 [H, 128]，即[h, d]
        w_kc 形状是 [H, 512, 128]，即[h, k, d]

        einsum，语法
        "hd , hkd -> hk"
        │     │      │
        │     │      └─ 箭头右边：输出保留哪些维度
        │     └─ 逗号后面：第二个输入张量的维度标签
        └─ 逗号前面：第一个输入张量的维度标签
    
    '''
    q_nope_absorbed = torch.einsum("hd,hkd->hk", q_nope, w_kc)      # [H, 512]

    scale = 1.0 / math.sqrt(QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    ref = ref_decode(q_nope_absorbed, q_rope, kv_latent, k_rope, w_vc, o_proj, scale)

    return dict(
        kv_cache=kv_cache.half().contiguous(),               # [S_kv, 576]
        q_nope_absorbed=q_nope_absorbed.half().contiguous(),  # [H, 512]
        q_rope=q_rope.half().contiguous(),                   # [H, 64]
        k_rope=k_rope.half().contiguous(),                   # [S_kv, 64]
        w_vc=w_vc.half().contiguous(),                       # [H, 512, 128]
        o_proj=o_proj.half().contiguous(),                   # [hidden, H*128]
        ref=ref, scale=scale, S_kv=S_kv, num_heads=num_heads, hidden=hidden,
    )


def ref_decode(q_nope_absorbed, q_rope, kv_latent, k_rope, w_vc, o_proj, scale):
    """ fp64 参考：吸收形态的完整 decode """
    # nope和rope段都要算
    scores = q_nope_absorbed @ kv_latent.T + q_rope @ k_rope.T   # [H, S_kv]
    scores = scores * scale
    probs = torch.softmax(scores, dim=-1)                        # [H, S_kv]
    
    # 标准 attention 的输出是 分数(probs) * V，但 V 要通过 w_uv 重建 ———— V = kv_latent @ w_uv
    # 这里先把 probs 和 latent相乘，然后再重建，数学上等价，还减少计算量，重建 V 的矩阵乘从 S_kv 次降到 1 次
    # 每个头在潜空间里 softmax 加权后的结果
    latent_out = probs @ kv_latent                                      # [H, kv_lora_rank]  
    head_out = torch.einsum("hk,hkd->hd", latent_out, w_vc)             # [H, v_head_dim]
    # head_out 是 [H, 128]，reshape(-1) 拉平成一维[16384]
    # o_proj 输出投影矩阵[hidden, H*128]，把 16384 维的头空间投影回 5120 维的 hidden 空间
    return head_out.reshape(-1) @ o_proj.T                              # [hidden]


# ---------------------------------------------------------------- 骨架
@triton.jit
def mla_decode_kernel(
    kv_cache_ptr, k_rope_ptr, q_abs_ptr, q_rope_ptr,
    partial_o_ptr, partial_m_ptr, partial_l_ptr,
    stride_kv, stride_krope,
    s_kv, scale,
    BLOCK_KV: tl.constexpr,
    KV_LORA_RANK: tl.constexpr, QK_ROPE_HEAD_DIM: tl.constexpr, KV_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr, BLOCK_M: tl.constexpr
):
    """ 一个完整的 head，由 NUM_SPLITS 个 program 共同负责 
        每个 program 负责这个 head 的一段 KV，它们都加载同一个 head 的 query，但处理不同段的 KV
        各自算出一组部分 softmax 三元组 (acc, m, l)，最后由 mla_combine_kernel 合并
        grid 形状(4, 6)  128 个 head 被分成 4 份，然后每个 head 的 KV 序列（token 维度）被分为了 6 段，每段约 s_kv/6 个
        program 数量：4*6 = 24个
        每个 program 管 128/4 = 32 个 head 的一段 KV

        一次性启动 4 × 6 = 24 个 program，每个 program 独立运行，互相不等待：
        GPU 同时启动 24 个 program：
        (pid_m=0, split_id=0)  (pid_m=0, split_id=1)  ...  (pid_m=0, split_id=5)
        (pid_m=1, split_id=0)  (pid_m=1, split_id=1)  ...  (pid_m=1, split_id=5)
        (pid_m=2, split_id=0)  ...
        (pid_m=3, split_id=0)  ...                    ...  (pid_m=3, split_id=5)

        拿到 split_id 后，program 用它算自己负责的 KV 段
        每个 program 只读自己那段，6 个 program 拼起来覆盖全部 s_kv
        它们并行跑，最后 mla_combine_kernel 把 6 份结果合并

        这里选择 NUM_SPITS = 6，是因为 grid 是 (128/32) × num_splits = 4 × splits，而这台卡只有 24 个 SM
        splits = 8 → 32 个 CTA：24 个 SM 各领一个，剩下 8 个 CTA 要排队等第一批跑完 → 1.33 波，wall time 由“跑了两份的那 8 个 SM”决定
        splits = 6 → 24 个 CTA：正好一个 SM 一个，一波跑完
    """
    # split-KV + online softmax
    # Decode阶段，天然并行度只有 H=128个head
    pid_m = tl.program_id(0)                        
    split_id = tl.program_id(1)
    h0 = pid_m * BLOCK_M                            # program 负责的 head 起点
    
    # 计算 KV 段：只依赖 split_id，不依赖 pid_m
    per_split = tl.cdiv(s_kv, NUM_SPLITS)           # s_kv/6， s_kv= 512, 1024, 4096

    # 本 program 负责的这段 KV 的起点和终点
    kv_lo = split_id * per_split                    
    kv_hi = tl.minimum(kv_lo + per_split, s_kv)    

    offs_m = tl.arange(0, BLOCK_M)                  # 组内的 head 下标
    offs_c = tl.arange(0, KV_LORA_RANK)             # 对于c_kc，行内只取到512； 这里传参传的是完整的kv_cache，所以要取前512维
    offs_r = tl.arange(0, QK_ROPE_HEAD_DIM)         # 对于k_rope，行内只取到64； launch kernel里面传的参数是build case里面的k_rope，就是64维

    # 加载 query：只依赖 pid_m，不依赖 split_id
    # 处理同样的 32个head 组里的 program 加载同样的 query，但加载不同的 KV cache 段
    # (h0 + offs_m)[:, None] 是 [32, 1]，offs_c[None, :] 是 [1, 512]，广播相加得到 [32, 512] 的地址矩阵
    # q_abs [128, 512]   q_rope [128, 64]
    q_abs = tl.load(q_abs_ptr + (h0 + offs_m)[:, None] * KV_LORA_RANK + offs_c[None, :])        # [BLOCK_M, 512]
    q_rope = tl.load(q_rope_ptr + (h0 + offs_m)[:, None] * QK_ROPE_HEAD_DIM + offs_r[None, :])  # [BLOCK_M, 64]


    running_max = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)       # [32]，每头一个
    running_sum = tl.zeros([BLOCK_M], dtype=tl.float32)                     # [32]，每头一个
    acc         = tl.zeros([BLOCK_M, KV_LORA_RANK], dtype=tl.float32)       # [32, 512]

    for kv_start in range(kv_lo, kv_hi, BLOCK_KV):      # BLOCK_KV 是 program 内部循环的块大小
        offs_kv = kv_start + tl.arange(0, BLOCK_KV)     # BLOCK_KV = 32
        kv_mask = offs_kv < kv_hi

        # 读 kv_cache 的一块 [BLOCK_KV, 512] 和 k_rope 的一段 [BLOCK_KV，64]
        kv_ptrs = kv_cache_ptr + offs_kv[:, None] * stride_kv + offs_c[None, :]
        kv_blk = tl.load(kv_ptrs, mask=kv_mask[:, None], other=0.0)             # [BLOCK_KV, 512]

        krope_ptrs = k_rope_ptr + offs_kv[:, None] * stride_krope + offs_r[None, :]
        krope_blk = tl.load(krope_ptrs, mask=kv_mask[:, None], other=0.0)       # [BLOCK_KV, 64]
        

        # scores = q_abs·kv_blk + q_rope·krope_v，乘 scale，越界置 -inf 
        # tl.dot 会自动用上 tensor core
        scores  = tl.dot(q_abs, tl.trans(kv_blk))                               # [32, 512] @ [512, BLOCK_KV] → [32, BLOCK_KV]
        scores += tl.dot(q_rope, tl.trans(krope_blk))                           # [32, 512] @ [512, BLOCK_KV] → [32, BLOCK_KV]
        scores *= scale
        scores = tl.where(kv_mask[None, :], scores, -float("inf"))


        # online softmax —— 更新 running_max / running_sum / acc，全部按行广播
        m_new       = tl.maximum(running_max, tl.max(scores, 1))                    # [32]，每行取 max
        alpha       = tl.exp(running_max - m_new)                                   # [BLOCK_M]
        probs       = tl.exp(scores - m_new[:, None])                               # [BLOCK_M, BLOCK_KV]
        running_sum = running_sum * alpha + tl.sum(probs, 1)                        # [32]
        acc         = acc * alpha[:, None] + tl.dot(probs.to(tl.float16), kv_blk)   # [32, 512]
        running_max = m_new


    # 把这一段的 (acc, running_max, running_sum) 写回
    # partial_o_ptr 形状 [H, NUM_SPLITS, 512]
    # 这里partial_o 第三维是 512，不是 576；k_rope 参与 score，不参与 acc 的加权累加
    # oftmax 加权求和的对象是 latent，不是 k_rope

    # partial_m/l 形状 [H, NUM_SPLITS]

    # 这里(h0 + offs_m) 是向量 [32]，32 个 head 的编号，而要写的是 acc，形状 [32, 512]，必须升维
    # split_id * KV_LORA_RANK 是一个标量，通过广播相加
    tl.store(partial_o_ptr + (h0 + offs_m)[:, None] * NUM_SPLITS * KV_LORA_RANK + split_id * KV_LORA_RANK + offs_c[None, :], acc)
    
    # m 和 l 不需要升维，因为 running_max 和 l 是 [32]，每个 head 一个标量
    # 要写的地址也是一个head一个地址，形状都是 [32]，直接匹配，不需要升维
    tl.store(partial_m_ptr + (h0 + offs_m) * NUM_SPLITS + split_id, running_max)
    tl.store(partial_l_ptr + (h0 + offs_m) * NUM_SPLITS + split_id, running_sum)


@triton.jit
def mla_combine_kernel(partial_o_ptr, partial_m_ptr, partial_l_ptr, latent_out_ptr,
                       KV_LORA_RANK: tl.constexpr, NUM_SPLITS: tl.constexpr,
                       SPLITS_PAD: tl.constexpr):
    """ 把 NUM_SPLITS 段合并成一个 latent 输出 """
    head_id = tl.program_id(0)
    offs_c = tl.arange(0, KV_LORA_RANK)

    # 在run里面，num_splits=6，不是2的幂，tl.arange(0, N)要求N是2的幂
    # 再用 mask 把 6~7 挡掉
    offs_s = tl.arange(0, SPLITS_PAD)                       # [8]，不是 [6]
    s_mask = offs_s < NUM_SPLITS                            # [8]，前 6 个 True

    '''
        partial_o 形状 [h, s, :]：head h 的第 s 段 split 的 512 维加权和
        partial_m 形状 [h, s]：head h 的第 s 段 split 的最大 score
        partial_l 形状 [h, s]：head h 的第 s 段 split 的指数和
    '''
    base = head_id * NUM_SPLITS         # head_id 已经把 head 维度固定了，load 出来只有 split 维

    # artial_m_ptr + base + offs_s：[6] 的地址，partial_m[head_id, 0:6]
    part_m = tl.load(partial_m_ptr + base + offs_s, mask=s_mask, other=-float("inf"))   # part_m 形状 [8]
    part_l = tl.load(partial_l_ptr + base + offs_s, mask=s_mask, other=0.0)             # [8]
     
    # base是标量不能升维，offs_s是一维张量 [8]，要读的是 part_o，形状 [8, 512]，要升维
    part_o = tl.load(partial_o_ptr + base * KV_LORA_RANK + offs_s[:, None] * KV_LORA_RANK + offs_c[None, :],
                     mask=s_mask[:, None], other=0.0)                                   # [8, 512]

    m_all = tl.max(part_m, 0)                                # 沿着第 0 维取 max
    weight = tl.exp(part_m - m_all)                          # [NUM_SPLITS]
    l_all = tl.sum(weight * part_l, 0)
    merged = tl.sum(weight[:, None] * part_o, 0) / l_all     # [512]
    # merged是一维的，offs_c 也是一维的 [512]，不需要升维
    tl.store(latent_out_ptr + head_id * KV_LORA_RANK + offs_c, merged.to(tl.float16))


# ---------------------------------------------------------------- 驱动
def run(case, block_kv=32, num_splits=6, warmup=10, iters=50):
    dev = "cuda"
    kv_cache = case["kv_cache"].to(dev)
    k_rope = case["k_rope"].to(dev)
    q_abs = case["q_nope_absorbed"].to(dev)
    q_rope = case["q_rope"].to(dev)
    num_heads, s_kv = case["num_heads"], case["S_kv"]

    partial_o = torch.empty(num_heads, num_splits, KV_LORA_RANK, device=dev, dtype=torch.float32)           # [128, 6, 512]
    partial_m = torch.full((num_heads, num_splits), -float("inf"), device=dev)                              # [128, 6]
    partial_l = torch.zeros(num_heads, num_splits, device=dev)                                              # [128, 6]
    latent_out = torch.empty(num_heads, KV_LORA_RANK, device=dev, dtype=torch.float16)
    grid = (num_heads // BLOCK_M, num_splits)

    def once():
        mla_decode_kernel[grid](
            kv_cache, k_rope, q_abs, q_rope,
            partial_o, partial_m, partial_l,
            kv_cache.stride(0), k_rope.stride(0),
            s_kv, case["scale"],
            BLOCK_KV=block_kv,
            num_warps=8,
            num_stages=2,
            KV_LORA_RANK=KV_LORA_RANK, QK_ROPE_HEAD_DIM=QK_ROPE_HEAD_DIM,
            KV_DIM=KV_DIM, NUM_SPLITS=num_splits, BLOCK_M=BLOCK_M
        )
        mla_combine_kernel[(num_heads,)](
            partial_o, partial_m, partial_l, latent_out,
            KV_LORA_RANK=KV_LORA_RANK, NUM_SPLITS=num_splits,
            SPLITS_PAD=triton.next_power_of_2(num_splits)
        )

    once()
    if not torch.isfinite(partial_m).any():
        print(f"S_kv={s_kv:5d}")
        return float("inf"), 1.0

    # epilogue：潜空间 → v（用 w_vc）→ o_proj
    v = torch.einsum("hk,hkd->hd", latent_out.float(), case["w_vc"].to(dev).float())
    out = (v.reshape(-1) @ case["o_proj"].to(dev).float().T).cpu().double()
    diff = (out - case["ref"].flatten()).abs().max().item()
    denom = case["ref"].abs().max().item()

    def bench():
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(iters):
            once()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / iters

    for _ in range(warmup):
        bench()
    ts = sorted(bench() for _ in range(5))
    t_ms = ts[len(ts) // 2]

    n_groups = num_heads // BLOCK_M
    nbytes = n_groups * s_kv * KV_DIM * 2 + num_heads * (KV_LORA_RANK + QK_ROPE_HEAD_DIM) * 2 + case["hidden"] * 2

    gbs = nbytes / (t_ms * 1e-3) / 1e9
    print(f"S_kv={s_kv:5d}  {t_ms:7.4f} ms  {gbs:6.1f} GB/s "
          f"({gbs / PEAK_GBS * 100:5.1f}% of {PEAK_GBS})  "
          f"max|diff|={diff:.3e}  rel={diff / denom:.1e}")
    return diff, denom


def main():
    torch.manual_seed(0)
    assert torch.cuda.is_available(), "需要 GPU"
    print(torch.cuda.get_device_name(0))
    print(f"DeepSeek-V2  hidden={HIDDEN}  heads={NUM_HEADS}  q_lora_rank={Q_LORA_RANK}")
    ok = True
    for s_kv in (512, 1024, 4096):
        case = build_case(s_kv)
        diff, denom = run(case)
        ok = ok and (diff / denom < 3e-3)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
