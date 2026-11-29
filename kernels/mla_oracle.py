#!/usr/bin/env python3
"""MLA 的两个形态 + 一致性检查（oracle）。

naive 形态（不吸收）：先把 k^C, v^C 从潜向量展出来，走标准注意力。
absorbed 形态（吸收）  ：KV cache 只存 c^{KV}，query 侧预乘 W_UK^T W_UQ，
                        value 侧把 W_UV 折进 W_O。

两者在 fp32 下必须一致（相对误差 1e-5 量级），这是写 kernel 之前唯一的尺子。

形状约定（对齐 DeepSeek-V2 论文式 9–19）：
    h      : [B, S, d]
    c_kv   : [B, S, d_c]        KV 潜向量（这就是要缓存的东西）
    k_c    : [B, S, n_h, d_h]   吸附前每头的 key（由 W_UK 展开）
    q_c    : [B, S, n_h, d_h]   每头的压缩 query（由 W_UQ 展开，注意是 d_h 不是 d_c）
    q_r    : [B, S, n_h, d_R]   解耦 RoPE 的 query（每头一份）
    k_r    : [B, S,      d_R]   解耦 RoPE 的 key（所有头共用）
    分数 = (q_c · k_c + q_r · k_r) / sqrt(d_h + d_R)   ← 分母是 d_h+d_R，不是 d_c+d_R
"""
import math

import torch


def build_weights(n_h, d_h, d_c, d_R, d, seed=0, q_lora=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = 1.0 / math.sqrt(d)
    W = lambda o, i: (torch.randn(o, i, generator=g) * scale).double()
    r_q = d if q_lora is None else q_lora
    return dict(
        W_DKV=W(d_c, d),          # 下投影：h -> c_kv
        W_UK=W(n_h * d_h, d_c),   # 上投影：c_kv -> k
        W_UV=W(n_h * d_h, d_c),   # 上投影：c_kv -> v
        W_DQ=W(r_q, d),           # Q 也压一下
        W_UQ=W(n_h * d_h, r_q),
        W_QR=W(n_h * d_R, r_q),   # 解耦 RoPE 的 query
        W_KR=W(d_R, d),           # 解耦 RoPE 的 key（共享）
        W_O=W(d, n_h * d_h),
    )


def _mask(S, device):
    return torch.tril(torch.ones(S, S, device=device, dtype=torch.bool))


def mla_naive(h, w, n_h, d_h, d_R):
    """不吸收：先把 k^C、v^C 展开，再走标准注意力。"""
    B, S, _ = h.shape
    d_c = w["W_DKV"].shape[0]

    c_kv = h @ w["W_DKV"].T                              # [B,S,d_c]
    k_c = (c_kv @ w["W_UK"].T).view(B, S, n_h, d_h)      # [B,S,n_h,d_h]
    v_c = (c_kv @ w["W_UV"].T).view(B, S, n_h, d_h)

    c_q = h @ w["W_DQ"].T                                # [B,S,d_c]
    q_c = (c_q @ w["W_UQ"].T).view(B, S, n_h, d_h)       # 注意：d_h，不是 d_c
    q_r = (c_q @ w["W_QR"].T).view(B, S, n_h, d_R)
    k_r = h @ w["W_KR"].T                                # [B,S,d_R]

    s = torch.einsum("bqhd,bkhd->bhqk", q_c, k_c)
    s = s + torch.einsum("bqhd,bkd->bhqk", q_r, k_r)
    s = s / math.sqrt(d_h + d_R)
    s = s.masked_fill(~_mask(S, h.device), float("-inf"))

    p = torch.softmax(s, dim=-1)
    o = torch.einsum("bhqk,bkhd->bqhd", p, v_c)          # [B,S,n_h,d_h]
    return o.reshape(B, S, n_h * d_h) @ w["W_O"].T


def mla_absorbed(h, w, n_h, d_h, d_R):
    """吸收：cache 只存 c_kv；Q 预乘 W_UK^T W_UQ；W_UV 折进 W_O。"""
    B, S, _ = h.shape
    d_c = w["W_DKV"].shape[0]

    c_kv = h @ w["W_DKV"].T
    c_q = h @ w["W_DQ"].T
    q_r = (c_q @ w["W_QR"].T).view(B, S, n_h, d_R)
    k_r = h @ w["W_KR"].T

    # 吸收 1：q~ = W_UK^T (W_UQ c_q) = (W_UK^T W_UQ) c_q
    q_lora = w["W_UQ"].shape[1]
    W_UK = w["W_UK"].view(n_h, d_h, d_c)
    W_UQ = w["W_UQ"].view(n_h, d_h, q_lora)
    W_tilde_Q = torch.einsum("hdc,hdq->hcq", W_UK, W_UQ)  # [n_h,d_c,q_lora]
    q_tilde = torch.einsum("bsq,hcq->bhcs", c_q, W_tilde_Q)  # [B,n_h,d_c,S] 先这么写，最后 permute

    s = torch.einsum("bhcs,bkc->bhsk", q_tilde, c_kv)
    s = s + torch.einsum("bqhd,bkd->bhqk", q_r, k_r)
    s = s / math.sqrt(d_h + d_R)                          # 分母仍是 d_h+d_R
    s = s.masked_fill(~_mask(S, h.device), float("-inf"))

    p = torch.softmax(s, dim=-1)
    z = torch.einsum("bhqk,bkc->bqhc", p, c_kv)           # [B,S,n_h,d_c] 在潜空间累加

    # 吸收 2：W_O_tilde = W_O · blkdiag(W_UV)
    W_UV = w["W_UV"].view(n_h, d_h, d_c)
    blk = torch.block_diag(*[W_UV[i] for i in range(n_h)])  # [n_h*d_h, n_h*d_c]
    W_O_tilde = w["W_O"] @ blk                             # [d, n_h*d_c]
    return z.reshape(B, S, n_h * d_c) @ W_O_tilde.T


def main():
    torch.manual_seed(0)
    n_h, d_h, d_c, d_R, d = 4, 128, 512, 64, 512
    B, S = 1, 256
    w = build_weights(n_h, d_h, d_c, d_R, d)
    h = torch.randn(B, S, d, dtype=torch.float64)

    ref = mla_naive(h, w, n_h, d_h, d_R)
    got = mla_absorbed(h, w, n_h, d_h, d_R)

    diff = (ref - got).abs().max().item()
    denom = ref.abs().max().item()
    print(f"ref[0,0,:3] = {ref[0, 0, :3].tolist()}")
    print(f"got[0,0,:3] = {got[0, 0, :3].tolist()}")
    print(f"max|diff| = {diff:.3e}   max|ref| = {denom:.3e}   rel = {diff/denom:.3e}")
    ok = diff / denom < 1e-12
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
