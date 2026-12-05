#!/usr/bin/env python3
"""
同机 dense MLA vs DSA 端到端：K1 indexer → K2 top-k → K3 sparse


    默认 S = 4096,8192,16384,32768
    

记号：
    warps=4 / 8    -> num_warps
    stages=1 / 2   -> num_stages（Triton 的软件流水级数，不是 split 数）
    KV=16 / 32     -> BLOCK_KV
    splits=6       -> 固定 6 个 split（24 CTA = 24 SM 整数波）


"""
import os
import sys
import time

import torch
import triton

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import w14_mla_paged as dense
import w15_dsa_indexer as idx
import w15_dsa_topk2 as tk
import w15_dsa_sparse as sparse          

H, R, D, RPE = dense.NUM_HEADS, dense.KV_LORA_RANK, dense.KV_DIM, dense.QK_ROPE_HEAD_DIM
SPLITS, BKV = 6, 32
TOPK = sparse.TOP_K
BLOCK_S = 256                            # indexer 的 BLOCK_S

# 24MB L2，用 256MB 足够冲干净；显存紧张可降到 64MB
_L2 = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")


def bench(fn, rounds=20, iters=1, flush=True, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    ts = []
    for _ in range(rounds):
        if flush:
            _L2.zero_()                  # 在计时窗口之外
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / iters)

    ts.sort()
    return ts[len(ts) // 2]


# ---------------------------------------------------------------- dense（对照组）
def dense_best(case, num_warps=8, num_stages=2, block_kv=BKV):
    """dense MLA 的最优配置，返回 (launch, latent)。"""
    dev = "cuda"
    q_abs = case["q_nope_absorbed"].to(dev)
    q_rope = case["q_rope"].to(dev)
    kv = case["pages"].to(dev).view(-1, D)
    table = case["block_table"].to(dev)
    krope = case["k_rope"].to(dev)

    po = torch.empty(H, SPLITS, R, device=dev, dtype=torch.float32)
    pm = torch.full((H, SPLITS), -float("inf"), device=dev)
    pl = torch.zeros(H, SPLITS, device=dev)
    out = torch.empty(H, R, device=dev, dtype=torch.float16)
    grid = (H // dense.BLOCK_M, SPLITS)

    def launch():
        dense.mla_decode_kernel[grid](
            kv, krope, table, q_abs, q_rope, po, pm, pl,
            D, RPE,
            case["S_kv"], case["scale"],
            BLOCK_KV=block_kv, num_warps=num_warps, num_stages=num_stages,
            KV_LORA_RANK=R, QK_ROPE_HEAD_DIM=RPE, KV_DIM=D,
            NUM_SPLITS=SPLITS, BLOCK_M=dense.BLOCK_M,
            PAGED=True, BLOCK_N=case["block_n"],
        )
        dense.mla_combine_kernel[(H,)](
            po, pm, pl, out,
            KV_LORA_RANK=R, NUM_SPLITS=SPLITS,
            SPLITS_PAD=triton.next_power_of_2(SPLITS),
        )

    launch()
    torch.cuda.synchronize()
    return launch, out


# ---------------------------------------------------------------- K1：indexer 打分
def k1_prepare(case, seed=0):
    """从 MLA 的 kv_latent 造出 indexer 的 fp8 输入并打一次分。
    返回 (launch, score[S], rel)。"""
    dev = "cuda"
    S = case["S_kv"]
    kv_latent = case["kv_cache"][:, :R].to(dev).float()          # [S,512]

    g = torch.Generator(device=dev).manual_seed(seed)
    w_ik = (torch.randn(idx.D, R, generator=g, device=dev) / R ** 0.5)      # [128,512]
    q_i = torch.randn(idx.H, idx.D, generator=g, device=dev).to(torch.float16)
    kf = kv_latent @ w_ik.T                                      # [S,128] fp32
    ksc = (kf.abs().amax(1) / 448.0).clamp_min(1e-6).contiguous()
    kbit = (kf / ksc[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
    w = (torch.randn(idx.H, generator=g, device=dev) * idx.H ** -0.5).contiguous()

    score = torch.empty(S, device=dev, dtype=torch.float32)
    hist = torch.zeros(idx.NBIN, device=dev, dtype=torch.int32)   # K1 顺手数好的桶
    grid = (triton.cdiv(S, BLOCK_S),)

    def launch():
        hist.zero_()                                             # 每轮重新计数
        idx.indexer_kernel[grid](q_i, kbit, ksc, w, score, S, BLOCK_S,
                                 idx.H, idx.D, hist, True, num_warps=8)

    launch()
    torch.cuda.synchronize()

    ref = idx.ref_index_score(q_i, kbit, ksc, w)
    rel = ((score - ref).norm() / ref.norm()).item()
    return launch, score, rel, hist


# ---------------------------------------------------------------- K2：top-k
def k2_prepare(score, hist, k, block=1024):
    """
    两阶段近似 top-k：桶（K1 已数好）→ 阈值 → 并行压缩。

    不要 .item() 进计时：一次 D2H 同步 ~15 us，会让 60 us 变成 180 us
    """
    dev = "cuda"
    S = score.numel()
    thr = torch.zeros(1, device=dev, dtype=torch.int32)
    cnt = torch.zeros(1, device=dev, dtype=torch.int32)
    sel = torch.empty(k, device=dev, dtype=torch.int32)
    g = (triton.cdiv(S, block),)

    def launch():
        cnt.zero_()
        tk.thr_kernel[(1,)](hist, thr, k, tk.NBIN)
        tk.compact_kernel[g](score, sel, cnt, thr, S, k, block)

    launch()
    torch.cuda.synchronize()
    return launch, sel, min(int(cnt.item()), k)


# ---------------------------------------------------------------- K3：稀疏 attention
def k3_prepare(case, sel, n_sel, block_kv=BKV, num_warps=4):
    """ 返回 (launch, latent) 参数顺序照 w15_dsa_sparse.py:180-187 """
    dev = "cuda"
    q_abs = case["q_nope_absorbed"].to(dev)
    q_rope = case["q_rope"].to(dev)
    kv = case["pages"].to(dev).view(-1, D)
    table = case["block_table"].to(dev)

    po = torch.empty(H, SPLITS, R, device=dev, dtype=torch.float32)
    pm = torch.empty(H, SPLITS, device=dev, dtype=torch.float32)
    pl = torch.empty(H, SPLITS, device=dev, dtype=torch.float32)
    out = torch.empty(H, R, device=dev, dtype=torch.float16)
    grid = (triton.cdiv(H, sparse.BLOCK_M), SPLITS)
    pads = triton.next_power_of_2(SPLITS)

    def launch():
        sparse.mla_sparse_kernel[grid](
            kv, table, sel, q_abs, q_rope, po, pm, pl,
            n_sel, case["S_kv"], case["scale"], block_kv,
            R, RPE, D, SPLITS, sparse.BLOCK_M,
            True, case["block_n"], 1,
            num_warps=num_warps,
        )
        sparse.mla_combine_kernel[(H,)](po, pm, pl, out,
                                        R, SPLITS, pads)

    launch()
    torch.cuda.synchronize()
    return launch, out


# ---------------------------------------------------------------- 主流程
def main():
    print(torch.cuda.get_device_name(0))
    print(f"H={H} R={R} D={D} SPLITS={SPLITS} BKV={BKV} TOPK={TOPK}")

    slist = [int(x) for x in os.environ.get("E2E_S", "4096,8192,16384,32768").split(",")]
    rows = []

    print(f"\n{'S':>6} {'k':>5} {'dense_us':>9} {'k1_us':>7} {'k2_us':>7} "
          f"{'k3_us':>7} {'total_us':>9} {'speedup':>8} {'rel_eq':>9}")

    for S in slist:
        case = dense.build_case(S, block_n=16, shuffle=True, seed=0)
        k = min(TOPK, S)

        f1, score, rel1, hist = k1_prepare(case)
        f2, sel, n_sel = k2_prepare(score, hist, k)
        f3, _ = k3_prepare(case, sel, n_sel)
        fd, out_d = dense_best(case)

        t1, t2, t3, td = (bench(f) for f in (f1, f2, f3, fd))
        total = t1 + t2 + t3

        # 同源性校验：sel 换成全部行（n_sel = S），sparse 必须 ≈ dense
        sel_all = torch.arange(S, dtype=torch.int32, device="cuda")
        f3e, out_all = k3_prepare(case, sel_all, S)
        f3e()
        torch.cuda.synchronize()
        got_d = dense.epilogue(out_d, case)
        got_s = dense.epilogue(out_all, case)
        rel_eq = ((got_d - got_s).norm() / got_d.norm()).item()

        rows.append(dict(S=S, k=k,
                         dense_us=round(td * 1e3, 1),
                         k1_us=round(t1 * 1e3, 1),
                         k2_us=round(t2 * 1e3, 1),
                         k3_us=round(t3 * 1e3, 1),
                         total_us=round(total * 1e3, 1),
                         speedup=round(td / total, 2),
                         rel_k1=f"{rel1:.1e}", rel_eq=f"{rel_eq:.1e}"))
        r = rows[-1]
        print(f"{S:>6} {k:>5} {r['dense_us']:>9} {r['k1_us']:>7} {r['k2_us']:>7} "
              f"{r['k3_us']:>7} {r['total_us']:>9} {r['speedup']:>7}x {r['rel_eq']:>9}")

    write_csv("results/dsa_e2e.csv", rows)


def write_csv(path, rows):
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
