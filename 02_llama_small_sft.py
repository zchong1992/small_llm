#!/usr/bin/env python3
"""
LLaMA 式小模型 —— ★ SFT（指令微调）阶段

大模型的完整流程是「两（三）阶段」：
  1) Pretrain：next-token prediction，整段文本都算 loss   → 01_llama_small_train.py
  2) SFT：用「指令-回复」对，**只在回复部分算 loss**       → 本文件
  3) （可选）RLHF / DPO：偏好对齐                            → 本文件不做

★ SFT 的关键机制：**loss masking**
  训练时把 prompt 部分的 label 设成 -100（ignore_index），只对 response 算交叉熵
  —— 因为「让模型学怎么回答」，不是「让模型背 prompt」。

本文件：
  - 从 pretrain 权重（llama_small.npz）开始（不是随机初始化）→ 微调
  - 用 sft.txt 的「指令 → 回复」对
  - 只在 response token 上算 loss（prompt 部分不贡献梯度）
  - 复用 llama_small_train 的 forward / 手写反向 / AdamW / 优化器逻辑

用法：
    ./.venv/bin/python 02_llama_small_sft.py
"""

import os
import numpy as np
from vocab import load_module
tr = load_module("01_llama_small_train.py")
from vocab import load_vocab, out

np.random.seed(42)

# ===============================================================
# 1. 读 SFT 数据：指令行（# 开头）→ 回复行
# ===============================================================
# ★ tokenizer 跟着 llama_small_train 走（它按 TOKENIZER 环境变量选了 char / bpe）
#   → tr._encode(text) 给 token id 列表；tr 的 vocab 大小是 tr.V
V = tr.V
raw = open("sft.txt", encoding="utf-8").read().split("\n")

pairs = []         # [(prompt_text, response_text)]
i = 0
while i < len(raw):
    line = raw[i].strip()
    if not line:
        i += 1
        continue
    if line.startswith("#"):
        prompt = line[1:].strip()      # 「# 接下面的诗」→ 指令
        if i + 1 < len(raw):
            resp = raw[i + 1].strip()
            pairs.append((prompt, resp))
            i += 2
            continue
    i += 1

print(f"SFT 数据: {len(pairs)} 条（指令-回复）")
for p, r in pairs[:3]:
    print(f"  指令={p!r} 回复={r!r}")

# ===============================================================
# 2. 加载 pretrain 权重（不是随机初始化 —— SFT 是在 pretrain 基础上继续）
# ===============================================================
z = np.load(out("llama_small.npz"))
tr.E[...] = z["E"]
tr.NORM_FINAL[...] = z["NORM_FINAL"]
for li in range(tr.N_LAYER):
    for k in tr.LAYERS[li]:
        tr.LAYERS[li][k][...] = z[f"L{li}_{k}"]
print("已加载 pretrain 权重（out/llama_small.npz）")


# ===============================================================
# 3. 造 SFT 样本：(input_ids, labels)，**prompt 的 label = -100**
# ===============================================================
def make_sft_sample(prompt, resp):
    """
    input: prompt + response 这一整串（**不含** response 的最后一个字）
    label: 对应位置的下一字 → 但 **prompt 的位置全部设 -100**（不计 loss）
    """
    p_ids = tr._encode(prompt)      # tokenizer（char 或 bpe）
    r_ids = tr._encode(resp)
    all_ids = p_ids + r_ids
    x = np.array(all_ids[:-1], dtype=np.int64)          # 输入: 整串去掉最后一个
    y = np.array(all_ids[1:], dtype=np.int64)           # 目标: 每个位置的下一个字

    # ★ label masking：prompt 占据的位置（前 len(p_ids) 个预测位置）→ -100
    labels = y.copy()
    labels[: len(p_ids) - 1] = -100            # 预测 prompt 内部 → 不算
    return x, labels


# ===============================================================
# 4. loss（只在 label != -100 的位置）
# ===============================================================
def sft_loss_and_grad(x, labels):
    """
    x: (T,) 输入；labels: (T,) 目标，-100 表示不计 loss
    返回 loss, grads（和 pretrain 的 loss_and_grad 同样的 grads 结构）
    """
    T = len(x)
    seq = x[None, :]                                             # (1, T) 的 batch
    logits, (xf, x_last, caches) = tr.forward(seq)              # (1,T,V)
    logits = logits[0]
    probs = tr.softmax(logits)                                   # (T, V)

    valid = (labels != -100)
    n_valid = max(1, int(valid.sum()))
    per_pos = -np.log(probs[np.arange(T), np.maximum(labels, 0)] + 1e-12)
    loss = per_pos[valid].mean()

    # dlogits（只在 valid 位置）
    dl = probs.copy()
    dl[np.arange(T), np.maximum(labels, 0)] -= 1.0
    dl[~valid] = 0.0
    dl /= n_valid
    dl = dl[None, :, :]                                          # (1,T,V)

    # ===== 以下沿用 tr.loss_and_grad 的反向逻辑（复用其内部写法）=====
    # 为省事：直接调 tr 的内部函数（把它当作「给定 dl」的 backward）——
    # 这里改用 tr.loss_and_grad 太重，直接照抄一份精简的 backward
    return loss, _backward(dl, xf, x_last, caches, seq, loss)


def _backward(dl, xf, x_last, caches, seq, loss):
    """tr.loss_and_grad 的那个 backward —— 这里 dl 已经是 (1,T,V) 的 dlogits"""
    B, T = seq.shape
    dE_head = np.einsum("btv,btd->vd", dl, xf)
    dx = dl @ tr.E

    x_ln = x_last
    rms = np.sqrt((x_ln ** 2).mean(-1, keepdims=True) + 1e-6)
    dNORM = (dx * (x_ln / rms)).sum((0, 1))
    dx = (dx * tr.NORM_FINAL / rms) - (x_ln * (dx * tr.NORM_FINAL * x_ln).mean(-1, keepdims=True) / (rms ** 3))

    dLAYERS = [None] * tr.N_LAYER
    for li in reversed(range(tr.N_LAYER)):
        L = tr.LAYERS[li]
        c = caches[li]
        dff = dx
        dxin2 = dx.copy()
        gf = tr.silu(tr.mm(c["x2"], L["W_gate"])) * tr.mm(c["x2"], L["W_up"])
        dW_down = np.einsum("bth,btd->hd", gf, dff)
        dgf = dff @ L["W_down"].T
        gate_pre = tr.mm(c["x2"], L["W_gate"])
        sig = 1 / (1 + np.exp(-gate_pre))
        dup = dgf * (gate_pre * sig)
        dgate = dgf * tr.mm(c["x2"], L["W_up"]) * (sig * (1 + gate_pre * (1 - sig)))
        dW_gate = np.einsum("btd,bth->dh", c["x2"], dgate)
        dW_up = np.einsum("btd,bth->dh", c["x2"], dup)
        dx2 = dgate @ L["W_gate"].T + dup @ L["W_up"].T

        x2_in = c["xin2"]
        rms2 = np.sqrt((x2_in ** 2).mean(-1, keepdims=True) + 1e-6)
        dNORM2 = (dx2 * (x2_in / rms2)).sum((0, 1))
        dx_in2 = (dx2 * L["norm2"] / rms2) - (x2_in * (dx2 * L["norm2"] * x2_in).mean(-1, keepdims=True) / (rms2 ** 3))
        dxin2 = dxin2 + dx_in2

        dao = dxin2
        dxin1 = dxin2.copy()
        attn_mat = c["attn"]
        v_rep = c["v"]
        ao_pre = np.einsum("bhqk,bkhd->bqhd", attn_mat, v_rep).reshape(B, T, tr.D)
        dW_o = np.einsum("btm,btd->md", ao_pre, dao)
        dao_pre = (dao @ L["W_o"].T).reshape(B, T, tr.N_HEAD, tr.HEAD_D)

        dv_rep = np.einsum("bhqk,bqhd->bkhd", attn_mat, dao_pre)
        dattn = np.einsum("bqhd,bkhd->bhqk", dao_pre, v_rep)
        dscores = attn_mat * (dattn - (dattn * attn_mat).sum(axis=-1, keepdims=True))

        q = c["q"]
        dq = np.einsum("bhqM,bMhd->bqhd", dscores, c["k"]) / np.sqrt(tr.HEAD_D)
        dk = np.einsum("bhqM,bqhd->bMhd", dscores, q) / np.sqrt(tr.HEAD_D)

        rep = tr.N_HEAD // tr.N_KV
        dk = dk.reshape(B, T, tr.N_KV, rep, tr.HEAD_D).sum(3)
        dv = dv_rep.reshape(B, T, tr.N_KV, rep, tr.HEAD_D).sum(3)

        pos = np.arange(T)

        def rope_grad(dx_, pos_, head_d):
            half = head_d // 2
            ii = np.arange(half)
            theta = pos_[:, None] / (10000.0 ** (2 * ii / head_d))
            d1 = dx_[..., 0::2]; d2 = dx_[..., 1::2]
            cs, sn = np.cos(theta), np.sin(theta)
            out = np.empty_like(dx_)
            out[..., 0::2] = d1 * cs[None, :, None, :] + d2 * sn[None, :, None, :]
            out[..., 1::2] = -d1 * sn[None, :, None, :] + d2 * cs[None, :, None, :]
            return out

        dq = rope_grad(dq, pos, tr.HEAD_D)
        dk = rope_grad(dk, pos, tr.HEAD_D)

        dq = dq.reshape(B, T, tr.N_HEAD * tr.HEAD_D)
        dk = dk.reshape(B, T, tr.N_KV * tr.HEAD_D)
        dv = dv.reshape(B, T, tr.N_KV * tr.HEAD_D)

        x1 = c["x1"]
        dW_q = np.einsum("btd,btm->dm", x1, dq)
        dW_k = np.einsum("btd,btm->dm", x1, dk)
        dW_v = np.einsum("btd,btm->dm", x1, dv)
        dx1 = dq @ L["W_q"].T + dk @ L["W_k"].T + dv @ L["W_v"].T

        xin = c["xin"]
        rms1 = np.sqrt((xin ** 2).mean(-1, keepdims=True) + 1e-6)
        dNORM1 = (dx1 * (xin / rms1)).sum((0, 1))
        dxin1 += (dx1 * L["norm1"] / rms1) - (xin * (dx1 * L["norm1"] * xin).mean(-1, keepdims=True) / (rms1 ** 3))

        dx = dxin1
        dLAYERS[li] = dict(norm1=dNORM1, W_q=dW_q, W_k=dW_k, W_v=dW_v,
                           W_o=dW_o, norm2=dNORM2,
                           W_gate=dW_gate, W_up=dW_up, W_down=dW_down)

    dE = np.zeros_like(tr.E)
    np.add.at(dE, seq.reshape(-1), dx.reshape(-1, tr.D))
    dE = dE + dE_head
    grads = dict(E=dE, NORM_FINAL=dNORM, LAYERS=dLAYERS)
    return grads


# ===============================================================
# 5. 训练（AdamW + 只在 valid 位置算 loss）
# ===============================================================
if __name__ == "__main__":
    print("\nSFT 训练中...")

    params = {"E": tr.E, "NORM_FINAL": tr.NORM_FINAL}
    for li, L in enumerate(tr.LAYERS):
        for k in L:
            params[f"L{li}_{k}"] = L[k]
    decay_keys = {k for k, p in params.items() if p.ndim > 1}

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    BETA1, BETA2, EPS, WD = 0.9, 0.999, 1e-8, 0.01

    STEPS = 500
    LR = 0.002          # SFT 的 lr 通常比 pretrain 小（否则把 pretrain 学的东西冲掉）
    WARMUP = 30

    # 一条样本 = 一个（prompt, response）对
    samples = [make_sft_sample(p, r) for p, r in pairs]
    print(f"共 {len(samples)} 条 SFT 样本；每条含 prompt（不算 loss）+ response（算 loss）")

    for step in range(STEPS):
        # 梯度累积第 1 个 microbatch 先算 loss 打印（每 100 步）
        accum = {k: np.zeros_like(v_) for k, v_ in params.items()}
        tot_loss = 0.0
        for si, (x, y) in enumerate(samples):
            loss, g = sft_loss_and_grad(x, y)
            tot_loss += float(loss)
            # g 是 {E, NORM_FINAL, LAYERS:[{...}]}（和 tr.loss_and_grad 同结构）→ 扁平成 accum 的 key
            accum["E"] += g["E"]
            accum["NORM_FINAL"] += g["NORM_FINAL"]
            for li in range(tr.N_LAYER):
                for kk, vv in g["LAYERS"][li].items():
                    accum[f"L{li}_{kk}"] += vv
        for k in accum:
            accum[k] /= len(samples)
        tot_loss /= len(samples)

        # 梯度裁剪
        gn = float(np.sqrt(sum((x ** 2).sum() for x in accum.values())))
        if gn > 5.0:
            s = 5.0 / gn
            for k in accum: accum[k] *= s

        lr = LR * (step + 1) / WARMUP if step < WARMUP else LR * 0.5 * (1 + np.cos(np.pi * (step - WARMUP) / max(1, STEPS - WARMUP)))
        for k in params:
            gk = accum[k]
            m[k] = BETA1 * m[k] + (1 - BETA1) * gk
            v[k] = BETA2 * v[k] + (1 - BETA2) * (gk ** 2)
            mhat = m[k] / (1 - BETA1 ** (step + 1))
            vhat = v[k] / (1 - BETA2 ** (step + 1))
            wd_term = WD * params[k] if k in decay_keys else 0.0
            params[k] -= lr * (mhat / (np.sqrt(vhat) + EPS) + wd_term)

        if step % 100 == 0:
            print(f"  step {step:4d}  sft_loss = {tot_loss:.4f}  lr = {lr:.5f}  |grad| = {gn:.2f}")

    print("SFT 完成。")

    # ===============================================================
    # 6. 保存（SFT 后的权重另存，不覆盖 pretrain）
    # ===============================================================
    outf = out("llama_small_sft.npz")
    save = dict(E=tr.E, NORM_FINAL=tr.NORM_FINAL,
                meta=np.array([tr.D, tr.N_HEAD, tr.N_KV, tr.N_LAYER, tr.H_FFN], dtype=np.int64))
    for li, L in enumerate(tr.LAYERS):
        for k, v_ in L.items():
            save[f"L{li}_{k}"] = v_
    np.savez(outf, **save)
    print(f"已保存 → {outf}")

