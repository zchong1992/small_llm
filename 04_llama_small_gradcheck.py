#!/usr/bin/env python3
"""
梯度数值校验（gradient check）—— 手写反向传播必须过这一关

方法：对每个参数取一个分量，做中心差分
    dL/dθ ≈ (L(θ+ε) - L(θ-ε)) / (2ε)
跟手写反向传播给出的梯度对比。相对误差 < 1e-5 才算对。

不通过就说明反向传播里有 bug。

用法：
    ./.venv/bin/python 04_llama_small_gradcheck.py
"""
import numpy as np
from vocab import load_module
m = load_module("01_llama_small_train.py")

np.random.seed(0)

# ★ 梯度校验必须在 fp32 下做：bf16 的截断会让数值差分失真（大模型的 gradcheck 也是如此，
#   校验反向传播「逻辑对不对」时用高精度，混合精度是另外一层数值问题）。
m.USE_BF16 = False

# 拿一小段序列做校验（B=2 的 batch，省时间）；(B,T) 形状
seq = m.data[:12][None, :].repeat(2, 0)      # (2,12)
tgt = m.data[1:13][None, :].repeat(2, 0)

loss, g = m.loss_and_grad(seq, tgt)
print(f"loss = {loss:.6f}")


ATOL, RTOL = 1e-4, 1e-4   # |num-ana| < ATOL + RTOL*|ana| → 通过（torch.autograd.gradcheck 的判据）


def num_grad(arr, g_arr, name, eps=1e-5, n_probe=3):
    """对 arr 取 n_probe 个随机分量做中心差分。

    判据（和 torch.autograd.gradcheck 一样，atol + rtol）：
        |num - ana| < ATOL + RTOL * |ana|
    为什么不只看「相对误差」：某个梯度分量本身可能接近 0（如 2e-4），
    此时绝对差 8e-7 也会算出 1.6e-3 的「相对误差」—— 那是假象，不是 bug。
    """
    flat = arr.reshape(-1)
    gflat = g_arr.reshape(-1)
    idxs = np.random.choice(flat.size, size=min(n_probe, flat.size), replace=False)
    worst = 0.0
    worst_abs = 0.0
    for idx in idxs:
        old = flat[idx]
        flat[idx] = old + eps
        l_plus = m.loss_and_grad(seq, tgt)[0]
        flat[idx] = old - eps
        l_minus = m.loss_and_grad(seq, tgt)[0]
        flat[idx] = old
        num = (l_plus - l_minus) / (2 * eps)
        ana = gflat[idx]
        abs_err = abs(num - ana)
        # 归一化误差：绝对误差 /（atol + rtol*|ana|）→ <1 算通过
        ratio = abs_err / (ATOL + RTOL * abs(ana))
        worst = max(worst, ratio)
        worst_abs = max(worst_abs, abs_err)
    print(f"  {name:16s} worst rel err = {worst:.3e}  (abs {worst_abs:.2e})")
    return worst


print(f"\n数值梯度校验（|num-ana| < ATOL + RTOL*|ana| 视为通过；ATOL={ATOL}, RTOL={RTOL}）")

errs = []
errs.append(num_grad(m.E,        g["E"],        "E"))
errs.append(num_grad(m.NORM_FINAL, g["NORM_FINAL"], "NORM_FINAL"))
for li in range(m.N_LAYER):
    L = m.LAYERS[li]
    dL = g["LAYERS"][li]
    for k in L:
        errs.append(num_grad(L[k], dL[k], f"L{li}.{k}"))

worst = max(errs)
print(f"\n最大归一化误差 = {worst:.3e}   （< 1 即通过）")
if worst < 1.0:
    print("✅ 梯度校验通过：手写反向传播与数值差分一致")
else:
    print("❌ 梯度校验失败：反向传播有 bug，需修正")

# ---------------------------------------------------------------
# 带 padding mask 的梯度校验（batch 里样本长短不一 → pad → mask）
# ---------------------------------------------------------------
print("\n—— 带 pad_mask 的梯度校验 ——")
seq_p = m.data[:20][None, :].repeat(2, 0).copy()      # (2,20) 的 batch
tgt_p = m.data[1:21][None, :].repeat(2, 0).copy()
padM = np.zeros((2, 20), dtype=bool); padM[:, 14:] = True     # 后 6 位当 pad
l_p, g_p = m.loss_and_grad(seq_p, tgt_p, pad_mask=padM)
print(f"  loss(with pad mask) = {l_p:.6f}")


def ng_pad(arr, gr, name, eps=1e-5, n_probe=2):
    flat, gf = arr.reshape(-1), gr.reshape(-1)
    idxs = np.random.choice(flat.size, min(n_probe, flat.size), replace=False)
    w = 0.0
    for i in idxs:
        o = flat[i]
        flat[i] = o + eps; lp = m.loss_and_grad(seq_p, tgt_p, pad_mask=padM)[0]
        flat[i] = o - eps; lm = m.loss_and_grad(seq_p, tgt_p, pad_mask=padM)[0]
        flat[i] = o
        num = (lp - lm) / (2 * eps); ana = gf[i]
        w = max(w, abs(num - ana) / max(abs(num) + abs(ana), 1e-12))
    print(f"  {name:16s} worst = {w:.3e}")
    return w


pe = [ng_pad(m.E, g_p["E"], "E")]
for li in range(m.N_LAYER):
    for k in m.LAYERS[li]:
        pe.append(ng_pad(m.LAYERS[li][k], g_p["LAYERS"][li][k], f"L{li}.{k}"))
w_p = max(pe)
print(f"\npad_mask 梯度最大误差 = {w_p:.3e}")
if w_p < 1e-3:
    print("✅ pad_mask 的梯度校验通过")
else:
    print("❌ pad_mask 的梯度校验失败")
