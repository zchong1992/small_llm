#!/usr/bin/env python3
"""
DPO 的梯度数值校验（gradcheck）

跟 04_llama_small_gradcheck.py 一个套路：对 DPO loss 的每个参数取分量做中心差分，
跟解析梯度比。相对误差 < 1e-4 算过。

★ 特别注意：DPO 的 loss 对 π 的梯度有两路（chosen/rejected），
  符号很容易写反（我第一次就反了：loss 从 0.69 涨到 22）——
  这个校验就是用来锁住它的。
"""
import numpy as np
from vocab import load_module
tr = load_module("01_llama_small_train.py")
dpo = load_module("03_llama_small_dpo.py")

np.random.seed(0)

# 用一条 DPO 样本
prompt, chosen, rejected = dpo.POOL[0]
pids = tr._encode(prompt)
cids = tr._encode(chosen)
rids = tr._encode(rejected)

# 当前 π = 从 SFT 开始（dpo 模块里已经 load 了 sft 权重）
pi_E, pi_NORM, pi_LAYERS = tr.E, tr.NORM_FINAL, tr.LAYERS
ref_E, ref_NORM, ref_LAYERS = dpo.REF["E"], dpo.REF["NORM_FINAL"], dpo.REF["LAYERS"]

# 这俩不能是 bf16：数值差分在高精度下才稳
tr.USE_BF16 = False


def calc(pi_E_, pi_N_, pi_L_):
    loss, _, _ = dpo.dpo_loss_and_grad(pi_E_, pi_N_, pi_L_,
                                       ref_E, ref_NORM, ref_LAYERS, pids, cids, rids)
    return loss


# 当前 loss 和解析梯度
loss0, g, (dc, dr) = dpo.dpo_loss_and_grad(pi_E, pi_NORM, pi_LAYERS,
                                           ref_E, ref_NORM, ref_LAYERS, pids, cids, rids)
print(f"DPO loss = {loss0:.6f}  (Δc={dc:.3f}, Δr={dr:.3f})")

eps = 1e-4


def ng(arr, g_arr, name, n_probe=2):
    flat = arr.reshape(-1)
    gflat = g_arr.reshape(-1)
    idxs = np.random.choice(flat.size, min(n_probe, flat.size), replace=False)
    w = 0.0
    for i in idxs:
        o = flat[i]
        flat[i] = o + eps
        lp = calc(pi_E, pi_NORM, pi_LAYERS)
        flat[i] = o - eps
        lm = calc(pi_E, pi_NORM, pi_LAYERS)
        flat[i] = o
        num = (lp - lm) / (2 * eps)
        ana = gflat[i]
        w = max(w, abs(num - ana) / max(abs(num) + abs(ana), 1e-12))
    print(f"  {name:14s} worst rel = {w:.2e}")
    return w


errs = []
errs.append(ng(pi_E, g["E"], "E"))
errs.append(ng(pi_NORM, g["NORM_FINAL"], "NORM_FINAL"))
for li in range(tr.N_LAYER):
    for k in tr.LAYERS[li]:
        errs.append(ng(tr.LAYERS[li][k], g["LAYERS"][li][k], f"L{li}.{k}"))

worst = max(errs)
print(f"\n最大相对误差 = {worst:.3e}")
if worst < 1e-3:
    print("✅ DPO 梯度校验通过（解析梯度 = 数值差分）")
else:
    print("❌ DPO 梯度校验失败：符号/链式有错")
