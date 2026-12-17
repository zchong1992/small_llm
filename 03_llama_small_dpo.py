#!/usr/bin/env python3
"""
LLaMA 式小模型 —— ★ DPO（Direct Preference Optimization，偏好对齐）

大模型的完整流程：
  1) Pretrain   （next-token prediction）       → 01_llama_small_train.py
  2) SFT        （指令-回复对，只在 reply 算 loss）→ 02_llama_small_sft.py
  3) ★ DPO      （偏好对齐）                     → 本文件

★ DPO 是什么
  不训 reward model、不做 PPO；直接用「偏好对 (chosen, rejected)」优化策略：
    偏好：对同一个 prompt，chosen 的回答比 rejected 更好
    目标：让 π 把 chosen 的概率抬起来、rejected 压下去 —— 但又不能离参考模型 π_ref 太远

  损失（Rafailov et al. 2023，原文公式）：
      let  Δ_chosen   = log π(chosen|prompt)   - log π_ref(chosen|prompt)
           Δ_rejected = log π(rejected|prompt) - log π_ref(rejected|prompt)
      loss = -log σ( β · (Δ_chosen - Δ_rejected) )
   其中 σ 是 sigmoid，β 是「离参考模型多远」的系数（典型 0.1）

  π_ref = SFT 后的模型（冻结不动）；π = 当前训练中的模型（从 SFT 权重初始化）
  两个模型结构一样；π_ref 只用来算 logp（不作梯度）

参考实现见 HuggingFace TRL 的 DPOTrainer。

用法：
    ./.venv/bin/python 03_llama_small_dpo.py
"""

import numpy as np
from vocab import load_module
tr = load_module("01_llama_small_train.py")
from vocab import out
sft = load_module("02_llama_small_sft.py")

np.random.seed(42)

# ===============================================================
# 1. DPO 数据：三元组 (prompt, chosen, rejected)
#    —— 同一个 prompt 两个回答，chosen 是更好的那个
# ===============================================================
# 用 sft.txt（指令→回复），把它当 chosen；构造一个「差」的 rejected
#   真实 DPO 数据集里 chosen/rejected 是人工或模型标注的；这里用「故意错的」当 rejected
POOL = [
    ("明月", "举头望明月，低头思故乡。", "白日依山尽，黄河入海流。"),
    ("白日", "欲穷千里目，更上一层楼。", "举头望明月，低头思故乡。"),
    ("春眠", "处处闻啼鸟。夜来风雨声。", "空山不见人，但闻人语响。"),
    ("空山", "但闻人语响。返景入深林。", "春来发几枝。愿君多采撷。"),
    ("红豆", "春来发几枝。愿君多采撷。", "野火烧不尽。春风吹又生。"),
    ("离离", "一岁一枯荣。野火烧不尽。", "儿童相见不相识。笑问客从何处来。"),
]
print(f"DPO 数据: {len(POOL)} 条偏好对（prompt, chosen, rejected）")


# ===============================================================
# 2. 工具：算「一段序列的 log π(序列|prefix)」（只算 response 部分）
# ===============================================================
def seq_logp(model_E, model_NORM, model_LAYERS, prompt_ids, resp_ids):
    """
    给定 prompt_ids 和 resp_ids，返回:
      logp = Σ_t log π(resp_ids[t] | prompt + resp[:t])     ← 只对 response 算（跟 SFT 的 mask 一致）
    ★ 用「整段 forward + mask」算：把 prompt 部分的 logp 置 0
    """
    all_ids = list(prompt_ids) + list(resp_ids)
    seq = np.array(all_ids[:-1], dtype=np.int64)[None, :]     # (1, T)
    tgt = np.array(all_ids[1:], dtype=np.int64)               # 目标（每个位置的下一个字）
    logits, _ = tr.forward(seq)                               # (1,T,V) —— 用 tr 的 forward，那里读全局参数
    logits = logits[0]
    logprobs = logits - logits.max(-1, keepdims=True)
    lp = logprobs - np.log(np.exp(logprobs).sum(-1, keepdims=True))   # log softmax

    # 只对 response 部分（位置 >= len(prompt)-1）算
    start = len(prompt_ids) - 1
    mask = np.zeros(len(tgt), dtype=bool)
    mask[start:] = True
    return lp[np.arange(len(tgt)), tgt][mask].sum()


# ===============================================================
# 3. 用「全局参数」装 π 和 π_ref 两套
#     → 现在 tr.E / tr.LAYERS 是「当前 π」
#     → 参考模型 π_ref 另存（冻结的数组）
# ===============================================================
def load_into_tr(path):
    """把 npz 权重塞进 tr 的全局变量（π）"""
    z = np.load(path)
    tr.E[...] = z["E"]
    tr.NORM_FINAL[...] = z["NORM_FINAL"]
    for li in range(tr.N_LAYER):
        for k in tr.LAYERS[li]:
            tr.LAYERS[li][k][...] = z[f"L{li}_{k}"]


# 参考模型 π_ref：从 SFT 权重读出来，**冻结**
z_ref = np.load(out("llama_small_sft.npz"))
REF = dict(E=z_ref["E"].copy(), NORM_FINAL=z_ref["NORM_FINAL"].copy(),
           LAYERS=[{k: z_ref[f"L{li}_{k}"].copy() for k in tr.LAYERS[li]}
                   for li in range(tr.N_LAYER)])
print("π_ref = SFT 权重（冻结）")


# ===============================================================
# 4. 用全局变量切「π」与「π_ref」的 helper
#    —— tr.forward 读全局 tr.E / tr.LAYERS；所以要来回 swap
# ===============================================================
def with_params(E, NORM, LAYERS):
    tr.E[...] = E
    tr.NORM_FINAL[...] = NORM
    for li in range(tr.N_LAYER):
        for k in tr.LAYERS[li]:
            tr.LAYERS[li][k][...] = LAYERS[li][k]


# 当前 π 从 SFT 权重开始（DPO 是在 SFT 基础上微调）
load_into_tr(out("llama_small_sft.npz"))

# ===============================================================
# 5. DPO loss + 梯度（解析）
# ===============================================================
BETA = 0.1          # β：离参考模型多远（典型 0.1）

def dpo_logp_diff(prompt_ids, resp_ids):
    """返回 Δ = logπ(resp|prompt) - logπ_ref(resp|prompt)  （π 是当前的 tr 全局）"""
    lp_pi = seq_logp(None, None, None, prompt_ids, resp_ids)
    # 切到 π_ref 算
    with_params(REF["E"], REF["NORM_FINAL"], REF["LAYERS"])
    lp_ref = seq_logp(None, None, None, prompt_ids, resp_ids)
    # 切回 π（从当前 tr 的 copy 里恢复）—— 注意 tr.E 已被改掉，要先把 π 的备份
    return lp_pi - lp_ref


# ---- 先做一个「纯前向」的 DPO loss 版本 —— 还得有梯度 ----
# 做法：DPO loss 对 logits 的梯度可解析（对 chosen / rejected 各一条链）
#   loss = -log σ(β(Δc - Δr))
#   dloss/d(Δc) = -β·(1-σ(β(Δc-Δr)))
#   dloss/d(Δr) = +β·(1-σ(β(Δc-Δr)))
# 而 Δ = logπ - logπ_ref → 对 π 的梯度只走 logπ 的那条（π_ref 冻结）：
#   dloss/d(logπ(chosen))   = dloss/dΔc
#   dloss/d(logπ(rejected)) = dloss/dΔr
# logπ(resp) = Σ_t log softmax(logits_t)[resp_t]  →  dlogp/dlogits_t = onehot(resp_t) - softmax
def dpo_loss_and_grad(pi_E, pi_NORM, pi_LAYERS, ref_E, ref_NORM, ref_LAYERS,
                      prompt_ids, chosen_ids, rejected_ids):
    """
    返回 (loss, grads for π)
    """
    # ---- 1) π 的 logp（chosen / rejected） + 反向需要的中间量 ----
    def logp_and_dump(E, NORM, LAYERS, prompt_ids, resp_ids, need_cache=False):
        all_ids = list(prompt_ids) + list(resp_ids)
        seq = np.array(all_ids[:-1], dtype=np.int64)[None, :]
        tgt = np.array(all_ids[1:], dtype=np.int64)
        # 临时把参数换到 tr 全局（因为 tr.forward 读全局）
        old = (tr.E.copy(), tr.NORM_FINAL.copy(),
               [{k: v.copy() for k, v in L.items()} for L in tr.LAYERS])
        tr.E[...] = E; tr.NORM_FINAL[...] = NORM
        for li in range(tr.N_LAYER):
            for k in tr.LAYERS[li]:
                tr.LAYERS[li][k][...] = LAYERS[li][k]
        logits, (xf, x_last, caches) = tr.forward(seq)
        # 还原
        tr.E[...] = old[0]; tr.NORM_FINAL[...] = old[1]
        for li in range(tr.N_LAYER):
            for k in tr.LAYERS[li]:
                tr.LAYERS[li][k][...] = old[2][li][k]

        logits = logits[0]
        m = logits.max(-1, keepdims=True)
        e = np.exp(logits - m)
        sm = e / e.sum(-1, keepdims=True)                 # softmax
        logp = (logits - m - np.log(e.sum(-1, keepdims=True)))   # log softmax
        start = len(prompt_ids) - 1
        mask = np.zeros(len(tgt), dtype=bool); mask[start:] = True
        val = logp[np.arange(len(tgt)), tgt][mask].sum()
        if need_cache:
            return val, sm, tgt, mask, seq, (xf, x_last, caches)
        return val

    def get_logp(E, NORM, LAYERS, prompt_ids, resp_ids):
        return logp_and_dump(E, NORM, LAYERS, prompt_ids, resp_ids, need_cache=False)

    # π 与 π_ref 的 logp
    old = (tr.E.copy(), tr.NORM_FINAL.copy(),
           [{k: v.copy() for k, v in L.items()} for L in tr.LAYERS])

    # π (当前)
    lc_pi = get_logp(pi_E, pi_NORM, pi_LAYERS, prompt_ids, chosen_ids)
    lr_pi = get_logp(pi_E, pi_NORM, pi_LAYERS, prompt_ids, rejected_ids)
    # π_ref
    lc_ref = get_logp(ref_E, ref_NORM, ref_LAYERS, prompt_ids, chosen_ids)
    lr_ref = get_logp(ref_E, ref_NORM, ref_LAYERS, prompt_ids, rejected_ids)

    # 保证 tr 全局还是 π（前面 get_logp 已经 restore，但安全起见再写回）
    tr.E[...] = pi_E; tr.NORM_FINAL[...] = pi_NORM
    for li in range(tr.N_LAYER):
        for k in tr.LAYERS[li]:
            tr.LAYERS[li][k][...] = pi_LAYERS[li][k]

    # DPO
    dc = lc_pi - lc_ref
    dr = lr_pi - lr_ref
    margin = BETA * (dc - dr)
    # loss = -log σ(margin)
    sigma = 1 / (1 + np.exp(-margin))
    loss = -np.log(max(sigma, 1e-12))

    # dloss/dmargin = -σ(-margin)（= σ(margin) - 1 = -(1-σ(margin))）
    d_margin = sigma - 1.0                              # = -(1-σ)
    d_dc = BETA * d_margin
    d_dr = -BETA * d_margin

    # ---- 链式：dloss/dlogits（chosen/rejected 两条）----
    #   logp = Σ_{t∈resp} (logits_t[tgt_t] - logsumexp(logits_t))
    #   dlogp / dlogits_t = onehot(tgt_t) - softmax(logits_t)
    def make_dlogits(resp, coeff):
        """返回 (seq, dl) 便于传给 tr 的 backward 形式"""
        all_ids = list(prompt_ids) + list(resp)
        seq = np.array(all_ids[:-1], dtype=np.int64)[None, :]
        tgt = np.array(all_ids[1:], dtype=np.int64)
        # 要做反向：需要 forward 的 cache（再算一次）
        logits, (xf, x_last, caches) = tr.forward(seq)
        logits = logits[0]
        mx = logits.max(-1, keepdims=True)
        e = np.exp(logits - mx); sm = e / e.sum(-1, keepdims=True)
        start = len(prompt_ids) - 1
        mask = np.zeros(len(tgt), dtype=bool); mask[start:] = True
        # dlogp / dlogits = onehot(tgt) - softmax   ★ 注意符号：DPO 的 loss 里是 +logp
        # （之前 SFT 的 _backward 吃的是「cross-entropy 的 dlogits = softmax - onehot」——
        #  这里链式系数 coeff 已经把「loss 对 logp 的导数」乘进去了，
        #  所以 dl 应该是 +dlogp/dlogits = onehot - sm）
        dl = -sm.copy()
        dl[np.arange(len(tgt)), tgt] += 1.0        # = onehot - sm  （= dlogp/dlogits）
        dl *= mask[:, None]                                # 只对 response 的有效位置有梯度
        dl *= coeff
        return dl[None, :, :], xf, x_last, caches, seq

    # chosen 那一路的 dl / rejected 那一路的 dl
    dl_c, xf_c, xl_c, ca_c, seq_c = make_dlogits(chosen_ids, d_dc)
    dl_r, xf_r, xl_r, ca_r, seq_r = make_dlogits(rejected_ids, d_dr)

    # 两路的 backward（复用 sft 的 _backward，它吃 (dl, xf, x_last, caches, seq, loss)）
    g_c = sft._backward(dl_c, xf_c, xl_c, ca_c, seq_c, 0.0)
    g_r = sft._backward(dl_r, xf_r, xl_r, ca_r, seq_r, 0.0)

    # 两路梯度相加
    g = dict(E=g_c["E"] + g_r["E"], NORM_FINAL=g_c["NORM_FINAL"] + g_r["NORM_FINAL"],
             LAYERS=[{k: g_c["LAYERS"][li][k] + g_r["LAYERS"][li][k] for k in g_c["LAYERS"][li]}
                     for li in range(tr.N_LAYER)])
    return loss, g, (dc, dr)


# ===============================================================
# 6. 训练（AdamW，LR 比 SFT 还小）
# ===============================================================
if __name__ == "__main__":
    print("\nDPO 训练中...")

    pi_E = tr.E.copy(); pi_NORM = tr.NORM_FINAL.copy()
    pi_LAYERS = [{k: v.copy() for k, v in L.items()} for L in tr.LAYERS]

    params = {"E": pi_E, "NORM_FINAL": pi_NORM}
    for li in range(tr.N_LAYER):
        for k in pi_LAYERS[li]:
            params[f"L{li}_{k}"] = pi_LAYERS[li][k]
    decay_keys = {k for k, p in params.items() if p.ndim > 1}

    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    BETA1, BETA2, EPS, WD = 0.9, 0.999, 1e-8, 0.01

    STEPS = 200
    LR = 0.0005

    from collections import defaultdict

    for step in range(STEPS):
        accum = {k: np.zeros_like(v_) for k, v_ in params.items()}
        tot_loss = 0.0
        for (prompt, chosen, rejected) in POOL:
            prompt_ids = tr._encode(prompt)
            chosen_ids = tr._encode(chosen)
            rejected_ids = tr._encode(rejected)
            loss, g, _ = dpo_loss_and_grad(
                pi_E, pi_NORM, pi_LAYERS,
                REF["E"], REF["NORM_FINAL"], REF["LAYERS"],
                prompt_ids, chosen_ids, rejected_ids)
            tot_loss += float(loss)
            accum["E"] += g["E"]; accum["NORM_FINAL"] += g["NORM_FINAL"]
            for li in range(tr.N_LAYER):
                for kk, vv in g["LAYERS"][li].items():
                    accum[f"L{li}_{kk}"] += vv
        for k in accum:
            accum[k] /= len(POOL)
        tot_loss /= len(POOL)

        # clip
        gn = float(np.sqrt(sum((x ** 2).sum() for x in accum.values())))
        if gn > 5.0:
            s = 5.0 / gn
            for k in accum: accum[k] *= s

        lr = LR * min(1.0, (step + 1) / 20) * (0.5 * (1 + np.cos(np.pi * step / STEPS)))
        for k in params:
            gk = accum[k]
            m[k] = BETA1 * m[k] + (1 - BETA1) * gk
            v[k] = BETA2 * v[k] + (1 - BETA2) * (gk ** 2)
            mhat = m[k] / (1 - BETA1 ** (step + 1))
            vhat = v[k] / (1 - BETA2 ** (step + 1))
            wd_term = WD * params[k] if k in decay_keys else 0.0
            params[k] -= lr * (mhat / (np.sqrt(vhat) + EPS) + wd_term)

        # 把 π 写回 tr 全局（下一轮 dpo_loss_and_grad 认为 tr 全局是 π）
        tr.E[...] = pi_E; tr.NORM_FINAL[...] = pi_NORM
        for li in range(tr.N_LAYER):
            for k in tr.LAYERS[li]:
                tr.LAYERS[li][k][...] = pi_LAYERS[li][k]

        if step % 20 == 0:
            print(f"  step {step:4d}  dpo_loss = {tot_loss/1:.4f}  lr = {lr:.6f}  |grad| = {gn:.2f}")

    print("DPO 完成。")

    # ===============================================================
    # 7. 保存 DPO 后的 π
    # ===============================================================
    outf = out("llama_small_dpo.npz")
    save = dict(E=tr.E, NORM_FINAL=tr.NORM_FINAL,
                meta=np.array([tr.D, tr.N_HEAD, tr.N_KV, tr.N_LAYER, tr.H_FFN], dtype=np.int64))
    for li, L in enumerate(tr.LAYERS):
        for k, v_ in L.items():
            save[f"L{li}_{k}"] = v_
    np.savez(outf, **save)
    print(f"已保存 → {outf}")

    # ===============================================================
    # 8. DPO 效果验证：chosen 的 prob 是否被抬起来（相对 π_ref）
    # ===============================================================
    print("\n=== DPO 效果：Δ (logp_pi - logp_ref) 对 chosen / rejected ===")
    for (prompt, chosen, rejected) in POOL[:4]:
        pids, cids, rids = tr._encode(prompt), tr._encode(chosen), tr._encode(rejected)
        _, _, (dc, dr) = dpo_loss_and_grad(
            pi_E, pi_NORM, pi_LAYERS,
            REF["E"], REF["NORM_FINAL"], REF["LAYERS"],
            pids, cids, rids)
        print(f"  prompt={prompt!r}: Δchosen={dc:+.3f}  Δrejected={dr:+.3f}  "
              f"{'✓ chosen 更高' if dc > dr else '✗'}")

