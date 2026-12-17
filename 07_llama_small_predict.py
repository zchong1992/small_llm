#!/usr/bin/env python3
"""
LLaMA 式小模型 —— 推理（和 01_llama_small_train.py 配套）

结构与训练完全一致（必须一致，否则权重对不上）：
  embed → N×(RMSNorm→GQA attention(RoPE, causal)→残差 → RMSNorm→SwiGLU FFN→残差)
        → final RMSNorm → lm_head → logits

★ 推理特有：KV cache
  生成第 t 个字时，前面 t-1 个位置的 K/V 不会变 → 缓存起来，只算新位置的 q/k/v，
  再拿新 q 去和「缓存的全部 k」做 attention。这跟大模型推理是同一套做法。
  好处：O(n²) 变 O(n)，每步只算 1 个位置（不是整段重算）。

用法：
    ./.venv/bin/python 07_llama_small_predict.py "床前明月光，"
    ./.venv/bin/python 07_llama_small_predict.py "床前明月光，" 20 --temp 0.8 --sample
    ./.venv/bin/python 07_llama_small_predict.py "床前明月光，" --file llama_small.npz --greedy
"""

import sys
import argparse
import numpy as np
from vocab import load_vocab, out

# ===============================================================
# 运算小件（与训练逐行一致）
# ===============================================================
USE_BF16 = True   # 和训练保持一致（推理也走 bf16 混合精度）

def to_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    u &= np.uint32(0xFFFF0000)
    return u.view(np.float32).astype(x.dtype)

def mm(a, b):
    if USE_BF16:
        return to_bf16(a.astype(np.float32)) @ to_bf16(b.astype(np.float32))
    return a @ b

def rmsnorm(x, w):
    ms = (x ** 2).mean(axis=-1, keepdims=True)
    return x / np.sqrt(ms + 1e-6) * w

def silu(x):
    return x / (1 + np.exp(-x))

def softmax(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)

def rope(x, pos, head_d):
    """x: (n, head, head_d);  pos: (n,)"""
    half = head_d // 2
    i = np.arange(half)
    theta = pos[:, None] / (10000.0 ** (2 * i / head_d))
    x1 = x[..., 0::2]; x2 = x[..., 1::2]
    c, s = np.cos(theta), np.sin(theta)
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c[:, None, :] - x2 * s[:, None, :]
    out[..., 1::2] = x1 * s[:, None, :] + x2 * c[:, None, :]
    return out

# ===============================================================
# 加载权重
# ===============================================================
def load_model(path=None, vocab_path=None):
    path = path or out("llama_small.npz")
    vocab_path = vocab_path or out("vocab.txt")
    z = np.load(path)
    D, N_HEAD, N_KV, N_LAYER, H_FFN = [int(x) for x in z["meta"]]

    # ★ tokenizer：按词表文件后缀判断（vocab.txt = 字符级；bpe_vocab.json = BPE）
    if vocab_path.endswith(".json"):
        import bpe as _bpe
        MERGES, t2i, i2t = _bpe.load_bpe(vocab_path)
        n_vocab = len(i2t)
        # encode: 文本 → id 列表（按学的 merges 合并）；decode: id → 文本
        def _enc(text):
            return _bpe.encode(text, MERGES, t2i)
        def _dec(ids):
            return _bpe.decode(ids, i2t)
        chars, c2i, i2c = i2t, t2i, i2t          # 复用同名字段
        _bos, _eos = t2i["<bos>"], t2i["<eos>"]
        _pad = t2i["<pad>"]
    else:
        chars, c2i, i2c = load_vocab(vocab_path)
        n_vocab = len(chars)
        def _enc(text):
            return [c2i[c] for c in text if c in c2i]
        def _dec(ids):
            return "".join(i2c[i] for i in ids)
        _bos, _eos = c2i["<bos>"], c2i["<eos>"]
        _pad = c2i["<pad>"]

    # ★ weight tying：lm_head = E.T，所以词表大小 == E 的行数
    assert n_vocab == z["E"].shape[0], "词表与权重不匹配"

    layers = []
    for li in range(N_LAYER):
        layers.append({k: z[f"L{li}_{k}"] for k in
                       ["norm1", "W_q", "W_k", "W_v", "W_o", "norm2",
                        "W_gate", "W_up", "W_down"]})
    return dict(E=z["E"], NORM_FINAL=z["NORM_FINAL"],
                layers=layers, D=D, N_HEAD=N_HEAD, N_KV=N_KV,
                N_LAYER=N_LAYER, H_FFN=H_FFN, HEAD_D=D // N_HEAD,
                chars=chars, c2i=c2i, i2c=i2c,
                encode=_enc, decode=_dec,
                bos_id=_bos, eos_id=_eos, pad_id=_pad)

# ===============================================================
# 单步前向（带 KV cache）
# ===============================================================
def forward_step(model, ids, pos0, kv_cache=None):
    """
    只前进「新增的位置」。
    ids:      (m,) 这次要算的 token id
    pos0:     这些 token 的起始位置（= 已有 cache 的长度）
    kv_cache: [(k, v) per layer]，每个 (n_past, N_KV, HEAD_D)
    """
    m = len(ids)
    D, N_HEAD, N_KV, HEAD_D = model["D"], model["N_HEAD"], model["N_KV"], model["HEAD_D"]
    x = model["E"][ids]                                  # (m, D)
    pos = np.arange(pos0, pos0 + m)
    rep = N_HEAD // N_KV
    new_cache = []

    for li, L in enumerate(model["layers"]):
        # --- attention ---
        x1 = rmsnorm(x, L["norm1"])
        q = mm(x1, L["W_q"]).reshape(m, N_HEAD, HEAD_D)
        k = mm(x1, L["W_k"]).reshape(m, N_KV,   HEAD_D)
        v = mm(x1, L["W_v"]).reshape(m, N_KV,   HEAD_D)

        # RoPE：位置用「全局位置」(pos0 起)，不是每次都从 0 开始 ← 关键
        q = rope(q, pos, HEAD_D)
        k = rope(k, pos, HEAD_D)

        # ★ 拼上历史 cache
        if kv_cache is not None:
            k_past, v_past = kv_cache[li]
            k_all = np.concatenate([k_past, k], axis=0)   # (n_past+m, N_KV, d)
            v_all = np.concatenate([v_past, v], axis=0)
        else:
            k_all, v_all = k, v
        new_cache.append((k_all, v_all))

        # GQA：把 kv head 重复到 q head 数
        k_rep = np.repeat(k_all, rep, axis=1)             # (n_total, N_HEAD, d)
        v_rep = np.repeat(v_all, rep, axis=1)

        # scores: (h, m, n_total)
        scores = np.einsum("qhd,khd->hqk", q, k_rep) / np.sqrt(HEAD_D)

        # 因果 mask：新位置只能看 ≤ 自己（在「全部位置」的坐标系里）
        n_total = k_all.shape[0]
        # 新位置 i 的全局位置 = pos0+i；它能看的 k 位置 ≤ pos0+i
        allowed = pos[:, None] >= np.arange(n_total)[None, :]
        scores = np.where(allowed[None], scores, -1e9)

        attn = softmax(scores)                            # (h, m, n_total)
        ao = np.einsum("hqk,khd->qhd", attn, v_rep)       # (m, N_HEAD, d)
        ao = mm(ao.reshape(m, N_HEAD * HEAD_D), L["W_o"])

        x = x + ao                                        # 残差 #1

        # --- SwiGLU FFN ---
        x2 = rmsnorm(x, L["norm2"])
        g = silu(mm(x2, L["W_gate"]))
        u = mm(x2, L["W_up"])
        x = x + mm(g * u, L["W_down"])                     # 残差 #2

    xf = rmsnorm(x, model["NORM_FINAL"])
    logits = mm(xf, model["E"].T)                         # (m, V)  ★ weight tying
    return logits, new_cache

# ===============================================================
# 生成（自回归 + KV cache）
# ===============================================================
def probs_from_logits(logits, temperature):
    """temperature 作用在 logits 上：T<1 更保守，T>1 更乱，T→0 等价贪心"""
    if temperature <= 0:
        p = np.zeros_like(logits); p[np.argmax(logits)] = 1.0
        return p
    return softmax(logits / temperature)

def top_k_top_p_filter(logits, top_k=0, top_p=1.0):
    """大模型标准的采样过滤（先 top_k，再 top_p / nucleus）：
       top_k: 只保留概率最高的 k 个（其余置 -inf）
       top_p: 从小到大累加概率，累到 ≥ top_p 就截断（其余置 -inf）
    """
    logits = logits.copy()
    if top_k and top_k > 0:
        kth = np.argsort(logits)[-top_k:]
        mask = np.ones_like(logits, dtype=bool)
        mask[kth] = False
        logits[mask] = -1e9
    if top_p < 1.0:
        order = np.argsort(logits)[::-1]
        sorted_p = softmax(logits[order])
        cum = np.cumsum(sorted_p)
        # 找到第一个累加概率 ≥ top_p 的位置，之后的全砍掉
        cut = np.searchsorted(cum, top_p) + 1
        keep = order[:cut]
        mask = np.ones_like(logits, dtype=bool)
        mask[keep] = False
        logits[mask] = -1e9
    return logits

def generate(model, prompt, n=20, temperature=1.0, sample=False, seed=None,
             top_k=0, top_p=1.0):
    ids = model["encode"](prompt)   # tokenizer 抽象：char 或 bpe
    if not ids:
        raise ValueError("prompt 里没有字在词表里")
    rng = np.random.default_rng(seed)

    # ★ BOS：跟训练时一样，序列以 <bos> 开头（模型学到「这样开头的都是句子」）
    bos = model.get("bos_id")
    if bos is not None:
        ids = [bos] + list(ids)
    eos = model.get("eos_id")
    pad = model.get("pad_id")

    # ① 先把 prompt 整段喂一遍，建 cache
    logits, cache = forward_step(model, ids, 0, kv_cache=None)
    next_logits = logits[-1]                               # 预测下一个字
    if pad is not None:
        # ★ 大模型做法：generate 时把 <pad> 的 logits 屏蔽掉（不让模型生成 pad）
        next_logits = next_logits.copy()
        next_logits[pad] = -1e9

    out_ids = list(ids)
    for _ in range(n):
        lg = top_k_top_p_filter(next_logits, top_k=top_k, top_p=top_p)
        p = probs_from_logits(lg, temperature)
        if sample:
            idx = int(rng.choice(len(p), p=p))
        else:
            idx = int(np.argmax(p))
        out_ids.append(idx)

        # ★ EOS 停止：模型说「<eos>」= 这话说完了（大模型 generate 的 eos_token_id 停止条件）
        if eos is not None and idx == eos:
            break

        # ② 只把新 token 喂进去（1 个），cache 续上 → O(n) 而不是 O(n²)
        logits, cache = forward_step(model, [idx], len(out_ids) - 1, kv_cache=cache)
        next_logits = logits[-1]
        if pad is not None:
            next_logits = next_logits.copy()
            next_logits[pad] = -1e9       # 每步都屏蔽 <pad>

    # ★ decode 时去掉特殊 token（BOS / EOS）—— 它们是控制符、不是文本
    return model["decode"](out_ids).replace("<bos>", "").replace("<eos>", "")

# ===============================================================
# 命令行
# ===============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="床前明月光，")
    ap.add_argument("n", nargs="?", type=int, default=20)
    ap.add_argument("--file", default=None)      # 默认 out/llama_small.npz
    ap.add_argument("--vocab", default=None)     # 默认 out/vocab.txt
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--top_k", type=int, default=0)      # 0 = 不限制
    ap.add_argument("--top_p", type=float, default=1.0)  # 1.0 = 不限制
    args = ap.parse_args()

    model = load_model(args.file, args.vocab)
    print(f"模型: D={model['D']} heads={model['N_HEAD']}/{model['N_KV']} "
          f"layers={model['N_LAYER']} ffn={model['H_FFN']}")
    print(f"输入: {args.prompt}")

    if not args.sample and args.temp == 1.0:
        # 不给参数时打印几个温度对比
        print("\n—— 温度对比（greedy / T=0.5 / T=1.0 / T=2.0）——")
        for t in [0.0, 0.5, 1.0, 2.0]:
            out = generate(model, args.prompt, args.n, temperature=t,
                           sample=(t > 0), seed=42)
            print(f"  T={t:<4} : {out}")
    else:
        print(f"\n生成中: temp={args.temp} sample={args.sample} "
              f"top_k={args.top_k} top_p={args.top_p}")
        out = generate(model, args.prompt, args.n, temperature=args.temp,
                       sample=args.sample, seed=args.seed,
                       top_k=args.top_k, top_p=args.top_p)
        print(f"输出: {out}")

if __name__ == "__main__":
    main()
