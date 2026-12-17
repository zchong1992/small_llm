#!/usr/bin/env python3
"""
LLaMA 式小模型 —— 训练（规模小，但结构和 LLaMA 对齐，不偷工减料）

对齐的要素：
  ✓ N 层（可配，默认 2）
  ✓ RMSNorm（pre-norm，每层两次 + 最后一次）
  ✓ 多头注意力 + GQA（n_head / n_kv_head 可配）
  ✓ RoPE（旋转位置编码）
  ✓ 因果 mask（只能看前面）
  ✓ SwiGLU FFN（gate/up/down 三个矩阵 + SiLU）
  ✓ 残差连接
  ✓ embedding → N 层 → final norm → lm_head → logits
  ✓ 训练：next-token prediction（整句一次算，n 个位置的 loss 平均）

权重（都是分开存的）：
  E,  norm_final,
  每层 i:  norm1, W_q, W_k, W_v, W_o,  norm2, W_gate, W_up, W_down
  lm_head（和 E 共享/独立：这里单独一份）

用法：
    ./.venv/bin/python 01_llama_small_train.py
    ./.venv/bin/python 01_llama_small_train.py llama_small.npz
"""

import sys
import numpy as np
from vocab import build_vocab, save_vocab, load_vocab, out
import os

np.random.seed(42)

# ===============================================================
# 语料 / 词表（词表独立文件）
# ===============================================================
CORPUS = open("corpus.txt", encoding="utf-8").read().strip()

# ★ tokenizer 两种（大模型的 tokenizer 是「学出来的」→ BPE；这里两种都支持）：
#    TOKENIZER=char  → 字符级 vocab.txt（默认，简单）
#    TOKENIZER=bpe   → BPE 学出来的 bpe_vocab.json（大模型真正用的分词）
TOKENIZER = os.environ.get("TOKENIZER", "char")

if TOKENIZER == "bpe":
    import bpe as _bpe
    MERGES, _T2I, _I2T = _bpe.load_bpe(out("bpe_vocab.json"))
    _raw_encode = lambda text: _bpe.encode(text, MERGES, _T2I)
    V = len(_I2T)
    VOCAB_FILE = out("bpe_vocab.json")
    _BOS, _EOS, _PAD = _T2I["<bos>"], _T2I["<eos>"], _T2I["<pad>"]
else:
    VOCAB_FILE = out("vocab.txt")
    chars = build_vocab(CORPUS)
    save_vocab(chars, VOCAB_FILE)
    chars, _c2i, _i2c = load_vocab(VOCAB_FILE)
    _raw_encode = lambda text: [_c2i[c] for c in text]
    V = len(chars)
    _BOS, _EOS, _PAD = _c2i["<bos>"], _c2i["<eos>"], _c2i["<pad>"]

# ★ 文档级编码：**每条文档用 <bos> 开头、<eos> 结尾**（大模型的做法）
#   → 模型能学到「句子从哪开始」「说到哪该停」（生成时遇到 <eos> 就停）
def _encode(text):
    return [_BOS] + _raw_encode(text) + [_EOS]

data = np.array(_encode(CORPUS), dtype=np.int64)

# ★ 切分 train / val（大模型训练必备：留一小段语料不参与训练，用来盯「有没有过拟合」）
#   这里按「诗」切：corpus.txt 里每行为一句（半首诗），2 行 = 1 首。
#   最后 1 首（2 行）当 val，其余当 train —— 不能拆半首，否则同一首的上下句会跨集泄漏。
lines = [ln for ln in CORPUS.split("\n") if ln.strip()]
POEM_UNIT = 2
assert len(lines) % POEM_UNIT == 0, "corpus.txt 每行应为半首诗，行数应为偶数"
VAL_LINES = lines[-POEM_UNIT:]                 # 最后一首（2 行）当 val
TRAIN_LINES = lines[:-POEM_UNIT]               # 其余（8 首）当 train
# ★ 按「诗」为单位：每首诗各自 <bos> ... <eos>（大模型是「文档级」加特殊 token）
def _encode_poems(lines_):
    out = []
    for i in range(0, len(lines_), POEM_UNIT):
        poem = "".join(lines_[i:i + POEM_UNIT])
        out.extend(_encode(poem))          # 每首 = <bos> + tokens + <eos>
    return np.array(out, dtype=np.int64)

data_val = _encode_poems(VAL_LINES)
data_train = _encode_poems(TRAIN_LINES)
print(f"tokenizer={TOKENIZER}  词表={V}")
print(f"train {len(TRAIN_LINES)//POEM_UNIT} 首 = {len(data_train)} token; "
      f"val {len(VAL_LINES)//POEM_UNIT} 首 = {len(data_val)} token")
print(f"语料 {len(CORPUS)} 字 → {len(data)} token")

# ===============================================================
# 超参（小，但结构齐全）
# ===============================================================
D      = 64      # 模型维度
N_HEAD = 4       # Q head 数
N_KV   = 2       # KV head 数（GQA：2 个 KV head 服务 4 个 Q head）
HEAD_D = D // N_HEAD      # 每个 head 的维度 = 16
N_LAYER = 2     # 层数
H_FFN  = 128     # SwiGLU 中间维度
LR     = 0.01
STEPS  = 3000

print(f"D={D} N_HEAD={N_HEAD} N_KV={N_KV} HEAD_D={HEAD_D} N_LAYER={N_LAYER} H_FFN={H_FFN}")

# ===============================================================
# 参数
# ===============================================================
def randn(*shape, scale=0.08):
    return np.random.randn(*shape) * scale

# 每层一组参数（用 dict 存，方便按层索引）
LAYERS = []
for _ in range(N_LAYER):
    LAYERS.append(dict(
        norm1=np.ones(D),                       # RMSNorm 的权重（初始化为 1）
        W_q=randn(D, N_HEAD * HEAD_D),          # Q 投影  (D × D)
        W_k=randn(D, N_KV   * HEAD_D),          # K 投影  (D × N_KV*HEAD_D)  ← GQA：
        W_v=randn(D, N_KV   * HEAD_D),          # V 投影  (D × N_KV*HEAD_D)
        W_o=randn(N_HEAD * HEAD_D, D),          # 输出投影 (D × D)
        norm2=np.ones(D),
        W_gate=randn(D, H_FFN),                 # SwiGLU: gate
        W_up  =randn(D, H_FFN),                 # SwiGLU: up
        W_down=randn(H_FFN, D),                 # SwiGLU: down
    ))

E          = randn(V, D)                        # 词表 embedding
NORM_FINAL = np.ones(D)                         # 最后一次 RMSNorm

# ★ weight tying（大模型 LLaMA/GPT 的标准做法）：
#   lm_head 用的权重 = embedding 的转置（**同一块内存**，不是两份独立的）
#   → 「输入用一个字向量查表」和「输出用同一个字向量打分」是同一套向量
#   好处：参数更少（省 V×D），且输入/输出表语义一致 —— LLaMA-2/3 都这么做
#   这里靠「不单独存 LM_HEAD、算 logits 时用 E.T」来实现。
#   （numpy 里 E.T 是视图，改 E 就改 lm_head，天然共享）

# ===============================================================
# 运算小件
# ===============================================================
def to_bf16(x):
    """
    bf16 混合精度模拟：把 fp32 截断到「1 位符号 + 8 位指数 + 7 位尾数」（= bf16）
    做法：取 float32 的位模式，把低 16 位尾数截掉（这里用 round-to-nearest 简化：直接 &
    0xFFFF0000）。大模型的 bf16 训练就是这个 —— 前向/反向的矩阵乘用低精度，
    累加/参数更新仍用 fp32。
    """
    u = x.astype(np.float32).view(np.uint32)
    u &= np.uint32(0xFFFF0000)
    return u.view(np.float32).astype(x.dtype)

USE_BF16 = True    # True = 前向的矩阵乘走 bf16 模拟；False = 纯 fp32

def mm(a, b):
    """矩阵乘：bf16 混合精度（对大模型而言，前向的 GEMM 走 bf16，累加 fp32）。
    numpy 的 @ 会在 fp32 里累加，所以「输入截断到 bf16 精度」+「fp32 累加」就是
    bf16 混合精度的等价语义。"""
    if USE_BF16:
        return to_bf16(a.astype(np.float32)) @ to_bf16(b.astype(np.float32))
    return a @ b

def rmsnorm(x, w):
    """RMSNorm: x / sqrt(mean(x²)+eps) * w   （对最后一维归一化）"""
    ms = (x ** 2).mean(axis=-1, keepdims=True)
    return x / np.sqrt(ms + 1e-6) * w

def silu(x):
    return x / (1 + np.exp(-x))

def softmax(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)

def rope(x, pos, head_d):
    """
    RoPE：对每个 head 的维度做「按位置的旋转」（把位置编码进 Q/K）
    x:   (n, n_head, head_d)
    pos: (n,) 位置（0..n-1）
    """
    # 每两维一组 → 一个角度 θ = pos / 10000^(2i/d)
    half = head_d // 2
    i = np.arange(half)
    theta = pos[:, None] / (10000.0 ** (2 * i / head_d))     # (n, half)
    x1 = x[..., 0::2]                                         # 偶
    x2 = x[..., 1::2]                                         # 奇
    c, s = np.cos(theta), np.sin(theta)
    # 2D 旋转: [x1*cos - x2*sin, x1*sin + x2*cos]
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c[:, None, :] - x2 * s[:, None, :]
    out[..., 1::2] = x1 * s[:, None, :] + x2 * c[:, None, :]
    return out

def causal_mask(n):
    return np.where(np.triu(np.ones((n, n)), k=1) == 1, -1e9, 0.0)

# ===============================================================
# 前向（整句）
# ===============================================================
def forward(seq_ids, pad_mask=None):
    """
    ★ batch 版前向（大模型都是 B×T 的 batch）

    seq_ids:  (B, T) 的 token id（B 条样本，每条 T 个位置）
    pad_mask: (B, T) bool，True 表示「这个位置是 padding（不是真 token）」
              → attention 里屏蔽 + loss 不计（大模型 batch 里样本长短不一 → pad → mask）
    → logits (B, T, V) + cache
    结构 = LLaMA：embed → N×(norm→attn→add → norm→ffn→add) → final norm → lm_head
    """
    B, T = seq_ids.shape
    pos = np.arange(T)                                  # 位置 0..T-1（所有样本共用同一套）
    x = E[seq_ids]                                       # (B, T, D)
    caches = []                                          # 每层的中间量（反向用）

    # 因果 mask：(T,T)，所有样本共用
    cm = causal_mask(T)                                  # (T,T)
    if pad_mask is not None:
        # 被 pad 的位置（key 侧）不能看：对每条样本自己的 pad 行加 -inf
        #   → m 变成 (B, T, T)
        add = np.where(pad_mask[:, :, None], -1e9, 0.0)   # (B, T, T)：列=key 是否 pad
        m = cm[None] + add
    else:
        m = cm[None]                                     # (1, T, T)

    for li, L in enumerate(LAYERS):
        xin = x
        # --- pre-norm + attention ---
        x1 = rmsnorm(x, L["norm1"])                      # (B, T, D)

        q = mm(x1, L["W_q"])                              # (B, T, D)
        k = mm(x1, L["W_k"])                              # (B, T, N_KV*HEAD_D)
        v = mm(x1, L["W_v"])

        # → (B, T, head, head_d)
        q = q.reshape(B, T, N_HEAD, HEAD_D)
        k = k.reshape(B, T, N_KV,   HEAD_D)
        v = v.reshape(B, T, N_KV,   HEAD_D)

        # RoPE 作用在 Q、K 上（位置是 0..T-1）
        q = rope(q, pos, HEAD_D)
        k = rope(k, pos, HEAD_D)

        # GQA：把 N_KV 个 KV head 重复到 N_HEAD 个
        rep = N_HEAD // N_KV
        k_rep = np.repeat(k, rep, axis=2)                 # (B, T, N_HEAD, HEAD_D)
        v_rep = np.repeat(v, rep, axis=2)

        # attention: scores = q·kᵀ/√d + mask
        #   einsum: (b,q,h,d) x (b,k,h,d) → (b,h,q,k)
        scores = np.einsum("bqhd,bkhd->bhqk", q, k_rep) / np.sqrt(HEAD_D)
        scores = scores + m[:, None]                       # m 是 (B|1,T,T) → 补 head 维广播
        attn = softmax(scores)                             # (B, h, T, T)

        ao = np.einsum("bhqk,bkhd->bqhd", attn, v_rep)     # (B, T, h, d)
        ao = ao.reshape(B, T, N_HEAD * HEAD_D)
        ao = mm(ao, L["W_o"])                              # (B, T, D)

        x = xin + ao                                        # 残差 #1

        # --- pre-norm + SwiGLU FFN ---
        xin2 = x
        x2 = rmsnorm(x, L["norm2"])
        g = silu(mm(x2, L["W_gate"]))                       # gate 过 SiLU
        u = mm(x2, L["W_up"])
        ff = mm(g * u, L["W_down"])                         # SwiGLU
        x = xin2 + ff                                       # 残差 #2

        caches.append(dict(xin=xin, x1=x1, q=q, k=k_rep, v=v_rep,
                           attn=attn, x2=x2, xin2=xin2))
    # final norm + lm_head
    xf = rmsnorm(x, NORM_FINAL)
    # ★ weight tying：lm_head 就是 E 的转置
    logits = mm(xf, E.T)                                    # (B, T, V)
    return logits, (xf, x, caches)

# ===============================================================
# loss + 反向（手写链式法则，逐层反传）—— batch 版
# ===============================================================
def loss_and_grad(seq, tgt, pad_mask=None):
    """seq, tgt: (B,T)；pad_mask: (B,T) 或 None"""
    B, T = seq.shape
    Vn = V
    logits, (xf, x_last, caches) = forward(seq, pad_mask=pad_mask)
    probs = softmax(logits)                                      # (B,T,V)

    per_pos = -np.log(probs[np.arange(B)[:, None], np.arange(T)[None, :], tgt] + 1e-12)  # (B,T)
    if pad_mask is not None:
        valid = ~pad_mask
        loss = per_pos[valid].mean()
        n_valid = max(1, int(valid.sum()))
    else:
        loss = per_pos.mean()
        n_valid = B * T

    # dlogits
    dl = probs.copy()
    dl[np.arange(B)[:, None], np.arange(T)[None, :], tgt] -= 1.0
    if pad_mask is not None:
        dl[pad_mask] = 0.0
    dl /= n_valid                                                # (B,T,V)

    # weight tying 的两路梯度
    #   logits = xf @ E.T  →  dE += sum_{b,t} dl[b,t,:]^T xf[b,t,:]
    dE_head = np.einsum("btv,btd->vd", dl, xf)                   # (V, D)
    dx = dl @ E                                                  # (B,T,D)  ← 从 lm_head 回来

    # final norm
    x_ln = x_last
    rms = np.sqrt((x_ln ** 2).mean(-1, keepdims=True) + 1e-6)
    dNORM = (dx * (x_ln / rms)).sum((0, 1))                      # (D,)  跨 batch+位置求和
    dx = (dx * NORM_FINAL / rms) - (x_ln * (dx * NORM_FINAL * x_ln).mean(-1, keepdims=True) / (rms ** 3))

    dLAYERS = [None] * N_LAYER
    for li in reversed(range(N_LAYER)):
        L = LAYERS[li]
        c = caches[li]

        # 残差 #2
        dff = dx
        dxin2 = dx.copy()

        # SwiGLU FFN 反向
        gf = silu(mm(c["x2"], L["W_gate"])) * mm(c["x2"], L["W_up"])
        dW_down = np.einsum("bth,btd->hd", gf, dff)              # (H,D)
        dgf = dff @ L["W_down"].T                                 # (B,T,H)

        gate_pre = mm(c["x2"], L["W_gate"])
        sig = 1 / (1 + np.exp(-gate_pre))
        silu_gate = gate_pre * sig
        dup = dgf * silu_gate
        dgate = dgf * mm(c["x2"], L["W_up"]) * (sig * (1 + gate_pre * (1 - sig)))
        dW_gate = np.einsum("btd,bth->dh", c["x2"], dgate)         # (D,H)
        dW_up   = np.einsum("btd,bth->dh", c["x2"], dup)
        dx2 = dgate @ L["W_gate"].T + dup @ L["W_up"].T

        # norm2（rmsnorm）反向
        x2_in = c["xin2"]
        rms2 = np.sqrt((x2_in ** 2).mean(-1, keepdims=True) + 1e-6)
        dNORM2 = (dx2 * (x2_in / rms2)).sum((0, 1))
        dx_in2 = (dx2 * L["norm2"] / rms2) - (x2_in * (dx2 * L["norm2"] * x2_in).mean(-1, keepdims=True) / (rms2 ** 3))
        dxin2 = dxin2 + dx_in2

        # --- attention 反向 ---
        dao = dxin2
        dxin1 = dxin2.copy()

        attn_mat = c["attn"]                                     # (B, h, T, T)
        v_rep = c["v"]                                           # (B, T, h, d)
        ao_pre = np.einsum("bhqk,bkhd->bqhd", attn_mat, v_rep).reshape(B, T, D)

        dW_o = np.einsum("btm,btd->md", ao_pre, dao)             # (D, D)
        dao_pre = (dao @ L["W_o"].T).reshape(B, T, N_HEAD, HEAD_D)

        dv_rep = np.einsum("bhqk,bqhd->bkhd", attn_mat, dao_pre)   # (B,T,h,d)
        dattn  = np.einsum("bqhd,bkhd->bhqk", dao_pre, v_rep)      # (B,h,T,T)
        dscores = attn_mat * (dattn - (dattn * attn_mat).sum(axis=-1, keepdims=True))

        q = c["q"]                                              # (B,T,h,d)
        # 注意：einsum 的字母 = 「同一个轴必须同名」。dscores 的最后一个轴是「k 位置」，
        # 与被求和的 k 的 T 轴对齐 → 必须用同一个字母（这里用 M），否则会算错（静默错！）
        dq = np.einsum("bhqM,bMhd->bqhd", dscores, c["k"]) / np.sqrt(HEAD_D)
        dk = np.einsum("bhqM,bqhd->bMhd", dscores, q) / np.sqrt(HEAD_D)

        # GQA 的反向：rep 过的 kv → 求和回 N_KV 个 head
        rep = N_HEAD // N_KV
        dk = dk.reshape(B, T, N_KV, rep, HEAD_D).sum(3)          # (B,T,N_KV,d)
        dv = dv_rep.reshape(B, T, N_KV, rep, HEAD_D).sum(3)

        # RoPE 反向：转置（把 sin 取负）
        def rope_grad(dx, pos, head_d):
            half = head_d // 2
            i = np.arange(half)
            theta = pos[:, None] / (10000.0 ** (2 * i / head_d))   # (T, half)
            d1 = dx[..., 0::2]; d2 = dx[..., 1::2]
            cs, sn = np.cos(theta), np.sin(theta)
            out = np.empty_like(dx)
            out[..., 0::2] = d1 * cs[None, :, None, :] + d2 * sn[None, :, None, :]
            out[..., 1::2] = -d1 * sn[None, :, None, :] + d2 * cs[None, :, None, :]
            return out

        pos = np.arange(T)
        dq = rope_grad(dq, pos, HEAD_D)
        dk = rope_grad(dk, pos, HEAD_D)

        # 折回 (B,T,h*d)
        dq = dq.reshape(B, T, N_HEAD * HEAD_D)
        dk = dk.reshape(B, T, N_KV * HEAD_D)
        dv = dv.reshape(B, T, N_KV * HEAD_D)

        x1 = c["x1"]
        dW_q = np.einsum("btd,btm->dm", x1, dq)
        dW_k = np.einsum("btd,btm->dm", x1, dk)
        dW_v = np.einsum("btd,btm->dm", x1, dv)
        dx1 = dq @ L["W_q"].T + dk @ L["W_k"].T + dv @ L["W_v"].T

        # norm1（rmsnorm）反向
        xin = c["xin"]
        rms1 = np.sqrt((xin ** 2).mean(-1, keepdims=True) + 1e-6)
        dNORM1 = (dx1 * (xin / rms1)).sum((0, 1))
        dxin1 += (dx1 * L["norm1"] / rms1) - (xin * (dx1 * L["norm1"] * xin).mean(-1, keepdims=True) / (rms1 ** 3))

        dx = dxin1
        dLAYERS[li] = dict(norm1=dNORM1, W_q=dW_q, W_k=dW_k, W_v=dW_v,
                           W_o=dW_o, norm2=dNORM2,
                           W_gate=dW_gate, W_up=dW_up, W_down=dW_down)

    # embedding 梯度（weight tying：加 lm_head 那一路）
    dE = np.zeros_like(E)
    np.add.at(dE, seq.reshape(-1), dx.reshape(-1, D))
    dE = dE + dE_head

    grads = dict(E=dE, NORM_FINAL=dNORM, LAYERS=dLAYERS)
    return loss, grads

# ===============================================================
# 训练（只有直接运行本文件才跑；import 时不跑，方便梯度校验脚本 import）
# ===============================================================
def main():
    print("\n训练中...")
    seq = data[:-1]
    tgt = data[1:]

    # ---- 优化器：AdamW（大模型都是 AdamW，不是裸 SGD）----
    #   m = 一阶矩(梯度的指数平均)；v = 二阶矩(梯度平方的指数平均)
    #   θ ← θ - lr * m̂ / (√v̂ + eps) - lr * wd * θ
    #   （★ LLaMA/HF 的做法：weight decay **不加在 1 维参数（norm 的 w）上**，
    #     只加在矩阵参数上 —— 叫「decoupled weight decay with no-decay group」）
    params = {"E": E, "NORM_FINAL": NORM_FINAL}          # ★ weight tying：无独立 LM_HEAD
    for li, L in enumerate(LAYERS):
        for k in L:
            params[f"L{li}_{k}"] = L[k]
    # 哪些参数要 weight decay：只对多维（矩阵）参数；1 维（norm 权重）不加
    decay_keys = {k for k, p in params.items() if p.ndim > 1}
    no_decay_keys = set(params) - decay_keys
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    BETA1, BETA2, EPS, WD = 0.9, 0.999, 1e-8, 0.01
    ACCUM = 2                          # 梯度累积：每次已经是一个 BATCH=4 的 batch，2 次就够（有效 batch=8）
    WARMUP, TOTAL = 100, STEPS         # warmup 步数 / 总步数

    def lr_at(s):
        """线性 warmup → cosine 衰减（大模型的通用 lr 调度）"""
        if s < WARMUP:
            return LR * (s + 1) / WARMUP
        p = (s - WARMUP) / max(1, TOTAL - WARMUP)
        return LR * 0.5 * (1 + np.cos(np.pi * p))

    def grad_norm(d):
        return float(np.sqrt(sum((x ** 2).sum() for x in d.values())))

    def add_grads(acc, g):
        """累加梯度（g 已是扁平 dict：E / NORM_FINAL / LM_HEAD / L0_W_q ...）"""
        for k in acc:
            acc[k] += g[k]

    def flatten_grads(g):
        d = {"E": g["E"], "NORM_FINAL": g["NORM_FINAL"]}
        for li in range(N_LAYER):
            for k in g["LAYERS"][li]:
                d[f"L{li}_{k}"] = g["LAYERS"][li][k]
        return d

    # 梯度累积：每个 microbatch 用「随机切片的固定长度样本」
    SAMPLE_LEN = 32                          # 每条样本看 SAMPLE_LEN 个字（前→下）
    N_SAMPLES  = len(data_train) - SAMPLE_LEN      # 可以滑出来的样本数
    BATCH = 4                                # ★ 每个 microbatch 的样本数（→ (B,T) 的 batch）
    rng = np.random.default_rng(123)

    def make_batch():
        """随机抽 BATCH 条样本 → (BATCH, SAMPLE_LEN) 的 seq 和 tgt"""
        sts = rng.integers(0, N_SAMPLES, size=BATCH)
        seqs = np.stack([data_train[s:s + SAMPLE_LEN] for s in sts])
        tgts = np.stack([data_train[s + 1:s + 1 + SAMPLE_LEN] for s in sts])
        return seqs, tgts

    # ★ validation：训练中定期算「没参与训练的数据」上的 loss（大模型必备，盯过拟合）
    #   大模型 eval 是 torch.no_grad() 只前向不算梯度 —— 这里同样：只调 forward，不做反向
    def eval_loss():
        global USE_BF16
        old = USE_BF16; USE_BF16 = False      # 估值用 fp32 更稳
        seq_v = data_val[:-1][None, :]        # (1, T) 的 batch
        tgt_v = data_val[1:][None, :]
        logits, _ = forward(seq_v)            # 只前向，不反向（no_grad）
        probs = softmax(logits)               # (1,T,V)
        l = -np.log(probs[0, np.arange(len(seq_v[0])), tgt_v[0]] + 1e-12).mean()
        USE_BF16 = old
        return float(l)

    # ★ checkpoint 恢复（resume）：如果有 ckpt 文件，从断点接着训
    #   ckpt 里存：参数 + AdamW 的 m/v + step（大模型 resume 必须带优化器状态，
    #   否则「从第 k 步接着训」等于重新预热 AdamW，曲线会断）
    import os
    # ★ checkpoint 文件名带 tokenizer 名：char(V=154) 和 bpe(V=159) 形状不同，不能共用
    CKPT = out(f"llama_ckpt_{TOKENIZER}.npz")
    start_step = 0
    if os.path.exists(CKPT):
        cz = np.load(CKPT)
        start_step = int(cz["step"]) + 1
        for k in params:
            params[k][...] = cz[f"param_{k}"]
            m[k][...] = cz[f"m_{k}"]
            v[k][...] = cz[f"v_{k}"]
        print(f"★ resume：从 step {start_step} 继续（已载入参数 + AdamW 状态）")

    for step in range(start_step, STEPS):
        # 一次参数更新 = ACCUM 个 microbatch 的梯度平均
        acc = {k: np.zeros_like(v_) for k, v_ in params.items()}
        for _ in range(ACCUM):
            # ★ batch：BATCH 条样本一起算（(B,T) 的形状，和大模型一样）
            seq, tgt = make_batch()
            loss, g = loss_and_grad(seq, tgt)
            add_grads(acc, flatten_grads(g))
        for k in acc:
            acc[k] /= ACCUM

        # 梯度裁剪：总 norm ≤ 5
        gn = grad_norm(acc)
        if gn > 5.0:
            s = 5.0 / gn
            for k in acc: acc[k] *= s
            gn = 5.0

        lr = lr_at(step)
        for k in params:
            gk = acc[k]
            m[k] = BETA1 * m[k] + (1 - BETA1) * gk
            v[k] = BETA2 * v[k] + (1 - BETA2) * (gk ** 2)
            # ★ bias correction 的指数用「参数更新次数」：resume 时仍从 step 续号 → 同一公式算
            bc1 = 1 - BETA1 ** (step + 1)
            bc2 = 1 - BETA2 ** (step + 1)
            mhat = m[k] / bc1
            vhat = v[k] / bc2
            # ★ weight decay 只在多维参数上（LLaMA/HF 的 no-decay group）
            wd_term = WD * params[k] if k in decay_keys else 0.0
            params[k] -= lr * (mhat / (np.sqrt(vhat) + EPS) + wd_term)

        if step % 300 == 0:
            vl = eval_loss()
            print(f"  step {step:4d}  loss = {loss:.4f}  val_loss = {vl:.4f}  "
                  f"lr = {lr:.5f}  |grad| = {gn:.2f}")

        # ★ 每 500 步存一次 checkpoint（可 resume）
        if (step + 1) % 500 == 0:
            ck = {"step": np.array(step)}
            for k in params:
                ck[f"param_{k}"] = params[k]
                ck[f"m_{k}"] = m[k]
                ck[f"v_{k}"] = v[k]
            np.savez(CKPT, **ck)

    print("训练完成。")

    # ===============================================================
    # 保存
    # ===============================================================
    # 输出路径：无参数 → out/llama_small.npz；给了裸文件名（如 bpe_lm.npz）→ out/bpe_lm.npz
    #           给了带目录的路径 → 就用它（显式指定）
    if len(sys.argv) > 1:
        outf = sys.argv[1] if os.path.dirname(sys.argv[1]) else out(sys.argv[1])
    else:
        outf = out("llama_small.npz")
    save = dict(E=E, NORM_FINAL=NORM_FINAL,
                meta=np.array([D, N_HEAD, N_KV, N_LAYER, H_FFN], dtype=np.int64))
    for li, L in enumerate(LAYERS):
        for k, v_ in L.items():
            save[f"L{li}_{k}"] = v_
    np.savez(outf, **save)
    print(f"\n已保存 → {outf}")
    print("  权重（分开存）:")
    print("   E", E.shape, " NORM_FINAL", NORM_FINAL.shape, " （weight tying：lm_head 用 E.T，不单独存）")
    for li in range(N_LAYER):
        print(f"   L{li}:", {k: LAYERS[li][k].shape for k in ["W_q", "W_k", "W_v", "W_o", "W_gate"]})
    print(f"  词表独立: {VOCAB_FILE}")

if __name__ == "__main__":
    main()
