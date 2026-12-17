#!/usr/bin/env python3
"""
KV cache 一致性校验

原理：带 cache 的逐字前向，与「每次把整段重新算一遍」结果必须完全一样。
如果不一样，说明 cache 的拼装 / 位置 / mask 有 bug。

做法：
  1) 用 training 的 forward() 对整段算 logits（这是「不带 cache」的基准）
  2) 用 predict 的 forward_step() 先吃前缀 + 逐字续 cache，把每一步的
     logits[-1] 收集起来
  3) 逐个位置比较 —— 应该一致（≤1e-9）
"""
import numpy as np
from vocab import load_module
tr = load_module("01_llama_small_train.py")
pr = load_module("07_llama_small_predict.py")

# 数值校验用 fp32（bf16 的截断会让「一致性」判定失真）；校验完业务代码里仍用 bf16
tr.USE_BF16 = False
pr.USE_BF16 = False

from vocab import out
model = pr.load_model(out("llama_small.npz"), out("vocab.txt"))

# 取一段 10 个字的 prompt
prompt = "床前明月光，疑是地上"
ids = [model["c2i"][c] for c in prompt if c in model["c2i"]]
n = len(ids)
print(f"prompt={prompt!r} ({n} 字)")

# ---- 基准：训练脚本的 forward（整段一次算，无 cache）----
# 训练脚本用的是它自己全局的参数（E / LAYERS / ...），需要搬进来
tr.E[:] = model["E"]
tr.NORM_FINAL[:] = model["NORM_FINAL"]
# （weight tying：不再有独立 LM_HEAD，lm_head 用 E.T）
for li in range(tr.N_LAYER):
    for k in tr.LAYERS[li]:
        tr.LAYERS[li][k][:] = model["layers"][li][k]
assert (tr.D, tr.N_HEAD, tr.N_KV, tr.N_LAYER, tr.H_FFN) == \
       (model["D"], model["N_HEAD"], model["N_KV"], model["N_LAYER"], model["H_FFN"])

base_logits, _ = tr.forward(np.array([ids]))   # (1,n,V)  batch 版；基准
base_logits = base_logits[0]

# ---- 带 cache：先整段吃一次（建 cache），再逐字续 ----
cache = None
got = []
fed = []        # 记录「每步喂进去的 token」
logits, cache = pr.forward_step(model, ids, 0, kv_cache=None)
got.append(logits)                        # 第 0 批：n 个位置的全量 logits

# 继续编 3 个字：每步用 argmax 选下一个，只喂 1 个 token（用 cache）
for step in range(3):
    nxt = int(np.argmax(got[-1][-1]))     # 由当前 logits 选下一个字
    fed.append(nxt)                       # 记下「喂进去的是谁」
    pos = n + step
    logits, cache = pr.forward_step(model, [nxt], pos, kv_cache=cache)
    got.append(logits)

# ---- 比较 ----
# 前 n 个位置：base_logits vs got[0]
d0 = np.abs(base_logits - got[0]).max()
print(f"前缀 n={n} 位置 logits 最大差 = {d0:.3e}")

# 续的 3 个位置：整段重算的基准序列 = 原 prompt + 那 3 个「喂进去的 token」
all_ids = list(ids) + fed
base_all, _ = tr.forward(np.array([all_ids]))  # batch 版整段重算
base_all = base_all[0]
cac_all = np.concatenate([got[0]] + got[1:], axis=0)   # (n+3, V)
d1 = np.abs(base_all - cac_all).max()
print(f"整段 n+{len(fed)} 位置 logits 最大差 = {d1:.3e}")

worst = max(d0, d1)
print(f"\n最大差 = {worst:.3e}")
if worst < 1e-6:
    print("✅ KV cache 与整段重算完全一致（位置/cache 拼装/mask 都对）")
else:
    print("❌ KV cache 结果与整段重算不一致 → 有 bug")
