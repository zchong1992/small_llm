# tiny-lm —— 从零跑一遍全流程

用 10 首诗训练一个 **LLaMA 式小模型**（结构跟大模型一致，只是规模小；纯 numpy，手写反向传播）。

**三段训练流水线**：

```
① pretrain（next-token 预训练） → ② SFT（指令微调） → ③ DPO（偏好对齐） → 推理
```

所有**生成物**（权重 / 词表 / checkpoint）都写到 `out/` 子目录；**代码**与**原始语料**在根目录。

---

## 目录

```
tiny-lm/
├── corpus.txt                 ← 原始语料：10 首诗（249 字）
├── sft.txt                    ← SFT 数据：指令（# 开头）→ 回复
├── bpe.py                     ← BPE tokenizer（学出来的词表）
├── vocab.py                   ← 词表工具 + out() 路径 helper + 特殊 token
│
├── 01_llama_small_train.py       ← ① pretrain       → out/llama_small.npz
├── 02_llama_small_sft.py         ← ② SFT            → out/llama_small_sft.npz
├── 03_llama_small_dpo.py         ← ③ DPO            → out/llama_small_dpo.npz
├── 07_llama_small_predict.py     ← 推理（读权重 → 生成）
│
├── 04_llama_small_gradcheck.py       ← 校验：手写反向 vs 数值差分
├── 05_llama_small_kvcheck.py         ← 校验：KV cache vs 整段重算
├── 06_llama_small_dpo_gradcheck.py   ← 校验：DPO 梯度 vs 数值差分
│
├── .venv/                     ← Python 虚拟环境（numpy）
└── out/                       ← ★ 生成物（跑完会有这些）
    ├── vocab.txt                   词表（char 级，含 <bos>/<eos>/<pad>）
    ├── bpe_vocab.json              BPE 词表（vocab + merges）
    ├── llama_small.npz             pretrain 权重
    ├── llama_small_sft.npz         SFT 权重
    ├── llama_small_dpo.npz         DPO 权重
    ├── bpe_lm.npz                  BPE 版 pretrain 权重
    ├── llama_ckpt_char.npz         训练 checkpoint（char 版，resume 用）
    └── llama_ckpt_bpe.npz          训练 checkpoint（bpe 版）
```

**编号 = 执行顺序**：`01` pretrain → `02` SFT → `03` DPO → `04/05/06` 三个校验 → `07` 推理。
（`vocab.py` / `bpe.py` 是被 `import` 的**公共模块**，没有编号；数字开头的文件 Python 的 `import` 语法不允许，所以用 `vocab.load_module("01_...py")` 加载 —— 见 `vocab.py`。）

每个 `.py` 是**独立可执行**的：

```bash
./.venv/bin/python <脚本>.py
```

---

## 准备（一次）

```bash
cd tiny-lm   # 进到本目录
```

**必须先进这个目录**：脚本用相对路径读 `corpus.txt` / `sft.txt`。

环境：`.venv` 里装了 numpy。若 `./.venv` 不存在：

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install numpy
```

> ⚠️ 别用系统 `python3`（没有 numpy，会报 `ModuleNotFoundError: No module named 'numpy'`）。
> 用 `./.venv/bin/python` 或先 `source .venv/bin/activate`。

---

## 从 out 为空开始：逐步生成

### Step 0 — 清空（或反正 out 不存在）

```bash
rm -rf out          # 想从零开始就删掉；本流程每一步都会自己 mkdir out
```

### Step 1 — pretrain（预训练，~38 秒）

```bash
./.venv/bin/python 01_llama_small_train.py
```

做什么：
- 读 `corpus.txt` → 扫出词表 → 写 `out/vocab.txt`（154 个 token，含 `<bos>/<eos>/<pad>`）
- 3000 步 next-token 训练：batch 4×32、bf16 混合精度、AdamW、warmup+cosine、
  梯度累积 2、梯度裁剪、每 300 步在 val 上算 loss、每 500 步存 checkpoint
- **产出**：`out/vocab.txt`、`out/llama_small.npz`、`out/llama_ckpt_char.npz`

看什么：
```
step    0  loss = 5.1240  val_loss = 5.0556  ...
step  300  loss = 0.0444  val_loss = 9.4330  ...
...
step 2700  loss = 0.0319  ...
已保存 → out/llama_small.npz
```
`loss` 5.12 → 0.0004 说明收敛；`val_loss` 停在 ~9.4 —— **正常**（语料只有 8 首诗训 + 1 首验，模型把 8 首背下来了 → 过拟合）。

### Step 2 — SFT（指令微调，~5 秒）

```bash
./.venv/bin/python 02_llama_small_sft.py
```

做什么：
- 读 `sft.txt` 的「指令 → 回复」对（8 条）
- 加载 Step 1 的 `out/llama_small.npz`（**不是随机初始化**）
- **只在 response 上算 loss**（prompt 的 label 设 -100，不贡献梯度）

**产出**：`out/llama_small_sft.npz`

看什么：`sft_loss 1.67 → 0.0002`

### Step 3 — DPO（偏好对齐，~4 秒）

```bash
./.venv/bin/python 03_llama_small_dpo.py
```

做什么：
- 读 6 条偏好对 (prompt, chosen, rejected)
- **π_ref = Step 2 的 `out/llama_small_sft.npz`（冻结）**；π 从它复制再训
- `loss = -log σ(β·(Δchosen − Δrejected))`，β=0.1

**产出**：`out/llama_small_dpo.npz`

看什么：
```
step    0  dpo_loss = 0.6931   ← 起点 π == π_ref → loss = log 2
...
=== DPO 效果 ===
  prompt='明月': Δchosen=-19.530  Δrejected=-91.683  ✓ chosen 更高
```
每条 `Δchosen > Δrejected` 就是 DPO 生效（chosen 被抬高，rejected 被压低）。

### Step 4 — 三个校验（改过反向 / cache / DPO 必跑）

```bash
./.venv/bin/python 04_llama_small_gradcheck.py       # 手写反向 vs 数值差分 → 1.07e-4 ✓
./.venv/bin/python 05_llama_small_kvcheck.py         # KV cache vs 整段重算 → 8.4e-15 ✓
./.venv/bin/python 06_llama_small_dpo_gradcheck.py   # DPO 梯度 vs 数值差分 → 5.4e-6 ✓
```

每个结尾都应有 `✅`。**不通过 = 公式/符号写错了**（例如 DPO 的符号最容易反）。

### Step 5 — 推理

```bash
# ① 用 pretrain 权重（默认 out/llama_small.npz + out/vocab.txt）
#    不给 --sample 时会打 T=0 / 0.5 / 1.0 / 2.0 的对比
./.venv/bin/python 07_llama_small_predict.py "床前明月光，" 20

# ② 用 SFT 权重（「听指令」）
./.venv/bin/python 07_llama_small_predict.py "明月" 16 --file out/llama_small_sft.npz

# ③ 用 DPO 权重
./.venv/bin/python 07_llama_small_predict.py "明月" 16 --file out/llama_small_dpo.npz

# ④ 调采样
./.venv/bin/python 07_llama_small_predict.py "床前明月光，" 20 --temp 0.8 --sample
./.venv/bin/python 07_llama_small_predict.py "床前明月光，" 20 --top_p 0.9 --sample
./.venv/bin/python 07_llama_small_predict.py "床前明月光，" 20 --top_k 3 --sample
```

看什么：
```
T=0.0  : 床前明月光，疑是地上霜。举头望明月，低头思故乡。
```
生成到 `。` 就停 —— 因为模型输出了 `<eos>`（**遇 `<eos>` 停止**是训练时加的文档级特殊 token 的效果）。

---

## （可选）Step 6 — BPE tokenizer 那条线

char 级是「扫语料」；BPE 是「学出来的 tokenizer」（跟大模型一致）。

```bash
./.venv/bin/python bpe.py                                  # 学 BPE → out/bpe_vocab.json
TOKENIZER=bpe ./.venv/bin/python 01_llama_small_train.py bpe_lm.npz   # → out/bpe_lm.npz
./.venv/bin/python 07_llama_small_predict.py "床前明月光，" 20 \
      --file out/bpe_lm.npz --vocab out/bpe_vocab.json
```

- `TOKENIZER` 环境变量切换 tokenizer（默认 `char`；`bpe` 用 `out/bpe_vocab.json`）
- BPE 词的 checkpoint 是 `out/llama_ckpt_bpe.npz`（跟 char 版分开，因为词表大小不同 154/159）

---

## 全部命令（复制粘贴版）

```bash
cd tiny-lm   # 进到本目录
rm -rf out

./.venv/bin/python 01_llama_small_train.py          # ① pretrain
./.venv/bin/python 02_llama_small_sft.py            # ② SFT
./.venv/bin/python 03_llama_small_dpo.py            # ③ DPO

./.venv/bin/python 04_llama_small_gradcheck.py      # 校验
./.venv/bin/python 05_llama_small_kvcheck.py
./.venv/bin/python 06_llama_small_dpo_gradcheck.py

./.venv/bin/python 07_llama_small_predict.py "床前明月光，" 20                                # pretrain
./.venv/bin/python 07_llama_small_predict.py "明月" 16 --file out/llama_small_sft.npz        # SFT
./.venv/bin/python 07_llama_small_predict.py "明月" 16 --file out/llama_small_dpo.npz        # DPO
```

---

## 产物 → 依赖关系（谁读谁）

```
corpus.txt ──► [1] 01_llama_small_train.py ──► out/vocab.txt
                                              out/llama_small.npz
                                                     │
sft.txt ──────► [2] 02_llama_small_sft.py ◄─────────────┘  → out/llama_small_sft.npz
                                                                    │
                       [3] 03_llama_small_dpo.py ◄─────────────────────┘  → out/llama_small_dpo.npz
                       （同时读 sft 权重当 π_ref）

[5] 07_llama_small_predict.py ◄── 读 out/llama_small*.npz + out/vocab.txt
```

## 常见坑

| 现象 | 原因 / 处理 |
|---|---|
| `No module named numpy` | 用了系统 `python3` → 换 `./.venv/bin/python` |
| `FileNotFoundError: corpus.txt` | 没 `cd tiny-lm`（脚本用相对路径） |
| 形状不匹配 / broadcast 报错 | 上次 tokenizer 的 checkpoint 残留 → 删 `out/llama_ckpt_char.npz`（或 `_bpe`）再跑 |
| 想重训 | 删 `out/` 再按 Step 1→3 跑 |
| `02_llama_small_sft.py` 报找不到权重 | 先跑 Step 1（`out/llama_small.npz` 不存在） |
| `03_llama_small_dpo.py` 报找不到权重 | 先跑 Step 2（`out/llama_small_sft.npz` 不存在） |

## 这是怎么「跟大模型一致」的

| 大模型 | 这里 |
|---|---|
| BPE tokenizer + `<bos>/<eos>/<pad>` | `bpe.py` / `out/vocab.txt`；文档级 `<bos>…<eos>`；推理遇 `<eos>` 停 |
| N 层 Transformer | `N_LAYER=2`；RMSNorm / GQA(4 Q / 2 KV) / RoPE / causal mask / SwiGLU / 残差 |
| weight tying | `lm_head = E.T` |
| bf16 混合精度 | `to_bf16()` 截断尾数 + fp32 累加 |
| 手写反向 | `loss_and_grad()`（`*gradcheck.py` 数值校验） |
| AdamW + warmup/cosine + 梯度累积 + 裁剪 | 同 |
| train/val、每 N 步 val loss | 8 首训 / 1 首验；`eval_loss()` 只前向 |
| checkpoint / resume | `out/llama_ckpt_char.npz`（参数 + AdamW m/v + step） |
| 三阶段：pretrain → SFT → DPO | `llama_small_train/sft/dpo.py` |
| SFT 的 loss mask（-100） | prompt 不算 loss，只对 response |
| DPO（π_ref 冻结） | `03_llama_small_dpo.py` |
| KV cache / temperature / top_k / top_p | `07_llama_small_predict.py`（`*kvcheck.py` 校验） |
