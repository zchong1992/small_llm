#!/usr/bin/env python3
"""
词表（vocab）—— 独立的一等公民。

**词表不是学出来的**：它是从语料里「扫出来」的（出现过的字符 → 去重 → 排序 → 编号）。
但它是「模型文件」的一部分（和权重并列），所以**单独存一个文件**：

    vocab.txt     一行一个 token:  <id>\t<token>

train 和 predict 都从这**同一个文件**读 / 写词表（独立、可检查、可跨工具）。

用法：
    from vocab import build_vocab, save_vocab, load_vocab

    chars = build_vocab(corpus)        # 从语料扫 → 去重 → 排序
    save_vocab(chars, "vocab.txt")     # 存成独立文件
    chars, c2i, i2c = load_vocab("vocab.txt")   # 读回来（建 encode/decode 表）
"""

import os
import sys

# ===============================================================
# ★ 生成物目录：**训练/校验产生的所有文件都放 out/**（代码与数据分开）
#   out/vocab.txt  out/bpe_vocab.json  out/llama_small.npz …  out/llama_ckpt_*.npz
#   原始语料（corpus.txt / sft.txt）与代码留在根目录
# ===============================================================
OUT = "out"


def out(name):
    """把「生成物文件名」拼到 out/ 下（并确保目录存在）"""
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)

# ===============================================================
# ★ 特殊 token（大模型 tokenizer 的标配：BOS / EOS / PAD）
#    - BOS = begin-of-sequence：每条序列开头放它（「句子开始」）
#    - EOS = end-of-sequence  ：每条序列结尾放它（模型要学着「说完了」停）
#    - PAD = padding          ：batch 里短的序列用 pad 对齐
#    跟大模型（HF 的 bos_token_id/eos_token_id/pad_token_id）同一套概念
# ===============================================================
SPECIAL = ["<bos>", "<eos>", "<pad>"]


def build_vocab(corpus, add_special=True):
    """
    从语料「扫出」词表（这一步不涉及训练，没有「学」）：
        语料里出现过的字符 → 去重 → 排序 → 得到词表（按 id 顺序）
    再在末尾追加 SPECIAL（<bos>/<eos>/<pad>）三个特殊 token。
    """
    chars = sorted(set(corpus))
    if add_special:
        chars = chars + SPECIAL
    return chars


def save_vocab(chars, path="vocab.txt"):
    """
    把词表存成独立文件。格式（一行一个 token）：
        <id>\t<token>
    空白/换行等字符用 repr（加引号）表示，便于肉眼区分、不留歧义。
    """
    with open(path, "w", encoding="utf-8") as f:
        for i, c in enumerate(chars):
            tok = repr(c) if c in "\n\r\t" else c
            f.write(f"{i}\t{tok}\n")
    return path


def load_vocab(path="vocab.txt"):
    """
    从独立词表文件读回：返回 (tokens, c2i, i2c)
        tokens: list[str]，按 id 顺序（tokens[i] 就是 id=i 的 token）
        c2i   : token → id  （encode 表）
        i2c   : id → token  （decode 表）

    读的时候按「行号顺序」还原（== id），不依赖行里的 <id> 字段是否正确。

    ★ token 可能是多字符（如特殊 token <bos>），所以是 list 不是 str
      （以前用 ''.join 拼成字符串 → 多字符 token 会被拆开）
    """
    tokens = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            _, tok = line.split("\t", 1)          # id\t<token>
            if tok.startswith("'") and tok.endswith("'"):
                tok = eval(tok)                   # repr 过的换行/空白
            tokens.append(tok)

    c2i = {t: i for i, t in enumerate(tokens)}
    i2c = {i: t for t, i in c2i.items()}
    return tokens, c2i, i2c


# ===============================================================
# ★ import 带序号的脚本（01_xxx.py …）
#    Python 的 import 语法不允许「数字开头」的模块名（`import 01_xxx` 语法错），
#    所以用 importlib 按文件名加载。
# ===============================================================
def load_module(filename):
    """按文件名加载一个 .py（可带数字前缀，如 "01_llama_small_train.py"）

    ★ 缓存到 sys.modules：**同一个文件只加载一次**，多次调用返回同一个模块对象。
      （必须这样：多个脚本共用 01_train 的全局参数 E / LAYERS —— 若各加载一份，
        改的不是同一块内存，DPO 的 π_ref 会跟 π 分家。）
    """
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    name = os.path.splitext(os.path.basename(filename))[0]
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    # 单独跑：看看词表文件长什么样
    p = sys.argv[1] if len(sys.argv) > 1 else "vocab.txt"
    chars, c2i, i2c = load_vocab(p)
    print(f"{p}: {len(chars)} 个 token")
    for i in range(min(10, len(chars))):
        print(f"  {i}\t{chars[i]!r}")
