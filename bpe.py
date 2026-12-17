#!/usr/bin/env python3
"""
BPE（Byte-Pair Encoding）tokenizer —— 大模型真正用的分词方式

★ 和之前 vocab.py 的「扫字符」的区别：
   vocab.py（字符级）：word 表 = 语料里出现过的字（不叫"学"，是"扫"）
   BPE（本文件）    ：**学出来的词表** —— 反复找「出现最多的相邻 token 对」，
                      把它合并成一个新 token，直到词表满（或没有可合并的）

这是 GPT / LLaMA / 几乎所有大模型的做法（BPE / SentencePiece / tiktoken）。

★ 为什么大模型不直接用字符级：
   字符级词表太大（中文几千字）、序列太长；BPE 把常见片段合成一个 token，
   序列更短、词表可控，且**没见过的新词也能拼出来**（字符都在词表里）。

BPE 学习算法（跟大模型一致）：
   1. 初始：词表 = 所有单字符
   2. 循环：统计语料里「相邻 token 对」出现次数 → 选最高频的 → 合并成 1 个新 token
   3. 重复直到达到目标词表大小

encode（分词）：按「学出来的合并规则」按顺序 apply（merges）
decode：把 token id 拼回文本

用法：
    ./.venv/bin/python bpe.py            # 训练 BPE → bpe_vocab.json，并演示 encode/decode
"""

import json
import sys
from collections import Counter

# ===============================================================
# 1. BPE 学习（training the tokenizer —— 这一步就是大模型的 "train tokenizer"）
# ===============================================================
def train_bpe(corpus, vocab_size=200, verbose=False):
    """
    从语料学 BPE 词表。
    返回: (merges, token_to_id, id_to_token)
      merges: [(a, b), ...]  按学习顺序的合并规则
    """
    # ① 初始 token = 字符（用「单个字」作为最小单位；真实 BPE 是字节级，
    #    这里用「字」是因为中文语料按字更自然，流程一样）
    chars = sorted(set(corpus))
    tok2id = {c: i for i, c in enumerate(chars)}
    id2tok = list(chars)
    merges = []

    # ★ 追加特殊 token（<bos>/<eos>/<pad>）—— 跟 vocab.py 同一套
    from vocab import SPECIAL
    for s in SPECIAL:
        tok2id[s] = len(id2tok)
        id2tok.append(s)

    # ② 把语料拆成 token list（初始为字符）
    seq = list(corpus)

    while len(id2tok) < vocab_size:
        # 统计相邻 token 对
        pairs = Counter()
        for i in range(len(seq) - 1):
            pairs[(seq[i], seq[i + 1])] += 1
        if not pairs:
            break
        (a, b), cnt = pairs.most_common(1)[0]
        if cnt < 2:                     # 没有出现 ≥2 次的对 → 停止
            break

        # ③ 合并：把 (a, b) 换成一个新 token
        new_tok = a + b
        merges.append((a, b))
        tok2id[new_tok] = len(id2tok)
        id2tok.append(new_tok)
        if verbose:
            print(f"  merge {len(merges):3d}: {a!r} + {b!r} -> {new_tok!r} (count={cnt})")

        # 在 seq 里执行这次合并
        new_seq = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                new_seq.append(new_tok)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        seq = new_seq

    return merges, tok2id, id2tok


# ===============================================================
# 2. encode / decode（用学出来的 merges）
# ===============================================================
def encode(text, merges, tok2id):
    """按学习顺序 apply 合并规则 → 返回 token id 列表"""
    seq = list(text)
    # 每一步合并：把 seq 里出现的 (a,b) 换成 a+b（跟训练时同一顺序）
    for a, b in merges:
        new_seq = []
        i = 0
        while i < len(seq):
            if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                new_seq.append(a + b)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        seq = new_seq
    return [tok2id[s] for s in seq if s in tok2id]


def decode(ids, id2tok):
    return "".join(id2tok[i] for i in ids)


# ===============================================================
# 3. 存档（tokenizer 是大模型的独立文件，和权重分开）
# ===============================================================
def save_bpe(path, merges, tok2id, id2tok):
    """存成 json（大模型里叫 tokenizer.json / tokenizer_config）"""
    obj = {
        "vocab_size": len(id2tok),
        "vocab": {t: i for t, i in tok2id.items()},
        "merges": [[a, b] for a, b in merges],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def load_bpe(path):
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    tok2id = obj["vocab"]
    id2tok = [None] * obj["vocab_size"]
    for t, i in tok2id.items():
        id2tok[i] = t
    merges = [tuple(x) for x in obj["merges"]]
    return merges, tok2id, id2tok


if __name__ == "__main__":
    corpus = open("corpus.txt", encoding="utf-8").read().strip()
    print(f"语料 {len(corpus)} 字")

    VOCAB_SIZE = 300        # 目标词表大小（字符级是 151 → BPE 学到 300）
    print(f"\n训练 BPE（目标 vocab_size={VOCAB_SIZE}）…")
    merges, tok2id, id2tok = train_bpe(corpus, vocab_size=VOCAB_SIZE, verbose=False)
    print(f"  → 学到 {len(id2tok)} 个 token，{len(merges)} 条 merge 规则")

    from vocab import out as _out
    _p = _out("bpe_vocab.json")
    save_bpe(_p, merges, tok2id, id2tok)
    print(f"  已保存 → {_p}（tokenizer 独立文件）")

    # ---- 演示：encode/decode 是否可逆 ----
    print("\n=== encode / decode ===")
    for text in ["床前明月光，疑是地上霜。", "白日依山尽，", "明月", "举头望明月"]:
        ids = encode(text, merges, tok2id)
        back = decode(ids, id2tok)
        print(f"  {text!r} → {len(ids)} 个 token → decode={back!r} {'✓' if back == text else '❌'}")

    # ---- 对比：字符级 vs BPE 的序列长度 ----
    print("\n=== 序列长度对比（越短越好）===")
    for text in ["床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]:
        chars = list(text)
        b = encode(text, merges, tok2id)
        print(f"  {text!r}:  字符级 {len(chars)} 个 → BPE {len(b)} 个（压缩 {len(chars)/len(b):.1f}×）")
        print(f"     BPE tokens: {[id2tok[i] for i in b]}")
