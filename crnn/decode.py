"""CTC 解码。

greedy（取每步最大）够用且最快；
beam search 只在边缘字符容易丢的场合有明显收益，先留接口。
"""

from __future__ import annotations

from typing import List, Sequence

import torch

from crnn.charset import Charset


def greedy_decode(log_probs: torch.Tensor, charset: Charset) -> List[str]:
    """log_probs: (B, T, C) → 文本列表。合并相邻重复，再删 blank。"""
    indices = log_probs.argmax(dim=2)          # B, T
    results: List[str] = []
    for seq in indices:
        prev = -1
        chars = []
        for idx in seq.tolist():
            if idx != prev and idx != 0:
                chars.append(idx)
            prev = idx
        results.append(charset.decode(chars))
    return results


def sequence_confidence(log_probs: torch.Tensor, charset: Charset) -> List[float]:
    """把「实际输出的那些字符」的概率连乘，作为整行置信度。

    不能直接用 argmax 的平均概率——那会把 blank 也算进去，
    而 blank 通常极自信，会把置信度抬得虚高。
    """
    probs = log_probs.exp()
    indices = log_probs.argmax(dim=2)
    out: List[float] = []
    for b, seq in enumerate(indices):
        prev = -1
        score = 1.0
        steps = 0
        for t, idx in enumerate(seq.tolist()):
            if idx != prev and idx != 0:
                score *= float(probs[b, t, idx])
                steps += 1
            prev = idx
        out.append(score ** (1.0 / steps) if steps else 0.0)
    return out


def edit_distance(a: str, b: str) -> int:
    """标准 Levenshtein，用于算字符错误率。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
