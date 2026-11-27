"""字符表：idx 0 固定给 CTC 的 blank，字符从 1 开始。

训练和推理必须用同一份字符表，所以持久化成 JSON，而不是每次从数据重算。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence

BLANK = 0


def sort_key(ch: str):
    if ch.isdigit():
        return (0, ch)
    if "A" <= ch <= "Z":
        return (1, ch)
    if "a" <= ch <= "z":
        return (2, ch)
    return (3, ch)


class Charset:
    def __init__(self, chars: Sequence[str]):
        if not chars:
            raise ValueError("字符表不能为空")
        self.chars: List[str] = list(chars)
        self._c2i = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def from_texts(cls, texts: Iterable[str], extra: str = "") -> "Charset":
        seen = {}
        for t in texts:
            for ch in t:
                if ch.strip():
                    seen.setdefault(ch, True)
        for ch in extra or "":
            if ch.strip():
                seen.setdefault(ch, True)
        return cls(sorted(seen, key=sort_key))

    @classmethod
    def from_dict_file(cls, path: str | Path) -> "Charset":
        chars = [line.rstrip("\n") for line in Path(path).read_text(encoding="utf-8").splitlines()]
        return cls([c for c in chars if c and c != " "])

    @property
    def num_classes(self) -> int:
        """含 blank 的总类别数。"""
        return len(self.chars) + 1

    def encode(self, text: str) -> List[int]:
        """未知字符直接跳过（与 PP-OCR 行为一致），不报错中断。"""
        return [self._c2i[ch] for ch in text if ch in self._c2i]

    def decode(self, indices: Iterable[int]) -> str:
        out = []
        for i in indices:
            if i == BLANK:
                continue
            if 0 < i <= len(self.chars):
                out.append(self.chars[i - 1])
        return "".join(out)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"chars": self.chars}, ensure_ascii=False, indent=2),
                        encoding="utf-8", newline="\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Charset":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["chars"])


def missing_chars(texts: Iterable[str], charset: Charset) -> List[str]:
    """返回 texts 中出现、但字符表里没有的字符（去重排序）。

    encode() 遇到表外字符是静默跳过的，训练时会把标签悄悄削短
    （'6A0428000T' 用数字表编码就变成 '60428000'），loss 好看但学的是错文本。
    所以在建数据集之前用这个函数做一次覆盖校验，把问题挡在前面。
    """
    known = set(charset.chars)
    return sorted({ch for t in texts for ch in t if ch and ch not in known})
