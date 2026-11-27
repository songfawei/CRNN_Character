"""数据集与增强。

标签沿用 ocrlab 数据管道的产物格式：`crops/xxx.jpg\t文本`，路径相对 data_dir。

增强只做「不改变字形语义」的操作：亮度、对比度、轻微旋转平移、模糊、噪声。
刻意不做弹性形变——点阵字符本来就笔断意连，形变过头会破坏点的位置关系。
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence, Tuple

import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from crnn.charset import Charset

IMG_W = 320
IMG_H = 48


def load_label_file(path: str | Path) -> List[Tuple[str, str]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        rows.append((parts[0], parts[1]))
    if not rows:
        raise ValueError(f"标签文件为空：{path}")
    return rows


def _augment(img: Image.Image, rng: random.Random) -> Image.Image:
    if rng.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.6, 1.5))
    if rng.random() < 0.8:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.6, 1.6))
    if rng.random() < 0.3:
        img = img.rotate(rng.uniform(-2.5, 2.5), resample=Image.BILINEAR,
                         fillcolor=127, expand=False)
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.2)))
    if rng.random() < 0.25:
        w, h = img.size
        dx, dy = rng.randint(-6, 6), rng.randint(-2, 2)
        img = img.transform((w, h), Image.AFFINE, (1, 0, dx, 0, 1, dy),
                            resample=Image.BILINEAR, fillcolor=127)
    return img


def _to_tensor(img: Image.Image) -> torch.Tensor:
    img = img.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    data = data.view(IMG_H, IMG_W, 3).permute(2, 0, 1).float()
    data = data / 255.0
    return (data - 0.5) / 0.5


class RecDataset(Dataset):
    def __init__(self, label_file: str | Path, data_dir: str | Path,
                 charset: Charset, training: bool = False, seed: int = 0):
        self.rows = load_label_file(label_file)
        self.data_dir = Path(data_dir)
        self.charset = charset
        self.training = training
        self._rng = random.Random(seed)

        missing = [r for r, _ in self.rows if not (self.data_dir / r).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} 个文件不存在，例如：{self.data_dir / missing[0]}"
            )
        dropped = [(r, t) for r, t in self.rows if not charset.encode(t)]
        if dropped:
            self.rows = [r for r in self.rows if r not in dropped]
            if not self.rows:
                raise ValueError("所有标签都无法编码（字符不在字符表内）")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        rel, text = self.rows[idx]
        img = Image.open(self.data_dir / rel).convert("RGB")
        if self.training:
            img = _augment(img, self._rng)
        return _to_tensor(img), torch.tensor(self.charset.encode(text), dtype=torch.long)


def collate_ctc(batch: Sequence):
    """拼成 CTC 需要的格式：图像堆叠、标签首尾相接、各自长度。"""
    imgs = torch.stack([b[0] for b in batch], dim=0)
    labels = [b[1] for b in batch]
    target_lengths = torch.tensor([len(t) for t in labels], dtype=torch.long)
    targets = torch.cat(labels) if labels else torch.zeros(0, dtype=torch.long)
    return imgs, targets, target_lengths
