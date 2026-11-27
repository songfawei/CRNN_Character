"""像素级判定：图像左右边缘是否存在字符笔画残留。

为什么不信标注：贴边字符被切掉后往往**根本没被标注**，
于是「末字符框距边界 15px」看起来很正常，实际上后面还有半个字。
只有看像素才知道真相。

背景色用左上角小块估计（采集图背景均匀，角上不会有字）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "标注数据集" / "img"
STRIP = 6          # 检查左右各 6px
THRESH = 40        # 与背景的灰度差超过它算「笔画」
INK_RATIO = 0.03   # 条带里超过 3% 的像素是笔画，判为有残留


def edge_ink(path: Path):
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    bg = float(np.median(a[:12, :12]))
    left = a[:, :STRIP]
    right = a[:, -STRIP:]
    lr = float((np.abs(left - bg) > THRESH).mean())
    rr = float((np.abs(right - bg) > THRESH).mean())
    return lr, rr


def main() -> int:
    files = sorted(p for p in IMG.glob("*.jpg"))
    left_bad, right_bad, clean = [], [], []
    for p in files:
        lr, rr = edge_ink(p)
        if lr > INK_RATIO:
            left_bad.append((p.stem, lr))
        if rr > INK_RATIO:
            right_bad.append((p.stem, rr))
        if lr <= INK_RATIO and rr <= INK_RATIO:
            clean.append(p.stem)

    n = len(files)
    print(f"总图片 {n} 张")
    print(f"左侧有笔画残留: {len(left_bad)} ({len(left_bad)/n:.0%})")
    print(f"右侧有笔画残留: {len(right_bad)} ({len(right_bad)/n:.0%})")
    print(f"两侧都干净:     {len(clean)} ({len(clean)/n:.0%})")

    print("\n右侧残留最严重的前 8 张：")
    for name, ratio in sorted(right_bad, key=lambda x: -x[1])[:8]:
        print(f"  {ratio:6.1%}  {name}")

    print("\n两侧都干净的样本（前 20）：")
    for name in clean[:20]:
        print(f"  {name}")

    out = ROOT / "data" / "clean_stems.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(clean) + "\n", encoding="utf-8", newline="\n")
    print(f"\n干净样本清单已写入：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
