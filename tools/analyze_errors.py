"""分析验证集上的错误分布，定位还差的那 1%。

关注三件事：
1. 错误发生在第几个字符（首/中/尾）
2. 哪些字符互相混淆
3. 错误的置信度分布（高置信错误最危险，不会触发人工复核）
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crnn.infer import OnnxRecognizer, TorchRecognizer  # noqa: E402


def first_diff(gt: str, pred: str) -> tuple[int, str, str]:
    for i in range(max(len(gt), len(pred))):
        a = gt[i] if i < len(gt) else "<空>"
        b = pred[i] if i < len(pred) else "<空>"
        if a != b:
            return i, a, b
    return -1, "", ""


def main() -> int:
    onnx = ROOT / "crnn_runs/full_v1/model.onnx"
    rec = (OnnxRecognizer(onnx) if onnx.exists()
           else TorchRecognizer(ROOT / "crnn_runs/full_v1/weights/best.pth"))

    data_dir = ROOT / "data/rec_dataset"
    rows = [line.split("\t") for line in
            (data_dir / "val.txt").read_text(encoding="utf-8").splitlines() if "\t" in line]
    print(f"验证集 {len(rows)} 条，识别中……")

    wrong = []
    for i, (rel, gt) in enumerate(rows):
        pred, score = rec.predict(data_dir / rel)
        if pred != gt:
            wrong.append((Path(rel).name, gt, pred, score))
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(rows)}")

    n = len(rows)
    acc = (n - len(wrong)) / n if n else 0
    print(f"\n准确率 {acc:.2%}（{n - len(wrong)}/{n}），错误 {len(wrong)} 条")

    pos = Counter()
    confuse = Counter()
    end_wrong = 0
    for _, gt, pred, _ in wrong:
        idx, a, b = first_diff(gt, pred)
        if idx >= 0:
            pos[idx] += 1
            confuse[(a, b)] += 1
        if gt and pred and gt[-1] != pred[-1]:
            end_wrong += 1

    print(f"\n错误位置分布（第几个字符出错）：")
    for idx, cnt in pos.most_common(8):
        print(f"  第 {idx + 1} 位: {cnt} 次")

    print(f"\n末尾字符出错: {end_wrong}/{len(wrong)}"
          f"（{end_wrong / max(1, len(wrong)):.0%}）")

    print(f"\n字符混淆 Top 10（真值 → 预测）：")
    for (a, b), cnt in confuse.most_common(10):
        print(f"  {a!r} → {b!r}  x{cnt}")

    if wrong:
        high = [w for w in wrong if w[3] >= 0.9]
        print(f"\n高置信(≥0.9)错误 {len(high)}/{len(wrong)} 条 —— 这些不会触发人工复核：")
        for name, gt, pred, score in high[:10]:
            print(f"  {score:.3f}  {name[:44]:46} pred={pred:<14} gt={gt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
