"""CRNN 全面评估：区分训练集/验证集、干净/贴边，给出分组准确率。

为什么分开看：验证集是模型没见过的，才是真实泛化能力；
训练集上的数字只能说明拟合程度。
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from crnn.infer import TorchRecognizer  # noqa: E402


def main() -> int:
    weight = sys.argv[1] if len(sys.argv) > 1 else "crnn_runs/exp1/best.pth"
    rec = TorchRecognizer(ROOT / weight if not Path(weight).is_absolute() else weight)

    clean = set((ROOT / "data" / "clean_stems.txt").read_text(encoding="utf-8").split())
    data_dir = ROOT / "data" / "rec_dataset"

    groups = defaultdict(list)
    for split in ("train.txt", "val.txt"):
        f = data_dir / split
        if not f.exists():
            continue
        tag = "训练集" if split.startswith("train") else "验证集"
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rel, gt = line.split("\t")
            stem = Path(rel).stem.rsplit("_L", 1)[0]
            pred, score = rec.predict(data_dir / rel)
            item = (Path(rel).name, pred, gt, score)
            groups[tag].append(item)
            groups["全部"].append(item)
            if stem in clean:
                groups[f"{tag}/干净"].append(item)

    total_all = len(groups["全部"])
    for name in ("全部", "训练集", "验证集", "验证集/干净", "训练集/干净"):
        items = groups.get(name)
        if not items:
            continue
        ok = sum(1 for i in items if i[1] == i[2])
        print(f"{name:<12} {ok:>4}/{len(items):<4} = {ok/len(items):6.2%}")

    val = groups.get("验证集", [])
    wrong = [i for i in val if i[1] != i[2]]
    if wrong:
        print(f"\n验证集错误明细（{len(wrong)} 条）：")
        for name, pred, gt, score in wrong:
            print(f"  {name[:40]:42} pred={pred:<13} gt={gt:<13} {score:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
