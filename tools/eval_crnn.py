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


def _stem(rel: str) -> str:
    return Path(rel).stem.rsplit("_L", 1)[0]


def main() -> int:
    weight = sys.argv[1] if len(sys.argv) > 1 else "crnn_runs/full_v1/weights/best.pth"
    rec = TorchRecognizer(ROOT / weight if not Path(weight).is_absolute() else weight)

    clean_file = ROOT / "data" / "clean_stems.txt"
    clean = set(clean_file.read_text(encoding="utf-8").split()) if clean_file.exists() else set()
    data_dir = ROOT / "data" / "rec_dataset"

    groups = defaultdict(list)
    stems = set()
    for split in ("train.txt", "val.txt"):
        f = data_dir / split
        if not f.exists():
            continue
        tag = "训练集" if split.startswith("train") else "验证集"
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rel, gt = line.split("\t")
            stem = _stem(rel)
            stems.add(stem)
            pred, score = rec.predict(data_dir / rel)
            item = (Path(rel).name, pred, gt, score)
            groups[tag].append(item)
            groups["全部"].append(item)
            if stem in clean:
                groups[f"{tag}/干净"].append(item)

    # 干净清单按 stem 匹配；数据集换过之后它会静默失配，分组直接消失，
    # 容易被误读成「这批数据没有干净样本」，所以要显式提示。
    if clean and not (clean & stems):
        print(f"注意：data/clean_stems.txt 里 {len(clean)} 个 stem 与当前数据集 0 匹配，"
              f"「干净」分组不会出现。\n"
              f"      重跑 tools/check_edge_ink.py 可刷新该清单。\n")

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
