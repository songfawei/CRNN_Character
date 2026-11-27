"""eval_crnn 冒烟：改过默认权重与干净分组提示，至少要保证还能跑通。

顺带覆盖「干净清单与数据集不匹配时要出声」这条——按当前文件真实重叠情况断言，
所以无论清单是最新的还是过期的，这个测试都成立。
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "rec_dataset"
WEIGHT = ROOT / "crnn_runs" / "full_v1" / "weights" / "best.pth"


def _stems() -> set:
    out = set()
    for split in ("train.txt", "val.txt"):
        f = DATA / split
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                out.add(Path(line.split("\t")[0]).stem.rsplit("_L", 1)[0])
    return out


class EvalToolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (DATA / "train.txt").exists():
            raise unittest.SkipTest("缺少 data/rec_dataset/train.txt，跳过评估脚本测试")
        if not WEIGHT.exists():
            raise unittest.SkipTest(f"缺少权重 {WEIGHT.name}")

    def test_runs_and_reports_groups(self) -> None:
        proc = subprocess.run([sys.executable, "tools/eval_crnn.py"], cwd=ROOT,
                              env=dict(os.environ), capture_output=True, text=True,
                              timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
        self.assertIn("全部", proc.stdout)
        self.assertIn("验证集", proc.stdout)

    def test_clean_mismatch_warns(self) -> None:
        clean_file = ROOT / "data" / "clean_stems.txt"
        if not clean_file.exists():
            self.skipTest("没有 clean_stems.txt")
        clean = set(clean_file.read_text(encoding="utf-8").split())
        mismatch = bool(clean) and not (clean & _stems())

        proc = subprocess.run([sys.executable, "tools/eval_crnn.py"], cwd=ROOT,
                              capture_output=True, text=True, timeout=600)
        if mismatch:
            self.assertIn("不会出现", proc.stdout, "清单失配时必须提示，不能静默少一组")
        else:
            self.assertNotIn("不会出现", proc.stdout)


if __name__ == "__main__":
    unittest.main()
