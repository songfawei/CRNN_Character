"""续训的两个坑，端到端复现（会真的跑 1 个 epoch，约十几秒）。

1. --epochs 不大于当前轮次：原来会空跑循环、还把 history.json 覆写成 []；
2. 正常续训：原来 history 从零开始，前面几轮曲线被冲掉。
用临时目录里合成的小权重驱动，不碰 crnn_runs/。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from crnn.charset import Charset
from crnn.dataset import load_label_file
from crnn.model import build_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "rec_dataset"


def _write_ckpt(path: Path, charset: Charset, epoch: int) -> None:
    """造一个「旧版」权重：没有 lr 字段，也没有 optimizer。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": build_model(charset.num_classes).state_dict(),
        "charset": charset.chars,
        "epoch": epoch,
        "acc": 0.5,
        "best_acc": 0.5,
        "best_epoch": epoch,
    }, path)


class ResumeIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (DATA / "train.txt").exists():
            raise unittest.SkipTest("缺少 data/rec_dataset/train.txt，跳过续训集成测试")

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)
        rows = load_label_file(DATA / "train.txt")
        self.charset = Charset.from_texts([t for _, t in rows])
        _write_ckpt(self.run_dir / "weights" / "last.pth", self.charset, epoch=5)

        self.history_path = self.run_dir / "history.json"
        self.history = [{"epoch": i, "loss": 1.0, "acc": 0.1 * i, "cer": 0.5}
                        for i in range(1, 6)]
        self.history_path.write_text(json.dumps(self.history), encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, epochs: int) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "crnn.train",
             "--resume", str(self.run_dir / "weights" / "last.pth"),
             "--epochs", str(epochs), "--workers", "0", "--batch", "128"],
            cwd=ROOT, env=dict(os.environ, CRNN_NO_PAUSE="1"),
            capture_output=True, text=True, timeout=600)

    def test_charset_without_needed_chars_is_rejected(self) -> None:
        """字符表缺字时必须报错退出，而不是把标签悄悄削短后继续训练。"""
        _write_ckpt(self.run_dir / "weights" / "last.pth",
                    Charset(list("01234")), epoch=1)
        proc = self._run(2)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("不在字符表中", out)
        self.assertNotIn("开始训练", out, "校验必须发生在训练之前")

    def test_reject_when_epochs_not_greater(self) -> None:
        proc = self._run(5)
        out = proc.stdout + proc.stderr
        self.assertNotEqual(proc.returncode, 0, "轮次不足时必须失败退出")
        self.assertIn("续训轮次不足", out)
        # 这是关键：不能把已有历史清空
        self.assertEqual(json.loads(self.history_path.read_text(encoding="utf-8")),
                         self.history)
        self.assertNotIn("训练结束", out)

    def test_resume_appends_history(self) -> None:
        proc = self._run(6)
        self.assertEqual(proc.returncode, 0,
                         proc.stdout[-1500:] + proc.stderr[-1500:])
        self.assertIn("续训：从 epoch 6 开始", proc.stdout)
        # 旧版权重没有 lr，不能静默按配置值重开余弦
        self.assertIn("警告：权重里没有 lr 记录", proc.stdout)

        hist = json.loads(self.history_path.read_text(encoding="utf-8"))
        self.assertEqual([h["epoch"] for h in hist], [1, 2, 3, 4, 5, 6])
        self.assertEqual(hist[:5], self.history, "旧记录应原样保留")


if __name__ == "__main__":
    unittest.main()
