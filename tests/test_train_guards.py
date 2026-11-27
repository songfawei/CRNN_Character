"""train.py 里的三个纯逻辑守卫：丢批策略、续训轮次、历史读取。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from crnn.train import load_history, should_drop_last, validate_resume_epochs


class DropLastTest(unittest.TestCase):
    def test_remainder_kept(self) -> None:
        """95 张配 batch 32 有余数 31：整批丢掉会白扔三分之一样本。"""
        self.assertFalse(should_drop_last(95, 32))

    def test_remainder_one_dropped(self) -> None:
        """余数 1 会让 BatchNorm 报错，只能丢。"""
        self.assertTrue(should_drop_last(97, 32))
        self.assertTrue(should_drop_last(129, 128))

    def test_exact_multiple(self) -> None:
        self.assertFalse(should_drop_last(96, 32))
        self.assertFalse(should_drop_last(128, 128))

    def test_smaller_than_batch(self) -> None:
        """数据量还没 batch 大时更不能丢，否则一个 batch 都没有。"""
        self.assertFalse(should_drop_last(95, 128))

    def test_single_sample(self) -> None:
        self.assertFalse(should_drop_last(1, 128))


class ResumeEpochsTest(unittest.TestCase):
    def test_enough_epochs(self) -> None:
        validate_resume_epochs(epochs=200, start_epoch=21)

    def test_exactly_one_more(self) -> None:
        validate_resume_epochs(epochs=21, start_epoch=21)

    def test_too_few_epochs_raises(self) -> None:
        """回归：--epochs 小于当前轮次时，原来会跑空循环还把 history 清空。"""
        with self.assertRaises(SystemExit) as ctx:
            validate_resume_epochs(epochs=20, start_epoch=21)
        self.assertIn("续训轮次不足", str(ctx.exception))


class LoadHistoryTest(unittest.TestCase):
    def test_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_history(Path(tmp) / "history.json"), [])

    def test_valid_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "history.json"
            rows = [{"epoch": 1, "acc": 0.1}, {"epoch": 2, "acc": 0.2}]
            p.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(load_history(p), rows)

    def test_corrupt_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "history.json"
            p.write_text("{not json", encoding="utf-8")
            self.assertEqual(load_history(p), [])

    def test_not_a_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "history.json"
            p.write_text('{"epoch": 1}', encoding="utf-8")
            self.assertEqual(load_history(p), [])


if __name__ == "__main__":
    unittest.main()
