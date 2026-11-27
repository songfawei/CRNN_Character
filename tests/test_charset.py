"""字符表覆盖校验：encode() 静默跳过表外字符，这层校验必须挡在前面。"""

from __future__ import annotations

import unittest

from crnn.charset import Charset, missing_chars


class MissingCharsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.digits = Charset(list("0123456789"))

    def test_all_covered(self) -> None:
        self.assertEqual(missing_chars(["65405347200", "123"], self.digits), [])

    def test_reports_letters(self) -> None:
        self.assertEqual(missing_chars(["6A0428000T"], self.digits), ["A", "T"])

    def test_dedup_and_sort(self) -> None:
        texts = ["AB1", "B1", "A1"]
        self.assertEqual(missing_chars(texts, self.digits), ["A", "B"])

    def test_empty_input(self) -> None:
        self.assertEqual(missing_chars([], self.digits), [])

    def test_truncation_is_why_we_check(self) -> None:
        """校验存在的理由：表外字符会被悄悄吃掉，标签变短而不报错。"""
        charset = self.digits
        self.assertEqual(charset.decode(charset.encode("6A0428000T")), "60428000")
        self.assertEqual(missing_chars(["6A0428000T"], charset), ["A", "T"])


if __name__ == "__main__":
    unittest.main()
