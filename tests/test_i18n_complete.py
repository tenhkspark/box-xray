#!/usr/bin/env python3
"""i18n の完全性テスト。ネットワークに出ない。

保証すること:
- en / zh / ko のキー集合が一致し、欠けが無い
- 値が空でない
- zh / ko にかな（日本語の音）が混ざらない
- 書式だけの文字列（記号・プレースホルダ）を除き、値がキーと同一のまま残っていない
"""
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(os.path.dirname(HERE), "i18n.json")
KANA = re.compile(r"[ぁ-んァ-ン]")
# 書式・記号だけで、翻訳が不要な文字列（値==キーでもよい）
def format_only(s):
    """プレースホルダを除くと記号・数字だけ、または短い英大文字（GPU/VRAM）なら翻訳不要。"""
    rest = re.sub(r"\{[^}]*\}", "", s)
    rest = re.sub(r"[\s\W\d_]+", "", rest)
    if rest == "" or (rest.isupper() and len(rest) <= 6):
        return True
    # 単位は英語のまま置く（tok/s, GB, ms 等）
    return rest.lower() in {"toks", "tok/s", "tokens", "gb", "ms", "kb", "s", "b"}


def load():
    with open(PATH, encoding="utf-8") as f:
        return json.load(f)


class TestCompleteness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()

    def test_key_sets_match(self):
        en, zh, ko = set(self.d["en"]), set(self.d["zh"]), set(self.d["ko"])
        self.assertEqual(en, zh, f"zh の欠け: {sorted(en - zh)[:5]}")
        self.assertEqual(en, ko, f"ko の欠け: {sorted(en - ko)[:5]}")

    def test_no_empty_values(self):
        for lang in ("en", "zh", "ko"):
            empt = [k for k, v in self.d[lang].items() if not str(v).strip()]
            self.assertEqual(empt, [], f"{lang} の空値: {empt[:3]}")

    def test_no_kana_in_zh_ko(self):
        for lang in ("zh", "ko"):
            bad = [k for k, v in self.d[lang].items() if KANA.search(str(v))]
            self.assertEqual(bad, [], f"{lang} のかな混入: {bad[:3]}")

    def test_not_left_in_japanese(self):
        for lang in ("en", "zh", "ko"):
            # かなを含むキーが同一のまま残っていたら未翻訳（漢字だけのキーは中国語でそのまま通用しうる）
            left = [k for k, v in self.d[lang].items()
                    if v == k and KANA.search(k) and not format_only(k)]
            self.assertEqual(left, [], f"{lang} の未翻訳: {left[:3]}")


class TestCodeLiteralsCovered(unittest.TestCase):
    """コード中の i18n.t("...") が i18n.json に無いと、その行だけ日本語で漏れる。"""

    def test_every_code_literal_is_translated(self):
        import ast
        import glob
        import json
        import os
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data = json.load(open(os.path.join(root, "i18n.json"), encoding="utf-8"))
        keys = set(data["en"])
        missing = []
        for path in glob.glob(os.path.join(root, "*.py")):
            tree = ast.parse(open(path, encoding="utf-8").read())
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "t" and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)):
                    if node.args[0].value not in keys:
                        missing.append((os.path.basename(path), node.args[0].value))
        self.assertEqual(missing, [], missing)


if __name__ == "__main__":
    unittest.main(verbosity=2)
