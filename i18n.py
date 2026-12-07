"""i18n — 出力の言語を切り替える。日本語の原文をキーにした対訳表を使う。

言語の決め方（優先順）:
  1. 各CLIの --lang
  2. 環境変数 CLAIM_XRAY_LANG
  3. LANG / LC_ALL（ja_* → ja, zh_* → zh, ko_* → ko, それ以外 → en）

対訳が無い文字列は日本語のまま返す（黙って英語に化けない）。
"""
import json
import os

LANGS = ("ja", "en", "zh", "ko")
NAMES = {"ja": "日本語", "en": "English", "zh": "中文", "ko": "한국어"}

_HERE = os.path.dirname(os.path.abspath(__file__))
_TABLE = None
LANG = "ja"


def _load():
    global _TABLE
    if _TABLE is not None:
        return _TABLE
    _TABLE = {}
    path = os.path.join(_HERE, "i18n.json")
    try:
        with open(path, encoding="utf-8") as f:
            _TABLE = json.load(f)
    except OSError:
        _TABLE = {}
    return _TABLE


def detect(cli_lang=None):
    """--lang > CLAIM_XRAY_LANG > LANG/LC_ALL の順で決める。"""
    raw = (cli_lang or os.environ.get("CLAIM_XRAY_LANG")
           or os.environ.get("LC_ALL") or os.environ.get("LANG") or "")
    low = raw.strip().lower()
    if not low:
        return "ja"  # 言語の手掛かりが無い環境（macOSの非対話シェル等）は原文の言語
    for code in LANGS:
        if low == code or low.startswith(code + "_") or low.startswith(code + "-"):
            return code
    if low.startswith("ja"):  # japanese
        return "ja"
    if low.startswith(("zh", "cn")):
        return "zh"
    if low.startswith(("ko", "kr")):
        return "ko"
    return "en"


def set_lang(code):
    global LANG
    LANG = code if code in LANGS else detect(code)


def t(s):
    """日本語の原文 s を現在の言語に訳す。無ければ原文を返す。"""
    if LANG == "ja" or not s:
        return s
    table = _load().get(LANG) or {}
    return table.get(s, s)


def preset(argv):
    """--help の表示言語も切り替えたいので、argparse の前に argv を走査して決める。"""
    for i, a in enumerate(argv):
        if a == "--lang" and i + 1 < len(argv):
            set_lang(argv[i + 1])
            return
        if a.startswith("--lang="):
            set_lang(a.split("=", 1)[1])
            return
    set_lang(None)


def add_lang_arg(ap, default_help="output language: ja / en / zh / ko"):
    ap.add_argument("--lang", choices=list(LANGS), default=None, help=default_help)