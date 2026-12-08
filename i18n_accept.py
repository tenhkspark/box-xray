#!/usr/bin/env python3
"""多言語出力の受入テスト（ネットワークを使う。リリース前に手で回す）。

実在のソース（NVIDIA / Qwen / DeepSeek / MiniMax / GLM / X投稿 / MiaAI）を
ja・en・zh・ko の4言語で判定し、次を機械で確かめる。

1. ツール生成の列（reason）に、その言語の禁止文字が無い
   - en: CJK（漢字・かな）0
   - zh: かな 0
   - ko: かな 0 / 漢字 0
2. 判定（verdict）の並びが4言語で完全一致（翻訳の揺れで判定が変わらない）
3. 数値トークンが4言語で一致
4. 引用列は4言語で不変（原文のまま）
5. 行数が一致、未展開の `{...}` が残らない
6. 表（shortlist）が言語ごとに7列で崩れない

並列は4（ローカル板の並列上限に合わせる）。ネットワークは読み取りのみ。
"""
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = HERE  # リポジトリ直下で実行する
LANGS = ["ja", "en", "zh", "ko"]
WORKERS = 4

KANA = re.compile(r"[ぁ-んァ-ン]")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
NUM = re.compile(r"\d[\d,\.]*")
PLACEHOLDER = re.compile(r"\{[a-zA-Z_][^}]*\}")

SOURCES = [
    ("nvidia_hf", "https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4"),
    ("nvidia_gh", "https://github.com/NVIDIA/TensorRT-LLM"),
    ("qwen_hf", "https://huggingface.co/Qwen/Qwen4-35B-A3B"),
    ("qwen_gh", "https://github.com/QwenLM/Qwen3"),
    ("deepseek_hf", "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017"),
    ("deepseek_gh", "https://github.com/deepseek-ai/DeepSeek-V3"),
    ("minimax_hf", "https://huggingface.co/MiniMaxAI/MiniMax-M2"),
    ("glm_hf", "https://huggingface.co/zai-org/GLM-4.5"),
    ("glm_gh", "https://github.com/zai-org/GLM-4.5"),
    ("miaai_ds", "https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-One-DGX-Spark"),
    ("miaai_agents", "https://github.com/MiaAI-Lab/Agents-A1_vs_Qwen3.6-35B_tools_eval"),
]

X_POST = """Qwen 4 35B now writes code at over 180 tok/s on a single DGX Spark. Same model, six engines, one stream at a time. Basalt writes code 2.2x faster than llama.cpp. The quality doesn't change: 46 to 52 of my 75 hard reasoning tasks, and every gap is within the noise. Fine print: one stream, thinking off, 2,048-token replies. Each engine runs its recipe's drafter (DFlash2 or the model's own MTP head)."""


def i18n_labels():
    with open(os.path.join(TOOL, "i18n.json"), encoding="utf-8") as f:
        d = json.load(f)
    rev = {}
    for lang in ("en", "zh", "ko"):
        rev[lang] = {v: k for k, v in d[lang].items()}
    rev["ja"] = {k: k for k in d["en"]}
    return rev


def run_spot(src, lang, tsv_path):
    args = ["python3", os.path.join(TOOL, "spot_check.py"), "--lang", lang, "--tsv", tsv_path, "--agent", "off"]
    if src.startswith("http"):
        args += ["--url", src]
    else:
        args += ["--text", src]
    r = subprocess.run(args, capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


def rows_of(path):
    if not os.path.exists(path):
        return []
    return list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t"))


def check_source(name, src, rev, tmpdir):
    """1ソース × 4言語を回して検査する。"""
    problems = []
    per = {}
    for lang in LANGS:
        tsv = os.path.join(tmpdir, f"{name}.{lang}.tsv")
        rc, out = run_spot(src, lang, tsv)
        rows = [r for r in rows_of(tsv) if r.get("verdict")]
        per[lang] = dict(rc=rc, rows=rows, out=out)

    base = per["ja"]["rows"]
    n = len(base)
    for lang in LANGS:
        p = per[lang]
        if len(p["rows"]) != n:
            problems.append(f"{lang}: 行数 {len(p['rows'])} != ja {n}")
        if p["rc"] not in (0, 2):
            problems.append(f"{lang}: rc={p['rc']}")
        # 未展開プレースホルダ
        for r in p["rows"]:
            if PLACEHOLDER.search(r.get("reason", "")) or PLACEHOLDER.search(r.get("quote", "")):
                problems.append(f"{lang}: 未展開のプレースホルダ {PLACEHOLDER.search(r['reason'] or r['quote']).group(0)}")
                break

    # 判定の並び（ja のラベルに正規化）
    def norm_verdicts(lang):
        out = []
        for r in per[lang]["rows"]:
            v = r.get("verdict", "")
            out.append(rev[lang].get(v, v) if lang != "ja" else v)
        return out

    if len({tuple(norm_verdicts(l)) for l in LANGS}) != 1:
        problems.append("判定の並びが言語で不一致: " + str({l: norm_verdicts(l) for l in LANGS}))

    # 引用は不変
    q = {l: [r.get("quote", "") for r in per[l]["rows"]] for l in LANGS}
    if len({tuple(v) for v in q.values()}) != 1:
        problems.append("引用列が言語で変化")

    # 数値トークン（reason 内）は一致
    def nums(lang):
        """意味のある数値だけ（2桁以上か小数）。「1トークン」と「per token」のような
        言い回しの差で誤検知しないため、1桁の整数は対象外にする。"""
        s = " ".join(r.get("reason", "") or "" for r in per[lang]["rows"])
        out = []
        for t in NUM.findall(s):
            t = t.rstrip(".,")
            digits = t.replace(",", "").replace(".", "")
            if len(digits) >= 2:
                out.append(t)
        return sorted(out)
    if len({tuple(nums(l)) for l in LANGS}) != 1:
        diff = {l: nums(l) for l in LANGS}
        problems.append("数値トークンが言語で不一致（先頭のみ）: " + str({l: v[:6] for l, v in diff.items()}))

    # 「判定不能の内訳」の分類件数が言語で変わらない（分類は翻訳後の文に正規表現を当てるため、
    # 訳語がパターンから外れると bucket がずれる。Neon のレビューで実例が出た）
    try:
        sys.path.insert(0, TOOL)
        import spot_check as _sc
        counts = {}
        for lang in LANGS:
            c = {}
            for r in per[lang]["rows"]:
                if r.get("verdict") == "判定不能":
                    k = _sc.reason_class(r.get("reason", ""))
                    c[k] = c.get(k, 0) + 1
            counts[lang] = c
        # 件数だけを比べる（ラベルは翻訳されるため、件数の多重集合で比較）
        sig = {l: tuple(sorted(v.values())) for l, v in counts.items()}
        if len(set(sig.values())) != 1:
            problems.append("判定不能の内訳件数が言語で不一致: " + str(counts))
    except Exception as e:
        problems.append(f"内訳の分類検査に失敗: {type(e).__name__}: {e}")

    # 禁止文字（ツール生成列のみ。引用は原文なので除外）
    for lang in ("en", "zh", "ko"):
        s = " ".join((r.get("reason", "") or "") for r in per[lang]["rows"])
        if lang == "en" and CJK.search(s):
            problems.append("en: ツール生成文にCJKが混入: " + CJK.search(s).group(0))
        if KANA.search(s):
            problems.append(f"{lang}: ツール生成文にかな: " + KANA.search(s).group(0))
        if lang == "ko" and CJK.search(s):
            problems.append("ko: ツール生成文に漢字: " + CJK.search(s).group(0))

    return dict(name=name, n=n, problems=problems, per=per)


def check_table(rev):
    """shortlist の表が4言語で7列のままか。"""
    problems = []
    models = "Qwen/Qwen4-35B-A3B,openbmb/MiniCPM5-15B-A2.5B"
    for lang in LANGS:
        r = subprocess.run(["python3", os.path.join(TOOL, "boxxray.py"), "--lang", lang,
                            "shortlist", "--hw", "gb10", "--ctx", "32768", "--top", "4",
                            "--models", models], capture_output=True, text=True, timeout=300)
        rows = [l for l in r.stdout.splitlines() if l.startswith(("  Qwen", "  openbmb"))]
        for l in rows:
            if l.count(" | ") != 6:
                problems.append(f"{lang}: 列数が7でない: {l.strip()[:80]}")
        if not rows:
            problems.append(f"{lang}: shortlist の行が無い")
    return problems


def main():
    rev = i18n_labels()
    tmpdir = tempfile.mkdtemp(prefix="i18n-accept-")
    jobs = list(SOURCES) + [("x_post", X_POST)]
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(check_source, n, s, rev, tmpdir) for n, s in jobs]
        for f in futs:
            results.append(f.result())

    table_problems = check_table(rev)

    print("=== ソース × 4言語（ja/en/zh/ko） ===")
    total_claims = 0
    bad = 0
    for r in sorted(results, key=lambda x: x["name"]):
        total_claims += r["n"]
        status = "OK" if not r["problems"] else "NG"
        if r["problems"]:
            bad += 1
        print(f"{status:2s} {r['name']:14s} 主張 {r['n']:3d}")
        for p in r["problems"]:
            print("     -", p)
    print()
    print("=== 表（shortlist 7列） ===")
    if table_problems:
        for p in table_problems:
            print("NG", p)
    else:
        print("OK  4言語とも7列")
    print()
    ok = (bad == 0 and not table_problems)
    print(f"RESULT: {'PASS' if ok else 'FAIL'}  （ソース {len(results)}件・主張 {total_claims}件・4言語）")
    print("tmp:", tmpdir)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())