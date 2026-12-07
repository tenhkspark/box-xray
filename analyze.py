#!/usr/bin/env python3
"""analyze — one entry point. Give a model name or URL; it runs the checks and ends with 3 lines.

例:
  python3 box-xray/analyze.py huggingface.co/MubitLabs/Mubit-Qwen4-35B-A3B-NGram-Memory-10K
  python3 box-xray/analyze.py Qwen/Qwen4-35B-A3B --bits fp8
  python3 box-xray/analyze.py https://example.com/post --model Qwen/Qwen4-35B-A3B
"""
import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
XRAY = os.path.join(HERE, "model_xray.py")
LEDGER = os.path.join(HERE, "bench_ledger.py")
SPOT = os.path.join(HERE, "spot_check.py")

sys.path.insert(0, HERE)
import i18n  # noqa: E402


def run(cmd, timeout=300):
    env = dict(os.environ, CLAIM_XRAY_LANG="ja")  # 子の出力は日本語で固定し、解析を安定させる
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    return (p.stdout or "") + (p.stderr or ""), p.returncode


def main():
    i18n.preset(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("target", help=i18n.t("HFのrepo / URL / Xの本文"))
    ap.add_argument("--bits", default="bf16")
    ap.add_argument("--model", default=None, help=i18n.t("本文からモデルが分からない時のHF repo"))
    ap.add_argument("--hw", default="gb10", help=i18n.t("対象ハード"))
    ap.add_argument("--n", type=int, default=1, help=i18n.t("台数（TP）"))
    ap.add_argument("--llm", action="store_true", default=False,
                    help="also let a local LLM extract claims (sends the text to 127.0.0.1:4000)")
    i18n.add_lang_arg(ap)
    a = ap.parse_args()
    i18n.set_lang(a.lang or i18n.LANG)

    t = a.target.strip()
    if re.match(r"^(github\.com|huggingface\.co|arxiv\.org|x\.com|twitter\.com|note\.com)/", t):
        t = "https://" + t          # スキーム省略のURLを受け付ける
    url = t if t.startswith("http") else None
    repo = None
    if url:
        m = re.match(r"https?://huggingface\.co/([\w.\-]+/[\w.\-]+)", url)
        if m:
            repo = m.group(1)
    elif re.match(r"^[\w.\-]+/[\w.\-]+$", t):
        repo = t
    if a.model:
        repo = a.model

    facts, verdicts = [], []
    vsum = None

    if repo:
        sys.path.insert(0, HERE)
        import model_xray as mx
        try:
            st = mx.model_stats(repo, a.bits)
            cross = (st["w_all"] / st["kv_tok"]) if st["kv_tok"] else float("inf")
            bw = a.n * mx.HW[a.hw]["bw"] * (0.85 if a.n > 1 else 1.0)
            thr = bw / (st["w"] / 1e9)
            if st.get("quant"):
                facts.append(i18n.t("{repo}: 量子化済みチェックポイント（常駐サイズ・KV・活性は配布内容依存で不明）").format(repo=repo))
            elif st.get("mla"):
                facts.append(i18n.t("{repo}（{bits}）: 常駐 {w}GB / KV・活性の推定は不明（MLA+MoE）").format(
                    repo=repo, bits=a.bits, w=f"{st['w_all']/1e9:.1f}"))
            else:
                facts.append(i18n.t("{repo}（{bits}）: 活性 {act}B / 常駐 {w}GB"
                                    " / KV {kv}KB per token / 交差 {cross}").format(
                    repo=repo, bits=a.bits, act=f"{st['act']/1e9:.1f}", w=f"{st['w_all']/1e9:.1f}",
                    kv=f"{st['kv_tok']/1024:.1f}", cross=f"{cross:,.0f}"))
            if st.get("mla"):
                facts.append(i18n.t("  {hw} ×{n} の理論上限: 出しません（MLA+MoEの構成推定が不確か。実測が必要）").format(
                    hw=mx.HW[a.hw]["name"], n=a.n))
            else:
                facts.append(i18n.t("  {hw} ×{n} の理論上限: {thr} tok/s（decode・単流・帯域100%を仮定）").format(
                    hw=mx.HW[a.hw]["name"], n=a.n, thr=f"{thr:.0f}"))
                facts.append(i18n.t("    ※ 理論上限です。実測はメモリ帯域を100%使えないので、ふつう60〜75%の範囲に収まります"))
            if st.get("mla"):
                pass
            elif cross > 262144:
                facts.append(i18n.t("  → KV削減は {k}k 以上でしか効かない（実用文脈では限定的）")
                             .format(k=f"{cross/1000:.0f}"))
            elif cross > 32768:
                facts.append(i18n.t("  → KV削減は {k}k 以上で効き始める").format(k=f"{cross/1000:.0f}"))
            else:
                facts.append(i18n.t("  → KV削減は {k}k 付近から効く").format(k=f"{cross/1000:.0f}"))
        except Exception as e:
            facts.append(i18n.t("{repo}: config を読めなかった（{err}）")
                         .format(repo=repo, err=type(e).__name__))

    if repo:
        out, _ = run([PY, LEDGER, "--card", repo, "--digest"])
        pairs = re.search(r"比べられた組（条件が既知で一致）: (\d+)", out or "")
        notes = re.search(r"同じ表に並んでいる組[^:]*: (\d+)", out or "")
        reasons = re.findall(r"^\s{2}((?:不明|要確認|棄却|未知)[^\n]*?): (\d+)件", out or "", re.M)
        s = i18n.t("ベンチ表: ")
        if pairs:
            s += i18n.t("比較できる組 {n}").format(n=pairs.group(1))
        if notes:
            s += i18n.t(" / 併記 {n}").format(n=notes.group(1))
        facts.append(s)
        for r, n in reasons[:3]:
            verdicts.append(i18n.t("  {r}: {n}件").format(r=i18n.t(r), n=n))

    if url or a.model or (repo and not url):
        target = url or (f"https://huggingface.co/{repo}" if repo else None)
        cmd = [PY, SPOT] + (["--url", target] if target else ["--text", t]) + ["--bits", a.bits]
        if a.llm:
            cmd += ["--llm"]
        if a.model:
            cmd += ["--model", a.model]
        import tempfile
        fd, tsv_tmp = tempfile.mkstemp(suffix=".tsv", dir=tempfile.gettempdir())
        os.close(fd)
        out, _ = run(cmd + ["--tsv", tsv_tmp], timeout=600)
        rows = []
        try:
            for ln in open(tsv_tmp, encoding="utf-8"):
                f = ln.rstrip("\n").split("\t")
                if len(f) >= 7:
                    rows.append(f)
        except OSError:
            pass
        try:
            os.unlink(tsv_tmp)
        except OSError:
            pass
        n_imp = sum(1 for f in rows if f[0] == "不成立")
        n_ok = sum(1 for f in rows if len(f) > 6 and f[6] == "単体:信頼")
        n_cmp = sum(1 for f in rows if len(f) > 6 and f[6] == "比較:不可")
        for f in [x for x in rows if x[0] == "不成立"][:3]:
            verdicts.append(i18n.t("  {v}: {q}（{k}）").format(
                v=i18n.t(f[0]), q=(f[3] or "")[:60], k=f[1]))
        if rows:
            vsum = i18n.t("  判定 {n}件: 単体で信頼 {ok} / 比較に使えない {cmp} / 算術が否定 {imp}") \
                .format(n=len(rows), ok=n_ok, cmp=n_cmp, imp=n_imp)
            verdicts.append(vsum)
        if not rows:
            verdicts.append(i18n.t("  主張の判定: 成立な型が見つからなかった"))

    print(i18n.t("=== 分かったこと ==="))
    for f in facts:
        print("  " + f)
    print("\n" + i18n.t("=== 判定 ==="))
    for v in verdicts:
        print(v)
    print("\n" + i18n.t("=== 3行 ==="))
    print("  1. " + (facts[0] if facts else i18n.t("モデルが特定できなかった")))
    print("  2. " + (facts[1] if len(facts) > 1 else i18n.t("交差文脈の情報なし")))
    print("  3. " + (vsum.strip() if vsum else (verdicts[0].strip() if verdicts else
                                               i18n.t("判定できる主張が無かった"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())