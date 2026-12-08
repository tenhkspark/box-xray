#!/usr/bin/env python3
"""採用判断カード — 「このレシピを自分の環境に入れるか」を1画面で。

Neon（Gemini 4 Neon）の助言にもとづく型:
  1. 仮判定（1行）        2. 導入ブロッカー（カーネル・ネットワーク・容量）
  3. 戻しやすさとコスト    4. 性能の見通し（物理上限と実測の関係）
  5. 主張の健全性（不成立・成立・守備範囲外）  6. 次の1手

77件の明細は `spot_check` の通常出力に畳む。ここは「決めるための1画面」だけ。
"""
import re
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import boxxray as bx          # noqa: E402
import i18n                   # noqa: E402
import model_xray as mx       # noqa: E402
import spot_check as sc
import reader_agent as ra
import measured       # noqa: E402


def fetch_text(url):
    kind, text, model = sc.resolve(url)
    return text, model



OFFICIAL_ORGS = ("deepseek-ai", "Qwen", "google", "nvidia", "zai-org", "MiniMaxAI",
                 "meta-llama", "mistralai", "microsoft", "openai", "stepfun-ai")
# モデル名の頭 → そのモデルの原作者。著者以外が量子化して配布したら「再量子化」。
FAMILY_OWNER = {"DeepSeek": "deepseek-ai", "Qwen": "Qwen", "Gemma": "google", "GLM": "zai-org",
                "MiniMax": "MiniMaxAI", "Step": "stepfun-ai", "Llama": "meta-llama",
                "Mistral": "mistralai", "Nemotron": "nvidia", "Cosmos": "nvidia", "Phi": "microsoft"}


def owner_of(repo):
    r = re.sub(r"^(?:nvidia[-_ ])+", "", repo or "", flags=re.I)
    for fam, org in FAMILY_OWNER.items():
        if r.lower().startswith(fam.lower()):
            return org
    return None

MODIFIED = re.compile(r"abliterat|uncensor|finetun|fine-tun|merged model|merge of", re.I)
QUANTED = re.compile(r"quantized to\s+[\w.-]+|\bbpw\b|EXL3|GGUF|\bAWQ\b|GPTQ|UD-Q[0-9A-Z]{0,6}|Q[2-8]_[K0]", re.I)
NATIVE = re.compile(r"native weights|nothing is re-?quantized|loaded directly|as published|"
                    r"official (?:weights|checkpoint)|weights? (?:are |is )?unchanged", re.I)
WEIGHTY = re.compile(r"weights?|checkpoint|model file|GGUF|safetensors", re.I)
KERNELISH = re.compile(r"pre-?quantized\s+W8A8|activation|kernel|GEMM|accumulat", re.I)
ABLIT_DEFAULT = re.compile(r"ABLITERATED=1\b|abliterated\s+weights|uncensored\s+weights|"
                           r"abliterated\s+wo_b|keys\s+abliterated|refusal-direction|abliterated\s+l\d+", re.I)
ABLIT_OFF = re.compile(r"ABLITERATED=0\b", re.I)


HW_BY_NAME = ((r"dgx[-_ ]?spark", "gb10"),
              (r"rtx[-_ ]?pro[-_ ]?6000|rtx[-_ ]?6000", "rtxpro6000"),
              (r"rtx[-_ ]?5090|5090", "rtx5090"),
              (r"rtx[-_ ]?4090|4090", "rtx4090"),
              (r"rtx[-_ ]?3090|3090", "rtx3090"),
              (r"spark|gb10", "gb10"))


def bits_from_name(model):
    """配布物の名前からバイト幅を決める（FP8/EXL3 3.5bpw/GGUF Q8 など）。"""
    m = model or ""
    mb = re.search(r"EXL3[^\s]*?(\d+(?:\.\d+)?)\s*-?\s*bpw", m, re.I)
    if mb and mb.group(1):
        return float(mb.group(1))
    if re.search(r"UD-Q(\d+)_K", m, re.I):
        return float(re.search(r"UD-Q(\d+)_K", m, re.I).group(1)) + 0.5
    if re.search(r"Q(\d+)_[K0]", m, re.I):
        return float(re.search(r"Q(\d+)_[K0]", m, re.I).group(1))
    if re.search(r"NVFP4|MXFP4|FP4\b", m, re.I):
        return "nvfp4"
    if re.search(r"FP8", m, re.I):
        return "fp8"
    if re.search(r"BF16|BFLOAT16", m, re.I):
        return "bf16"
    return None


def bits_from_text(text):
    """レシピ本文が「重みの精度」を書いている時はそれを優先（KVのfp8と混同しない）。"""
    t = text or ""
    mb = re.search(r"(\d+(?:\.\d+)?)\s*-?\s*bpw", t, re.I)
    if mb and mb.group(1):
        return float(mb.group(1))
    if re.search(r"\bNVFP4\b|\bMXFP4\b|\bFP4\b|\b4-?bit\b", t, re.I):
        return "nvfp4"
    mq = re.search(r"\bQ([2-8])_[K0]", t, re.I)
    if mq:
        return float(mq.group(1))
    if re.search(r"\bFP8\b", t, re.I):
        return "fp8"
    if re.search(r"\bBF16\b|bfloat16", t, re.I):
        return "bf16"
    return None


def nodes_from_name(name, text=""):
    n = (name or "").lower()
    t = (text or "").lower()
    # 「1× DGX Spark / 2× DGX Spark」のように比較表で両方出る時は、大きい方（推奨構成）を採る
    ms = re.findall(r"(\d+)\s*[×x]\s*(?:dgx\s*)?sparks?\b", t)
    if ms:
        return max(1, min(8, max(int(x) for x in ms)))
    # 「three to eight Sparks」のような範囲はベンチの基準形（4台リング）
    if re.search(r"\b(?:\d+|three|four|five|six|eight)\s*(?:to|-|–)\s*(?:\d+|three|four|five|six|eight)\b\s*(?:dgx\s*)?sparks", t):
        return 4
    for w, k in (("four", 4), ("three", 3), ("five", 5), ("six", 6), ("eight", 8)):
        if re.search(rf"{w}\s*(?:dgx\s*)?sparks\b", t):
            return k
    if re.search(r"\b(?:one|single|1x)\b|one[-_]dgx", n):
        return 1
    if re.search(r"dual|2x|two[-_]dgx|pair", n):
        return 2
    if re.search(r"triple|3x|three[-_]dgx", n):
        return 3
    if re.search(r"4x|quad|four[-_]dgx", n):
        return 4
    m = re.search(r"(\d+)\s*[×x]\s*dgx", n)
    if m:
        return max(1, min(8, int(m.group(1))))
    if re.search(r"sparks\b", n):          # 複数形は台数不明（本文の数字を優先）
        t = (text or "").lower()
        # 「three to eight」のような範囲は、ベンチの基準形（4台リング）で見る
        if re.search(r"\b(?:\d+|three|four|five|six|eight)\s*(?:to|-|–)\s*(?:\d+|three|four|five|six|eight)\b", t):
            return 4
        for w, k in (("four", 4), ("three", 3), ("five", 5), ("six", 6), ("eight", 8)):
            if re.search(rf"{w}\s*(?:dgx\s*)?sparks", t):
                return k
        return 4
    return 1


COMPRESS = re.compile(r"zram|zswap|lz4|zstd|compress(?:ed|ion)?", re.I)
EVICT = re.compile(r"swap|pagefile|paging|evict|disk|nvme|ssd|spill", re.I)
HOSTOFF = re.compile(r"cpu[- ]?offload|offload[- ]?gb|offload to (?:the )?(?:host|cpu)|host RAM|ホストRAM", re.I)
UMAOFF = re.compile(r"memory[- ]?saver|UVM|unified memory|統合メモリ", re.I)
WEIGHTY = re.compile(r"weight|重み|model|layer|expert|parameter|memory", re.I)
NEGATE = re.compile(r"without|no\s|not\s|disable|なし|しない|不要", re.I)


def detect_offload(text):
    """重みをGPUの外へ逃がす記述。種別: compress / evict / host / uma / unknown。

    単独の「memory saver」や「UVM」は VMM か圧縮か退避か決められないので unknown 扱い。
    """
    t = text or ""
    for rx, kind in ((HOSTOFF, "host"), (EVICT, "evict"), (COMPRESS, "compress"), (UMAOFF, "uma")):
        m = rx.search(t)
        if not m:
            continue
        win = t[max(0, m.start() - 60):m.end() + 60]
        if NEGATE.search(t[max(0, m.start() - 24):m.start()]):
            continue
        if not WEIGHTY.search(win):
            continue          # 「NVMe 4TB」のような容量表記は対象外
        if kind == "uma":
            if COMPRESS.search(win):
                return "compress", m.group(0)
            if EVICT.search(win):
                return "evict", m.group(0)
            return "unknown", m.group(0)
        return kind, m.group(0)
    return None, ""



GAP_MECH = (
    ("spec", re.compile(r"DSpark|DFlash|MTP|speculative|draft model|投機", re.I),
     "投機的デコード（DSpark/MTP等）", (1.15, 2.2)),
    ("batch", re.compile(r"batch|concurrent|streams|並列|同時|aggregate", re.I),
     "並列・同時実行の合算", (2.0, 99.0)),
    ("kvq", re.compile(r"fp8\s*kv|kv[_ ]cache[^\n]{0,20}fp8|kv_cache_dtype", re.I),
     "KVキャッシュの量子化", (1.05, 1.4)),
)
# 受理率は「語がある」だけでは弱い。数字が近くにある時だけ内訳ありと扱う
ACCEPT_WORD = re.compile(r"acceptance|accepted_per_verified|tokens_per_step|受理率|平均受理", re.I)
ACCEPT = re.compile(r"(?:acceptance|受理率|平均受理)[^.\n]{0,24}?\d|\d+(?:\.\d+)?\s*(?:tokens?|tok)\s*(?:accepted|/accept)", re.I)


def explain_gap(text, gap):
    """実測が上限を上回る時、その差を出しうる仕組みと、本文に明記があるかを返す。"""
    t = text or ""
    found = []
    for key, rx, label, lo_hi in GAP_MECH:
        m = rx.search(t)
        if not m:
            continue
        lo, hi = lo_hi
        fits_gap = lo <= gap <= hi
        m2 = ACCEPT.search(t) or ACCEPT_WORD.search(t)
        found.append(dict(key=key, label=label, quote=m.group(0), fits=bool(fits_gap),
                          detail=bool(m2), detail_quote=(m2.group(0) if m2 else "")))
    found.sort(key=lambda d: (not d["fits"], GAP_MECH[[k for k, *_ in GAP_MECH].index(d["key"])]))
    return found

def declared_rank_gb(text):
    """本文が「model loading X GiB a rank」と書いている時の X（節約量 'freed' は除く）。"""
    for m in re.finditer(r"([\d.]+)\s*GiB\s*(?:a|per)\s*rank([^\n]{0,24})", text or "", re.I):
        tail = (m.group(2) or "").lower()
        if re.search(r"freed|saved|saving|deduct|解放|削減", tail):
            continue
        pre = (text or "")[max(0, m.start() - 44):m.start()].lower()
        if re.search(r"model|loading|weights?|checkpoint|load", pre):
            return float(m.group(1))
    return None


def hw_from_name(name, head=""):
    """名前からハードを決める。Spark と RTX の両方が名前にある時は、見出しで先に出る方。"""
    n = name or ""
    m_spark = re.search(r"spark|gb10", n, re.I)
    m_rtx = re.search(r"rtx|pro[-_ ]?6000|5090", n, re.I)
    if m_spark and m_rtx:
        h = (head or "").lower()
        i_spark, i_rtx = h.find("spark"), h.find("rtx")
        if i_rtx >= 0 and (i_spark < 0 or i_rtx < i_spark):
            return "rtxpro6000" if re.search(r"6000", h + n.lower()) else "rtx5090"
        return "gb10"
    for pat, key in HW_BY_NAME:
        if re.search(pat, n, re.I):
            return key
    return None


def weights_provenance(text, model=None, repo_name=None):
    """公式そのまま / 公式から再量子化 / 公式の改変 / 不明。名前→本文の順で1つに決める。"""
    t = text or ""
    name = repo_name or model or ""
    # 1) リポジトリ名が改変版・量子化版を名乗っている
    if MODIFIED.search(name):
        return i18n.t("公式の改変（{w}）").format(w=MODIFIED.search(name).group(0)), name
    if QUANTED.search(name):
        return i18n.t("公式から再量子化（{w}）").format(w=QUANTED.search(name).group(0)), name
    # 2) 本文が「その配布物は改変版」と言っている（スイッチとして並べるだけは除く）
    if ABLIT_DEFAULT.search(t) and not ABLIT_OFF.search(t):
        return i18n.t("公式の改変（{w}）").format(w="abliterated"), "abliterated weights"
    # 3) 本文が重みの量子化を述べている
    for mm in QUANTED.finditer(t):
        near = t[max(0, mm.start() - 70):mm.end() + 70]
        if not WEIGHTY.search(near) or KERNELISH.search(near):
            continue
        return i18n.t("公式から再量子化（{w}）").format(w=mm.group(0)), mm.group(0)
    # 4) 公式そのままの明示
    m = NATIVE.search(t)
    if m:
        if model:
            return i18n.t("公式そのまま（{m}）").format(m=model), m.group(0)
        return i18n.t("公式そのまま（変更なし）"), m.group(0)
    # 5) 公式orgが配布する FP8/FP4
    if model and re.search(r"FP8|FP4|NVFP4", model, re.I):
        org, repo = (model.split("/") + [""])[:2]
        own = owner_of(repo)
        if own and org == own:
            return i18n.t("公式の配布物（{m}）").format(m=model), model
        return i18n.t("公式から再量子化（{w} が量子化して配布）").format(w=org), model
    # 6) 本文が名指しする HF リポジトリ（量子化名を持つもの）から配布元を読む
    for cand in re.findall(r"\b([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]{2,60})\b", t):
        org, repo = cand
        if not re.search(r"FP8|FP4|NVFP4|GGUF|EXL3|GPTQ|AWQ|bpw|Q[2-8]_[K0]", repo, re.I):
            continue
        if re.search(r"\.(md|py|sh|json|ya?ml)$|^docs$", repo, re.I):
            continue
        if re.search(r"FP4|FP8|NVFP4|GGUF|EXL3|GPTQ|AWQ|bpw|Q[2-8]_", org, re.I) or not re.match(r"^[A-Za-z][A-Za-z0-9_.-]{1,40}$", org):
            continue          # 組織名に見えないもの（FP4 等）は配布元ではない
        if re.search(r"spark|dgx|host|node|local|server|worker|rank", org, re.I):
            continue          # ホスト名・作業ノード名を配布元と取り違えない
        own = owner_of(repo)
        if own and org == own:
            return i18n.t("公式の配布物（{m}）").format(m=f"{org}/{repo}"), f"{org}/{repo}"
        return i18n.t("公式から再量子化（{w} が量子化して配布）").format(w=org), f"{org}/{repo}"
    hint = ""
    mh = re.search(r"NVFP4|FP8|GGUF|EXL3|GPTQ|AWQ", name, re.I)
    if mh:
        hint = i18n.t("。名前は {h}（配布元の記載なし）").format(h=mh.group(0))
    return i18n.t("不明（本文に明記なし）") + hint, ""


def blockers(text):
    """導入ブロッカーを静的に拾う。無い項目は「記載なし」。"""
    t = text
    out = {}
    # カーネル（64KiBページ等）
    if re.search(r"64\s*KiB|65536|PAGESIZE", t, re.I):
        out["kernel"] = i18n.t("64KiBカーネル必須（ホスト側の変更）")
    # ファブリック
    if re.search(r"200\s*GbE|RoCE|ConnectX", t, re.I):
        out["net"] = i18n.t("200GbE RoCE の直結（スイッチ無しリング等）")
    # 容量
    m = re.search(r"(\d+(?:\.\d+)?)\s*GiB of free disk|about\s*(\d+(?:\.\d+)?)\s*GiB", t, re.I)
    if m:
        g = m.group(1) or m.group(2)
        out["disk"] = i18n.t("各ノード約{g}GiBの空き").format(g=g)
    # 台数
    if re.search(r"two[\s-]+node|2x DGX|two DGX Sparks|2× DGX", t, re.I):
        out["nodes"] = i18n.t("2台（TP2）")
    elif re.search(r"three to eight|three or four|four DGX Sparks|3 to 8", t, re.I):
        out["nodes"] = i18n.t("3〜8台（4台はリング）")
    return out


def rollback(text):
    t = text.lower()
    undo = any(w in t for w in ("undo", "rollback", "recovery", "restore", "戻し", "復旧"))
    host = bool(re.search(r"kernel|boot|reboot|host", t))
    if host and not undo:
        return i18n.t("低（ホスト側の変更があり、戻し手順は本文に無い）")
    if host and undo:
        return i18n.t("中（ホスト変更あり。戻し手順は本文にある）")
    return i18n.t("比較的高い（コンテナ/ファイルの削除で戻せる）")


def verdict_line(n_contra, n_ok, n_scope, blk):
    if n_contra >= 3:
        return i18n.t("非推奨（算術で否定された主張 {n}件）").format(n=n_contra)
    if n_contra:
        return i18n.t("注意（算術で否定された主張 {n}件。条件を確認）").format(n=n_contra)
    if blk:
        return i18n.t("前提を確認してから試す（ホスト要件 {n}件。満たせないなら不可）").format(n=len(blk))
    return i18n.t("試す価値あり（算術の矛盾 0。ただし自分の環境での実測が要る）")


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="adopt")
    ap.add_argument("url")
    ap.add_argument("--model", default=None, help="HF repo (for the performance outlook)")
    ap.add_argument("--hw", default=None,
                    help="hardware key (default: inferred from the text, else gb10)")
    ap.add_argument("--nodes", type=int, default=None,
                    help="node count (default: inferred from the name and text, else 1)")
    ap.add_argument("--bits", default=None, help="bytes per weight (default: inferred from the model name, else bf16)")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--measured", type=float, default=None, help="measured tok/s written on the page")
    ap.add_argument("--agent", choices=["auto", "on", "off"], default="auto",
                    help="reader agent for conditions (auto: local board if it answers)")
    ap.add_argument("--lang", default=None)
    a = ap.parse_args(argv)
    if a.lang:
        i18n.set_lang(a.lang)

    text, model = fetch_text(a.url)
    model = a.model or model or sc.detect_model_in_text(text) or sc.model_from_repo(a.url, text)

    card, agent_used = {}, False
    if getattr(a, "agent", "auto") != "off" and (a.agent == "on" or ra.available()):
        card, _issues, agent_used = ra.read(text)
    if agent_used:
        n_open = sum(1 for x in ra.opened(card) if x)
        print(i18n.t("■ 条件: エージェント読取（開示 {n}/7）").format(n=n_open))
        # 精度・文脈はカードの逐語一致分を優先（明示の引数がある時は触らない）
        if not a.bits and card.get("precision"):
            b2 = sc.bits_from_text(str(card["precision"]))
            if b2:
                a.bits = b2
        if a.ctx == 4096 and card.get("context_tokens"):
            a.ctx = int(card["context_tokens"])

    # 主張の判定（通常出力は畳む。TSVで数える）
    import tempfile
    tsv = os.path.join(tempfile.mkdtemp(prefix="adopt-"), "adopt.tsv")
    args = ["python3", os.path.join(HERE, "spot_check.py"), "--url", a.url,
            "--tsv", tsv, "--lang", i18n.LANG]
    if model:
        args += ["--model", model]      # カードの性能欄と同じモデルで数える（件数を食い違わせない）
    subprocess.run(args, capture_output=True, text=True)
    rows = []
    if os.path.exists(tsv):
        import csv
        rows = [r for r in csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t") if r.get("verdict")]
    n_contra = sum(1 for r in rows if r["verdict"] == "不成立")
    n_ok = sum(1 for r in rows if r["verdict"] == "成立")
    n_unk = sum(1 for r in rows if r["verdict"] == "判定不能")

    # ページ内の tok/s は「候補」として文脈つきで見せる（どれが単流かは本文で確認）。
    cand = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*tok/s", text):
        lo = max(0, m.start() - 70)
        snip = re.sub(r"[`*_#>|]+", "", text[lo:m.end()])
        snip = re.sub(r"\s+", " ", snip).strip()
        snip = ("…" + snip[-64:]) if len(snip) > 64 else snip
        if snip not in cand:
            cand.append(snip)
        if len(cand) >= 4:
            break

    repo_name = a.url.rstrip("/").split("/")[-1]
    nodes = a.nodes or nodes_from_name(repo_name, text)
    # 本文が「N台で稼働」と書いているなら、その構成は載っている証拠。実サイズ集計より式を優先する
    runs_shape = bool(re.search(rf"TP\s*{nodes}\b|{nodes}\s*(?:×\s*)?(?:DGX\s*)?Sparks?", text, re.I))
    if a.bits is None:
        a.bits = bits_from_name(model) or bits_from_text(text) or "fp8"   # 名前→本文→既定(FP8)
    hw = a.hw or hw_from_name(repo_name, text[:400]) or sc.detect_hw(text) or "gb10"
    wclass, wev = weights_provenance(text, model, repo_name)
    # 重みの根拠が HF のリポジトリIDなら、性能の見通しにも使う（本文から引けた時）
    if not model and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]{2,60}", wev or ""):
        model = wev
    blk = blockers(text)
    if nodes >= 2:
        blk["nodes"] = i18n.t("{n}台（TP{n}）").format(n=nodes)   # 本文の表記より引数の台数を優先
    if nodes <= 1:
        blk.pop("net", None)      # 1台にノード間ネットワークは要らない
    print(i18n.t("■ 重み: {v}{ev}").format(
        v=wclass, ev=(i18n.t("（根拠: 「{e}」）").format(e=wev[:40]) if wev else "")))
    fits_ok = None
    phys_over = 0.0
    off_kind, off_ev = detect_offload(text)
    if model:
        try:
            st0 = mx.model_stats(model, a.bits)
            if st0.get("w"):
                usab0 = bx.usable_gb(float(mx.HW[hw]["vram"]), float(mx.HW[hw].get("ovh", 0.0))) * nodes
                decl = declared_rank_gb(text)
                real0 = None if runs_shape else st0.get("real_bytes")
                need0 = ((decl * 1024 ** 3 * nodes if decl else
                          bx.weight_bytes(st0, a.bits)) / 1e9
                         + ((bx.kv_at(st0, a.ctx) or 0) / 1e9))
                ram0 = max(0.0, float(mx.HW[hw]["vram"]) - float(mx.HW[hw].get("ovh", 0.0))) * nodes
                phys_over = max(0.0, need0 - ram0)
                fits_ok = need0 <= usab0 * 1.02
                if phys_over > 1 and not off_kind:
                    fits_ok = False
        except Exception:
            fits_ok = None
    no_data = (n_contra + n_ok + n_unk) == 0 and not model and not blk
    if phys_over > 1 and off_kind in ("compress", "evict", "host"):
        fits_ok = None            # 物理RAM超過は圧縮/退避で処理（前提付き）
    if phys_over > 1 and off_kind in (None, "unknown"):
        fits_ok = False
    if fits_ok is False and not runs_shape and not off_kind:
        verdict = i18n.t("前提を確認（この構成では載らない）")
    elif no_data:
        verdict = i18n.t("判断材料なし（主張0件・性能未算出）")
    else:
        verdict = verdict_line(n_contra, n_ok, n_unk, blk)
    SUM = dict(verdict=verdict)
    print(i18n.t("■ 採用判断: {v}").format(v=verdict))
    print()
    print(i18n.t("■ 導入ブロッカー"))
    if blk:
        for k in ("kernel", "net", "disk", "nodes"):
            if k in blk:
                print(i18n.t("  ・{l}").format(l=blk[k]))
    else:
        print(i18n.t("  ・本文にホスト要件の記載が見当たらない（＝不要とは限らない。要確認）"))
    print()
    print(i18n.t("■ 戻しやすさ: {v}").format(v=rollback(text)))
    if blk.get("disk"):
        print(i18n.t("■ コスト: 容量は {v}。ビルド工程あり（時間は回線とホスト次第で推定しない）").format(v=blk["disk"]))
    print()

    meas_src = ""
    if not a.measured and model:
        r = measured.lookup(model, hw, nodes)
        if r:
            a.measured = float(r["tok_s"])
            meas_src = r.get("source") or i18n.t("台帳")
    if not a.measured:
        ms = re.search(r"(?:one|1|single)[\s-]*stream[^\n]{0,40}?([\d.]+)\s*tok/s"
                       r"|([\d.]+)\s*tok/s[^\n]{0,24}?(?:one|single)[\s-]*stream"
                       r"|at one\s*\(([\d.]+)\s*tok/s\)", text, re.I)
        if ms:
            try:
                a.measured = float(next(g for g in ms.groups() if g))
            except Exception:
                pass
    perf = None
    if model:
        try:
            st = mx.model_stats(model, a.bits)
        except Exception as e:
            st = None
            print(i18n.t("■ 性能の見通し: 出せない（{e}）").format(e=type(e).__name__))
            print()
        if st is not None and not st.get("w"):
            print(i18n.t("■ 性能の見通し: 出せない（重みの大きさが config にもAPIにも無い）"))
            print()
        elif st is not None:
            st["_bits"] = a.bits
            # 本文が「1台あたり X GiB」と書いている時は、その実サイズを優先（配布物の同梱variant対策）
            decl = declared_rank_gb(text)
            if decl:
                st["real_bytes"] = decl * 1024 ** 3 * nodes   # 載るかの判定と「重みは1台」にだけ使う
            elif runs_shape:
                st["real_bytes"] = None                       # 稼働中の構成を式より優先しない
            per_node = bx.weight_bytes(st, a.bits) / nodes / 1e9
            usab = bx.usable_gb(float(mx.HW[hw]["vram"]), float(mx.HW[hw].get("ovh", 0.0))) * nodes
            need = ((st.get("real_bytes") or bx.weight_bytes(st, a.bits)) / 1e9
                    + ((bx.kv_at(st, a.ctx) or 0) / 1e9))
            if off_kind:
                print(i18n.t("■ オフロード: あり（{ev} / {sink}）。重みの一部はGPUの外から読む前提").format(
                    ev=off_ev[:30],
                    sink=i18n.t({"host": "ホストRAM（PCIe）", "evict": "NVMe/ディスク",
                                 "compress": "圧縮（zram等）", "unknown": "種別不明（VMM/圧縮/退避）"}[off_kind])))
            SUM.update(need=need, usab=usab, off=off_kind)
            if need > usab * 1.02 and off_kind:
                # オフロード前提なら「載る」。はみ出しはページ単位で読むので、速度はヒット率次第
                over = need - usab
                print(i18n.t("■ 載る（オフロード前提）: 要 {need:.0f}GB / 物理RAM {usab:.0f}GB。"
                             "はみ出し {over:.0f}GB は{how}に置き、必要なページだけ読む").format(
                    need=need, usab=usab, over=over,
                    how=i18n.t({"host": "ホストRAM", "evict": "NVMe", "compress": "圧縮メモリ",
                                "unknown": "ページ退避"}[off_kind])))
            if need > usab * 1.02 and not off_kind:
                if runs_shape:
                    # 本文が稼働と書くなら「載らない」とは言わない。式か数え方が違うだけ
                    print(i18n.t("■ 式の上では超過（要 {need:.0f}GB / 使える {usab:.0f}GB、はみ出し {over:.0f}GB）。"
                                 "本文は{n}台で稼働と書いているので、量子化・オフロード・重みの数え方が式と違う（要確認）").format(
                        need=need, usab=usab, over=need - usab, n=nodes))
                    print()
                    raise_perf = False
                else:
                    print(i18n.t("■ 性能の見通し: 式の上では載らない（要 {need:.0f}GB / 使える {usab:.0f}GB）。"
                                 "重みの総数が実際の配布物と違う可能性もある（要確認）").format(need=need, usab=usab))
                    print()
                    raise_perf = True
            else:
                raise_perf = False
            if raise_perf:
                ct = None
            else:
                ct = bx.cluster_terms(st, hw, nodes, a.ctx, a.bits)
                if off_kind:
                    total_node = bx.weight_bytes(st, a.bits) / nodes
                    ram_os = max(0.0, float(mx.HW[hw]["vram"]) * 1e9 - float(mx.HW[hw].get("ovh", 0.0)) * 1e9)
                    usab_b = usab if usab > 1e6 else usab * 1e9          # GB で来る場合がある
                    spill_gpu = max(0.0, total_node - usab_b / nodes)    # GPUカーウトからのはみ出し
                    spill_phys = max(0.0, total_node - ram_os)        # 物理RAMからのはみ出し
                    if spill_gpu > 1e9:
                        print(i18n.t("  ・式の重みは1台 {g:.0f}GB（RAM {v:.0f}GB）。超える分は{how}が前提").format(
                            g=total_node / 1e9, v=float(mx.HW[hw]["vram"]),
                            how=i18n.t({"compress": "圧縮", "evict": "退避", "host": "ホスト側の退避",
                                        "unknown": "圧縮・退避（種別不明）"}[off_kind])))
                    frac = (spill_gpu / total_node) if total_node else 0.0
                    # 圧縮・種別不明は読み出し帯域の式に入れない（CPU側の処理で守備範囲外）
                    if off_kind in ("host", "evict"):
                        # はみ出し分は HBM ではなく遅い段から読む（同じ分を二重に数えない）
                        tgt = 54e9 if off_kind == "host" else 7e9
                        bw_eff = float(mx.HW[hw]["bw"]) * 1e9 * ct["eta"]
                        act_node = st["w"] / nodes
                        ct["total"] += frac * act_node / tgt - frac * act_node / bw_eff
            if not ct:
                perf = None
            else:
                rate = 1.0 / ct["total"]
                SUM["rate"] = rate
                perf = (st, ct)
                print(i18n.t("■ 性能の見通し（{model} / {bits} / {hw} / {n}台）").format(
                    model=model, bits=a.bits, hw=mx.HW[hw]["name"], n=nodes))
                label = i18n.t("通常デコード上限（1 tok/step）")
                if a.measured and a.measured > rate * 1.05:
                    label = i18n.t("推定上限（前提乖離あり）")
                print(i18n.t("  ・{v}: {r:.0f} tok/s（メモリ {m:.1f}ms・通信 {c:.1f}ms）").format(
                    v=label, r=rate, m=ct["t_mem"] * 1e3, c=ct["t_comm"] * 1e3))
                print(i18n.t("  ・通信比 {s:.0%}。重みは1台 {g:.1f}GB").format(s=ct["t_comm"] / ct["total"], g=per_node))
                if st.get("mla"):
                    print(i18n.t("  ・MLAのKVは式の外なので0で計算（上限はやや楽観）"))
                if st.get("act_is_total"):
                    print(i18n.t("  ・MoEの活性をconfigから決められないので総数で計算（上限は低め＝安全側）"))
                if st.get("estimated"):
                    print(i18n.t("  ・APIに総数が無いので config から組んだ推定（要確認）"))
                if a.measured:
                    if meas_src:
                        print(i18n.t("  ・台帳の実測 {m:g} tok/s（{src}）は上限の {r:.2f}倍（受理率で{v:.0f}〜{m:g}の幅）").format(
                            m=a.measured, src=meas_src[:40], r=a.measured / rate, v=rate))
                    else:
                        print(i18n.t("  ・掲載の実測 {m:g} tok/s は上限の {r:.2f}倍（受理率で{v:.0f}〜{m:g}の幅）").format(
                            m=a.measured, r=a.measured / rate, v=rate))
                    gap = a.measured / rate
                    SUM.update(meas=a.measured, gap=gap)
                    if gap > 1.08:
                        mechs = [m for m in explain_gap(text, gap) if m["fits"]]
                        print(i18n.t("■ 実測の読み下ろし（{m:g} tok/s / 上限 {r:.0f}）").format(m=a.measured, r=rate))
                        if mechs:
                            top = mechs[0]
                            SUM.update(mech=top["label"], doc=bool(top["quote"]))
                            print(i18n.t("  ・差 {g:.2f}倍を出しうる仕組み: {mech}").format(g=gap, mech=i18n.t(top["label"])))
                            print(i18n.t("  ・本文の明記: あり — 「{q}」").format(q=top["quote"][:40]))
                            if top["detail"]:
                                if ACCEPT.search(text):
                                    print(i18n.t("  ・受理率・平均受理長の内訳: あり — 「{q}」").format(q=top["detail_quote"][:30]))
                                else:
                                    print(i18n.t("  ・受理率の指標は本文にあり（{q}）。数値の内訳は無し").format(q=top["detail_quote"][:30]))
                            else:
                                sp = (card.get("speculation") or {}) if agent_used else {}
                                if sp.get("acceptance_rate") is not None or sp.get("draft_len") is not None:
                                    print(i18n.t("  ・受理率・平均受理長の内訳: あり（エージェント読取: 受理率 {a} / draft {d}）").format(
                                        a=sp.get("acceptance_rate"), d=sp.get("draft_len")))
                                else:
                                    print(i18n.t("  ・受理率・平均受理長の内訳: 明記なし"))
                            rest = [m for m in mechs[1:]]
                            if rest:
                                print(i18n.t("  ・他の候補: {xs}").format(xs="、".join(i18n.t(m["label"]) for m in rest)))
                        else:
                            print(i18n.t("  ・差 {g:.2f}倍を出しうる仕組み: 本文に明記なし（この式では説明できない。実測の条件を確認）").format(g=gap))

                elif cand:
                    print(i18n.t("  ・ページ内の tok/s（どれが単流かは本文で確認。--measured で指定）:"))
                    for c in cand:
                        print(i18n.t("      {c}").format(c=c))
            print()

    print(i18n.t("■ 主張の健全性"))
    if (n_contra + n_ok + n_unk) == 0:
        print(i18n.t("  ・主張 0件（数値の検算はしていない）"))
    print(i18n.t("  ・不成立 {c}件 / 成立 {o}件 / 判定不能 {u}件").format(c=n_contra, o=n_ok, u=n_unk))
    print(i18n.t("  ・判定不能は「怪しい」ではなく「この式の守備範囲外」（MLA・投機・prefill等）"))
    print()
    if SUM.get("rate"):
        bits = [str(SUM.get("verdict") or ""), i18n.t("重み {w:.0f}GB/台").format(w=float(SUM.get("need") or 0) / max(1, nodes))]
        if SUM.get("off"):
            bits.append(i18n.t("オフロード前提"))
        bits.append(i18n.t("上限 {r:.0f} tok/s").format(r=SUM["rate"]))
        if SUM.get("meas"):
            bits.append(i18n.t("実測 {m:g}（{g:.2f}倍・{mech}・本文の明記{d}）").format(
                m=SUM["meas"], g=SUM["gap"], mech=i18n.t(SUM.get("mech") or i18n.t("仕組み不明")),
                d=i18n.t("あり") if SUM.get("doc") else i18n.t("なし")))
        print(i18n.t("■ 要約: {xs}").format(xs="｜".join(bits)))
        print()
    if perf and nodes == 1:
        print(i18n.t("■ 次の1手: 1台では帯域が上限を決める。実測して式の想定（{v}）と比べる").format(
            v=i18n.t("メモリ {m:.1f}ms/step").format(m=perf[1]["t_mem"] * 1e3)))
    elif perf:
        print(i18n.t("■ 次の1手: 自分の環境で {m} を実測し、式の想定（{v}）と比べる").format(
            m=i18n.t("TP{n}のAllReduce遅延").format(n=nodes),
            v=i18n.t("通信 {c:.1f}ms/step").format(c=perf[1]["t_comm"] * 1e3)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))