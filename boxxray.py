#!/usr/bin/env python3
"""boxxray — ハード1行から「動く組み合わせ」を出す。

box-xray の芯（model_xray.py）を使う。数字は config から導出し、
不明は不明と書く。品質は判定しない（測り方で決まるため）。

    boxxray fit   --hw gb10 --model Qwen/Qwen4-35B-A3B
    boxxray rate  --hw gb10 --model Qwen/... --ctx 32768 --bits fp8
    boxxray shortlist --hw gb10 --ctx 32768 --top 5 --trending 30
    boxxray claim https://github.com/...        # spot_check に委譲
"""
import argparse
import json
import sys
import urllib.request

import i18n
import model_xray as mx

# 精度の並び（高い順）。fit はこの順で「載る中で最も高精度」を選ぶ
PRECISION_ORDER = ["bf16", "fp8", "nvfp4", "int4"]
BYTES = {"bf16": 2.0, "fp8": 1.0, "nvfp4": 0.5, "int4": 0.5}


# nvfp4（FP4ネイティブ）を出してよい世代。表に無い・世代不明は安全側で落とす。
FP4_HW = {"gb10", "rtx5090", "rtx5080", "rtx5070ti", "b200"}
B_BITS = {"bf16": 16, "fp8": 8, "nvfp4": 4, "int4": 4}


def kv_unknown(st):
    """KVを式で出せないアーキテクチャ（MLA / Mamba / 全層linear）。"""
    if st.get("mla"):
        return True
    if st.get("kv_tok"):
        return False          # 層構成（full/sliding/linear）が読めて式が立つ
    cfg = st.get("cfg") or {}
    blob = " ".join(str(k) for k in cfg.keys()).lower()
    if any(x in blob for x in ("ssm", "mamba", "linear_attn", "gla", "rwkv", "gated_delta")):
        return True
    lt = cfg.get("layer_types")
    if isinstance(lt, list) and any(("mamba" in str(x).lower() or "linear" in str(x).lower()) for x in lt):
        return True
    return False


def eff_size_bytes(st, bits):
    """量子化後の常駐サイズ。非量子化層（embed/lm_head/Norm）はBF16のまま、スケールと端数は+2%。"""
    cfg = st.get("cfg") or {}
    P = st["w_all"] / BYTES.get(bits, 2.0)          # 総パラメータ数
    V = int(cfg.get("vocab_size") or 0)
    H = int(cfg.get("hidden_size") or 0)
    L = int(cfg.get("num_hidden_layers") or 0)
    tie = bool(cfg.get("tie_word_embeddings"))
    p_bf16 = ((1 if tie else 2) * V * H) + 4 * L * H
    p_bf16 = min(p_bf16, P)
    b = B_BITS.get(bits, 16)
    scale = 0.0 if b >= 8 else (1.0 / 32.0)
    return 1.02 * (2 * p_bf16 + (b / 8.0 + scale) * (P - p_bf16))


def kv_at(st, ctx):
    """文脈 ctx での KV バイト数。MLA / Mamba / linear は不明（None）。"""
    if kv_unknown(st):
        return None
    return st.get("kv_tok", 0) * ctx + st.get("kv_const", 0)


def need_bytes(st, ctx, bits=None):
    """常駐に要るバイト数（量子化込みの重み＋KV）。"""
    b = bits or st.get("_bits")
    w = eff_size_bytes(st, b) if b else st["w_all"] * 1.02
    return w + (kv_at(st, ctx) or 0)


def weight_bytes(st, bits=None):
    # 配布ファイルの合計が分かる時はそれが実物（混合精度を1つのbitsでは表せない）
    if st.get("real_bytes"):
        return st["real_bytes"]
    b = bits or st.get("_bits")
    return eff_size_bytes(st, b) if b else st["w_all"] * 1.02


def usable_gb(hw_gb, ovh_gb=0.0):
    """実際にモデルへ渡せる量。OS・CUDA・ページキャッシュの固定費を引く（UMAは多め）。"""
    reserve = max(float(ovh_gb), hw_gb * 0.05) + 4.0   # +4GB: CUDAグラフ・ワークスペース・断片化の取り分
    return hw_gb - reserve


def fits(st, ctx, hw_gb, ovh_gb=0.0):
    return need_bytes(st, ctx) / 1e9 <= usable_gb(hw_gb, ovh_gb)


def max_ctx_that_fits(st, hw_gb, ovh_gb=0.0, lo=0, hi=4_194_304):
    """載る最大の文脈長。MLA（KV不明）は重みだけで判定する。"""
    if not fits(st, lo, hw_gb, ovh_gb):
        return 0
    if st.get("mla") or not st.get("kv_tok"):
        return None
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if fits(st, mid, hw_gb, ovh_gb):
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


def ceiling_tok_s(st, ctx, bw_gbps, eff):
    """decode の帯域上限。1トークンで読む量＝活性重み＋KV。"""
    kv = kv_at(st, ctx)
    if kv is None or not st.get("w"):
        return None
    per_tok = st["w"] + kv
    if per_tok <= 0:
        return None
    return bw_gbps * 1e9 * eff / per_tok


def pick_precision(stats_by_bits, ctx, hw_gb, ovh_gb=0.0):
    """載る中で最も高精度の bits を返す。どれも載らなければ None。"""
    for b in PRECISION_ORDER:
        st = stats_by_bits.get(b)
        if st and fits(st, ctx, hw_gb, ovh_gb):
            return b
    return None


def cluster_terms(st, hw_key, nodes, ctx, bits, link_gbps=22.0, alpha_us=12.0,
                  k_ar=2, eta_tp=0.9, one_shot=True):
    """TP（リング）の1トークン時間。メモリ項＋通信項（加算）。Neon仕様。"""
    h = mx.HW[hw_key]
    cfg = st.get("cfg") or {}
    L = int(cfg.get("num_hidden_layers") or 0)
    H = int(cfg.get("hidden_size") or 0) or (int(st.get("hd") or 0) * 1)
    kv = kv_at(st, ctx)
    n_kv = max(1, int(st.get("kvh") or 1))
    kv_node = None if kv is None else kv / min(nodes, n_kv)
    eta = eff_of(hw_key) * eta_tp
    t_mem = ((st["w"] / nodes + (kv_node or 0)) / (h["bw"] * 1e9 * eta))
    if nodes <= 1:                       # TP=1 は AllReduce が無い
        return dict(t_mem=t_mem, t_comm=0.0, total=t_mem, kv_node=kv_node,
                    m_act=H * BYTES.get(bits, 1.0), hops=0.0, eta=eta, L=L)
    hops = (nodes / 2.0) if one_shot else 2 * (nodes - 1)
    m_act = H * BYTES.get(bits, 1.0)          # AllReduce で運ぶ活性化（1トークン）
    t_comm = L * k_ar * (hops * alpha_us * 1e-6
                         + (2 * (nodes - 1) / nodes) * m_act / (link_gbps * 1e9))
    return dict(t_mem=t_mem, t_comm=t_comm, total=t_mem + t_comm,
                kv_node=kv_node, m_act=m_act, hops=hops, eta=eta, L=L)


def hw_of(key):
    h = mx.HW.get(key)
    if not h:
        keys = ", ".join(sorted(mx.HW))
        raise SystemExit(i18n.t("ハードが不明: {k}（{keys}）").format(k=key, keys=keys))
    return h


def eff_of(key, n=1):
    try:
        e = mx.eff_for(key)
        return e if e else mx.TP_EFF
    except Exception:
        return mx.TP_EFF


def stats_for(repo, bits_list, active=None):
    out = {}
    for b in bits_list:
        try:
            st_b = mx.model_stats(repo, b, active_override=active)
            st_b["_bits"] = b
            out[b] = st_b
        except Exception as e:  # config が無い・オフライン等
            out[b] = None
            out.setdefault("_err", {})[b] = type(e).__name__
    return {k: v for k, v in out.items() if k != "_err" or v}


# ---------------------------------------------------------------- fit
def footer():
    print(i18n.t("  ※ 前提: decode・単流・batch=1。prefill・量子化の劣化・品質は対象外"))


def cmd_fit(a):
    h = hw_of(a.hw)
    vram = float(h["vram"]); ovh = float(h.get("ovh", 0))
    usable = usable_gb(vram, ovh)
    bits_list = a.bits.split(",") if a.bits else ["bf16", "fp8", "nvfp4"]
    if a.hw not in FP4_HW and any(b in ("nvfp4", "int4") for b in bits_list):
        print(i18n.t("  ※ {hw} はFP4非対応世代。nvfp4 は出さない（fp8/bf16 を使う）").format(hw=h["name"]))
        bits_list = [b for b in bits_list if b not in ("nvfp4", "int4")] or ["fp8"]
    sts = stats_for(a.model, bits_list)
    ctx = a.ctx
    print(i18n.t("{hw}（帯域 {bw} GB/s・メモリ {vram} GB・使える {use:.1f} GB）で {repo}:").format(
        hw=h["name"], bw=h["bw"], vram=vram, use=usable, repo=a.model))
    best = None
    for b in bits_list:
        st = sts.get(b)
        if not st:
            print(i18n.t("  {b}: config を読めなかった").format(b=b)); continue
        w = weight_bytes(st, b) / 1e9
        kv = kv_at(st, ctx)
        need = need_bytes(st, ctx) / 1e9
        ok = fits(st, ctx, vram, ovh)
        cap = ceiling_tok_s(st, ctx, h["bw"], 1.0)
        eff = ceiling_tok_s(st, ctx, h["bw"], eff_of(a.hw))
        kv_s = i18n.t("KV不明（MLA）") if kv is None else i18n.t("KV {g:.1f}GB@{c:,}").format(g=kv / 1e9, c=ctx)
        cap_s = i18n.t("上限 {c:.0f}・実効目安 {e:.0f} tok/s").format(c=cap or 0, e=eff or 0) \
            if (cap and ok) else i18n.t("上限 不明")
        print(i18n.t("  {b}: 重み {w:.1f}GB + {kv} = {need:.1f}GB / 使える {use:.1f}GB → {fit}（{cap}）").format(
            b=b, w=w, kv=kv_s, need=need, use=usable,
            fit=i18n.t("載る") if ok else i18n.t("載らない"), cap=cap_s))
        if not ok:
            mc = max_ctx_that_fits(st, vram, ovh)
            if mc == 0:
                print(i18n.t("    → 重み＋余白で超過。量子化を下げるか、モデルを変える"))
            elif mc:
                print(i18n.t("    → 文脈を {n:,} まで下げれば載る").format(n=mc))
        if ok and best is None:
            best = b
    if best:
        print(i18n.t("  → 載る中で最も高精度: {b}（速度を優先するなら下段も比較）").format(b=best))
    else:
        print(i18n.t("  → どの精度でも載らない。量子化を下げるか、モデルを変える"))
    footer()


# ---------------------------------------------------------------- rate
def cmd_rate(a):
    h = hw_of(a.hw)
    st = mx.model_stats(a.model, a.bits, active_override=a.active)
    st["_bits"] = a.bits
    kv = kv_at(st, a.ctx)
    cap = ceiling_tok_s(st, a.ctx, h["bw"], 1.0)
    eff = ceiling_tok_s(st, a.ctx, h["bw"], eff_of(a.hw))
    calib = None
    try:
        calib = mx.load_calib().get(a.hw)
    except Exception:
        pass
    print(i18n.t("{repo}（{bits}）on {hw} @ {ctx:,} tokens").format(
        repo=a.model, bits=a.bits, hw=h["name"], ctx=a.ctx))
    print(i18n.t("  重み全体 {g:.1f}GB / 1トークンで読む {v:.2f}GB").format(
        g=weight_bytes(st, a.bits) / 1e9, v=st["w"] / 1e9))
    print(i18n.t("  KV: {kv}").format(
        kv=i18n.t("不明（MLA。実測が要る）") if kv is None else i18n.t("{g:.2f} GB（{per:.1f} KB/token）").format(
            g=kv / 1e9, per=(kv / a.ctx / 1024 if a.ctx else 0))))
    if cap:
        print(i18n.t("  物理上限（帯域100%）: {v:.0f} tok/s").format(v=cap))
        if calib:
            print(i18n.t("  実効目安（校正 {x:.0%}）: {v:.0f} tok/s").format(x=calib, v=cap * calib))
        else:
            print(i18n.t("  実効目安（{x:.0%}）: {v:.0f} tok/s。校正データがあれば係数を置き換える").format(
                x=eff_of(a.hw), v=eff))
    else:
        print(i18n.t("  上限: 出せない（{why}）").format(
            why=i18n.t("MLAのKVが不明") if st.get("mla") else i18n.t("重みが不明")))
    if st.get("mla"):
        print(i18n.t("  ※ MLA（DeepSeek系）: KVは式の外。帯域上限は実測でしか決まらない"))
    print(i18n.t("  ※ 活性はconfigの式から。Engram等の疎読みを含むと過大になる。実測と2倍超でずれる時は --active で上書き"))
    if a.nodes and a.nodes > 1:
        ct = cluster_terms(st, a.hw, a.nodes, a.ctx, a.bits, link_gbps=a.link, alpha_us=a.alpha, k_ar=a.k_ar)
        rate = 1.0 / ct["total"]
        share = ct["t_comm"] / ct["total"]
        per_node = st["w"] / a.nodes / 1e9
        if per_node > usable_gb(float(h["vram"]), float(h.get("ovh", 0))):
            print(i18n.t("  載らない: 1トークンで読む重みが 1台 {x:.1f}GB（使える {u:.1f}GB）。ノードを増やすか量子化を下げる").format(
                x=per_node, u=usable_gb(float(h["vram"]), float(h.get("ovh", 0)))))
            footer(); return
        print(i18n.t("  TP{n}（リング・{nl:.0f}GB/s/本・α {au:g}µs・AllReduce {k}回/層）").format(
            n=a.nodes, nl=a.link, au=a.alpha, k=a.k_ar))
        print(i18n.t("    メモリ項 {tm:.2f} ms + 通信項 {tc:.2f} ms = {tt:.2f} ms/step").format(
            tm=ct["t_mem"] * 1e3, tc=ct["t_comm"] * 1e3, tt=ct["total"] * 1e3))
        print(i18n.t("    上限 {v:.0f} tok/s（通信比 {s:.0%}）").format(v=rate, s=share))
        if share > 0.5:
            print(i18n.t("    → 通信律速。RTT（α）の実測で置き換えるまで信頼度は低い"))
        if a.measured:
            # 実測が正しいとして、通信項を引いた残りをメモリ項とみなし、読んだ量を逆算する
            t_step = 1.0 / a.measured
            t_mem_implied = max(0.0, t_step - ct["t_comm"])
            bytes_per_tok = t_mem_implied * float(mx.HW[a.hw]["bw"]) * 1e9 * ct["eta"] * a.nodes
            print(i18n.t("  実測 {m:g} tok/s との突き合わせ:").format(m=a.measured))
            print(i18n.t("    この式の予測 {p:.0f} tok/s（比 {r:.2f}）").format(
                p=rate, r=a.measured / rate if rate else 0))
            # 単位を揃える（どちらも1台あたり）
            per_node_implied = bytes_per_tok / a.nodes
            per_node_model = st["w"] / a.nodes
            print(i18n.t("    実測が正しいとすると、1台あたり {b:.1f}GB/トークン（活性 {p:.1f}B @ {bits}）").format(
                b=per_node_implied / 1e9, p=bytes_per_tok / BYTES.get(a.bits, 1.0) / 1e9, bits=a.bits))
            print(i18n.t("    式の想定は1台あたり {b:.1f}GB/トークン（活性 {p:.1f}B）。差が2倍超なら活性の見積もりが外れている").format(
                b=per_node_model / 1e9, p=st["w"] / BYTES.get(a.bits, 1.0) / 1e9))
    footer()


# ---------------------------------------------------------------- shortlist
def trending(n=30):
    u = ("https://huggingface.co/api/models?sort=trendingScore&direction=-1"
         f"&limit={int(n)}&filter=text-generation")
    req = urllib.request.Request(u, headers={"User-Agent": "boxxray"})
    d = json.loads(urllib.request.urlopen(req, timeout=30).read())
    return [m.get("modelId") or m.get("id") for m in d if (m.get("modelId") or m.get("id"))]


def cmd_shortlist(a):
    h = hw_of(a.hw)
    repos = []
    if a.models:
        repos += [x.strip() for x in a.models.split(",") if x.strip()]
    if a.trending:
        try:
            repos += trending(a.trending)
        except Exception as e:
            print(i18n.t("  HF trending を取れなかった（{e}）。手元の候補だけで続ける").format(e=type(e).__name__))
    seen, cand = set(), []
    for r in repos:
        if r and r not in seen:
            seen.add(r); cand.append(r)
    vram = float(h["vram"]); ovh = float(h.get("ovh", 0))
    usable = usable_gb(vram, ovh)
    rows, skipped, slow = [], 0, 0
    for r in cand:
        bits_list = ["bf16", "fp8"] + (["nvfp4"] if a.hw in FP4_HW else [])
        sts = stats_for(r, bits_list)
        best = pick_precision(sts, a.ctx, vram, ovh)
        if not best:
            skipped += 1
            continue
        st = sts[best]
        c = ceiling_tok_s(st, a.ctx, h["bw"], eff_of(a.hw))
        if c is not None and c < a.min_tok:
            slow += 1
            continue
        p = (st["w_all"] / BYTES.get(best, 2.0)) / 1e9
        need = need_bytes(st, a.ctx) / 1e9
        left = usable - need
        note = i18n.t("KV不明") if kv_at(st, a.ctx) is None else ""
        rows.append(dict(repo=r, bits=best, p=p, need=need, spd=c, kv_left=left, note=note))

    def band(p):
        return 0 if p < 10 else (1 if p < 30 else 2)

    order = {0: 0, 1: 1, 2: 2}
    rows.sort(key=lambda d: (order[band(d["p"])], -(d["spd"] or 0)))
    print(i18n.t("{hw}（{vram:.0f}GB・使える {use:.1f}GB）@ {ctx:,} tokens: 候補 {n}件中 {m}件").format(
        hw=h["name"], vram=vram, use=usable, ctx=a.ctx, n=len(cand), m=len(rows)))
    print(i18n.t("  {c1} | {c2} | {c3} | {c4} | {c5} | {c6} | {c7}").format(
        c1=i18n.t("モデル"), c2=i18n.t("総B"), c3=i18n.t("精度"), c4=i18n.t("常駐GB"),
        c5=i18n.t("速度tok/s"), c6=i18n.t("KV残GB"), c7=i18n.t("注記")))
    last_band = None
    for d in rows[: a.top]:
        bd = band(d["p"])
        if bd != last_band:
            print(i18n.t("  ―― {name} ――").format(
                name=[i18n.t("〜10B"), i18n.t("10〜30B"), i18n.t("30B〜")][bd]))
            last_band = bd
        spd = i18n.t("{v:.0f}").format(v=d["spd"]) if d["spd"] else "—"
        print(i18n.t("  {r} | {p:.1f} | {b} | {g:.1f} | {s} | {k:.1f} | {n}").format(
            r=d["repo"], p=d["p"], b=d["bits"], g=d["need"], s=spd, k=d["kv_left"], n=d["note"]))
    if skipped:
        print(i18n.t("  載らない: {n}件").format(n=skipped))
    if slow:
        print(i18n.t("  足切り（{t} tok/s 未満）: {n}件").format(t=a.min_tok, n=slow))
    print(i18n.t("  ※ この表は帯域と容量からの物理推計のみ。精度・品質の順位ではない"))


# ---------------------------------------------------------------- claim
def cmd_claim(a):
    import runpy
    argv = list(a.rest) + list(getattr(a, "extra", []))
    sys.argv = ["spot_check"] + argv
    runpy.run_module("spot_check", run_name="__main__")


def main():
    raw = sys.argv[1:]
    if "claim" in raw:
        i = raw.index("claim")
        head, tail = raw[:i], raw[i + 1:]
        lang = None
        if "--lang" in head:
            j = head.index("--lang")
            if j + 1 < len(head):
                lang = head[j + 1]
                i18n.set_lang(lang)
        import runpy
        sys.argv = ["spot_check"] + (["--lang", lang] if lang else []) + tail
        runpy.run_module("spot_check", run_name="__main__")
        return
    _pre = argparse.ArgumentParser(add_help=False)
    _pre.add_argument("--lang", default=None)
    _known, _ = _pre.parse_known_args()
    if _known.lang:
        i18n.set_lang(_known.lang)          # --help の文面も切り替えるため、組み立て前に読む
    p = argparse.ArgumentParser(prog="boxxray", description=i18n.t("ハードから動く組み合わせを出す（box-xray の芯）"))
    p.add_argument("--lang", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fit", help=i18n.t("この箱で各精度が載るか"))
    f.add_argument("--hw", required=True)
    f.add_argument("--model", required=True)
    f.add_argument("--ctx", type=int, default=32768)
    f.add_argument("--bits", default=None)
    f.set_defaults(func=cmd_fit)

    r = sub.add_parser("rate", help=i18n.t("この箱での上限tok/s"))
    r.add_argument("--hw", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--bits", default="fp8")
    r.add_argument("--ctx", type=int, default=32768)
    r.add_argument("--active", default=None)
    r.add_argument("--nodes", type=int, default=1)
    r.add_argument("--link", type=float, default=22.0)
    r.add_argument("--alpha", type=float, default=12.0)
    r.add_argument("--k-ar", type=int, default=2)
    r.add_argument("--measured", type=float, default=None)
    r.set_defaults(func=cmd_rate)

    s = sub.add_parser("shortlist", help=i18n.t("載る候補を上から並べる"))
    s.add_argument("--hw", required=True)
    s.add_argument("--ctx", type=int, default=32768)
    s.add_argument("--top", type=int, default=5)
    s.add_argument("--models", default=None)
    s.add_argument("--trending", type=int, default=0)
    s.add_argument("--min-tok", type=float, default=15.0)
    s.set_defaults(func=cmd_shortlist)

    c = sub.add_parser("claim", help=i18n.t("主張の検算（spot_check に委譲）"))
    c.add_argument("rest", nargs="*")
    c.set_defaults(func=cmd_claim)

    a, extra = p.parse_known_args()
    a.extra = extra
    if a.lang:
        i18n.set_lang(a.lang)
    a.func(a)


if __name__ == "__main__":
    main()