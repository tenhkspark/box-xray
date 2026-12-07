#!/usr/bin/env python3
"""box-xray — 新モデルの「数字」を算術に翻訳する道具。

  python3 tools/model_xray.py google/gemma-4-26B-A4B-it
  python3 tools/model_xray.py Qwen/Qwen4-35B-A3B --bits 8 --ctx 32768 131072
  python3 tools/model_xray.py <repo> --claim "11.4x at 1M with kv/10"

やること:
  1. Hugging Face の config から、層の種類（full / sliding / linear）、KVヘッド、head_dim を読む
  2. 1トークンあたりの「重み読み」と「KV読み」を出す（不明な値は不明と表示。推測で埋めない）
  3. KVが重みを追い越す文脈（交差）と、KV圧縮 k 倍のときの速度上限を出す
  4. ハードごとの帯域上限（roofline）と、主張された倍率がその条件で成立するかを判定

前提: デコードはメモリ帯域律速。上限 = (重み + KV) / (重み + KV/k)。
重みは並列で共有されるので、実効 = 重み / 並列数。計算律速のモデルでは実際はこれより低い。
"""
import argparse
import hashlib
import json
import os
import re
import time
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import i18n  # noqa: E402

# 個人が入手できる範囲のハード（帯域 GB/s・容量 GB は公称値。自分で測った値ではない）
HW = {
    # GPU（単体）
    "rtx3090":    dict(name="RTX 3090",         bw=936,  vram=24,  kind="gpu",     ovh=2, note="GDDR6X 384-bit"),
    "rtx4090":    dict(name="RTX 4090",         bw=1008, vram=24,  kind="gpu",     ovh=2, note="GDDR6X 384-bit"),
    "rtx5090":    dict(name="RTX 5090",         bw=1792, vram=32,  kind="gpu",     ovh=2, note="GDDR7 512-bit 28Gbps"),
    "rtxpro6000": dict(name="RTX PRO 6000 (WS)", bw=1792, vram=96, kind="gpu",     ovh=3, note="Server Editionは1597"),
    "rtx5080":    dict(name="RTX 5080",         bw=960,  vram=16,  kind="gpu",     ovh=2, note="GDDR7 256-bit"),
    "rtx5070ti":  dict(name="RTX 5070 Ti",      bw=896,  vram=16,  kind="gpu",     ovh=2, note="GDDR7 256-bit"),
    "a6000":      dict(name="RTX A6000",        bw=768,  vram=48,  kind="gpu",     ovh=3, note="GDDR6 ECC"),
    # 統合メモリ（1台で完結するもの）
    "gb10":       dict(name="DGX Spark (GB10)", bw=273,  vram=128, kind="unified", ovh=8, note="LPDDR5x 256-bit"),
    "m4max":      dict(name="Mac Studio M4 Max", bw=546, vram=128, kind="unified", ovh=8, note="統合メモリ"),
    "m3ultra":    dict(name="Mac Studio M3 Ultra", bw=819, vram=512, kind="unified", ovh=8, note="統合メモリ"),
    "strixhalo":  dict(name="Ryzen AI Max+ 395", bw=256,  vram=128, kind="unified", ovh=8, note="統合メモリ"),
    # データセンターGPU（主張の検算用。個人向けではない）
    "h100":       dict(name="NVIDIA H100 SXM",   bw=3350, vram=80,  kind="gpu",     ovh=3, note="HBM3"),
    "h200":       dict(name="NVIDIA H200",       bw=4800, vram=141, kind="gpu",     ovh=3, note="HBM3e"),
    "b200":       dict(name="NVIDIA B200",       bw=8000, vram=192, kind="gpu",     ovh=3, note="HBM3e"),
    "a100":       dict(name="NVIDIA A100 80GB",  bw=2039, vram=80,  kind="gpu",     ovh=3, note="HBM2e"),
}
TP_EFF = 0.85       # テンソル並列の帯域効率（経験値）
CLUSTER_EFF = 0.7   # 2台クラスタ（ConnectX）の効率（推測）
DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "nvfp4": 0.5, "mxfp4": 0.5, "int4": 0.5}


HF_CACHE = os.path.expanduser("~/.cache/box-xray/hf")
HF_TTL = 24 * 3600


def _cache_path(path):
    h = hashlib.sha256(path.encode()).hexdigest()[:24]
    return os.path.join(HF_CACHE, h + ".json")


def hf(path):
    """HF API を読む。ディスクに1日キャッシュし、429 は少し待って1回だけ再試行する。"""
    cp = _cache_path(path)
    try:
        if os.path.exists(cp) and time.time() - os.path.getmtime(cp) < HF_TTL:
            with open(cp, encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    req = urllib.request.Request("https://huggingface.co" + path, headers={"User-Agent": "box-xray/0.2"})
    for attempt in (1, 2, 3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read())
            try:
                os.makedirs(HF_CACHE, exist_ok=True)
                with open(cp, "w", encoding="utf-8") as f:
                    json.dump(data, f)
            except Exception:
                pass
            return data
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 3:
                wait = 10 if attempt == 1 else 40
                try:
                    wait = max(wait, int(e.headers.get("Retry-After") or 0))
                except Exception:
                    pass
                time.sleep(wait)
                continue
            raise


def get_config(repo):
    d = hf(f"/{repo}/raw/main/config.json")
    return d.get("text_config", d), d


def active_params(repo, cfg, meta):
    total = (meta.get("safetensors") or {}).get("total")
    tc = cfg
    E = tc.get("num_experts") or tc.get("num_local_experts") or tc.get("n_routed_experts")
    topk = tc.get("num_experts_per_tok") or tc.get("top_k_experts")
    m = tc.get("moe_intermediate_size")
    h = tc.get("hidden_size")
    L = tc.get("num_hidden_layers") or 0
    if not E:
        return total, i18n.t("密モデル（全パラメータが活性）")
    if not (total and topk and m and h and L):
        return total, i18n.t("不明（MoE構成がconfigから読めない）")
    per_expert = 3 * h * m                       # gate/up/down
    # 疎な層の数だけ数える（GLM系は先頭の数層が dense。全層にエキスパートがいると数えると負になる）
    mlp = tc.get("mlp_layer_types") or []
    if mlp:
        L_exp = sum(1 for x in mlp if str(x).lower() in ("sparse", "moe", "expert"))
    else:
        L_exp = L - int(tc.get("first_k_dense_replace") or 0)
    L_exp = max(0, min(int(L or 0), int(L_exp or 0)))
    inactive = (E - topk) * per_expert * L_exp
    # Engram（ハッシュn-gram表）は巨大な埋め込みだが、1トークンで読むのは数行だけ。
    # 記憶には載るが「毎トークン読む量」ではないので、活性から外す。
    eng = tc.get("engram_num_embeddings") or []
    eng_d = tc.get("engram_head_dim") or 0
    sparse = int(sum(int(x) for x in eng) * int(eng_d)) if (eng and eng_d) else 0
    if inactive >= total:                 # 数え方が合わない時は総数に戻す（負の重みを作らない）
        return total, i18n.t("MoE構成の数え方が合わないので総数を使う（要確認）")
    if sparse and inactive + sparse < total:
        return total - inactive - sparse, i18n.t(
            "総数{total} − 未使用エキスパート{n}個×{layers}層 − Engram表{eng}（疎読み）").format(
            total=f"{total:,}", n=E - topk, layers=L, eng=f"{sparse:,}")
    return total - inactive, i18n.t("総数{total} − 未使用エキスパート{n}個×{layers}層").format(
        total=f"{total:,}", n=E - topk, layers=L)


def layer_mix(cfg):
    lt = cfg.get("layer_types")
    L = cfg.get("num_hidden_layers") or 0
    if not lt:
        return {"full_attention": L}, i18n.t("layer_types が無いので全層 full とみなす（要確認）")
    out = {}
    for x in lt:
        out[x] = out.get(x, 0) + 1
    return out, None


def parse_active_arg(txt):
    t = txt.strip().lower().replace(",", "")
    mult = {"b": 1e9, "m": 1e6}
    if t and t[-1] in mult:
        return float(t[:-1]) * mult[t[-1]]
    return float(t)


def name_active_hint(repo):
    import re
    m = re.search(r"\d+(?:\.\d+)?[bB]-A(\d+(?:\.\d+)?)[bB]", repo)
    return float(m.group(1)) * 1e9 if m else None


def max_pos_early(cfg):
    for key in ("max_position_embeddings", "max_seq_len", "seq_length"):
        if cfg.get(key):
            return int(cfg[key])
    return None


def analyse(repo, bits, ctxs, conc, k, active_override=None, claim=None, hw="gb10", n=1, fit=False, measured=None, json_out=False):
    cfg, raw = get_config(repo)
    meta = hf(f"/api/models/{repo}")
    dtypes = (meta.get("safetensors") or {}).get("parameters") or {}
    L = cfg.get("num_hidden_layers")
    kvh = cfg.get("num_key_value_heads")
    hd = cfg.get("head_dim") or (cfg.get("hidden_size") // cfg.get("num_attention_heads") if cfg.get("num_attention_heads") else None)
    mix, mix_note = layer_mix(cfg)
    n_full = mix.get("full_attention", 0)
    n_slide = mix.get("sliding_attention", 0)
    n_linear = mix.get("linear_attention", 0)
    win = cfg.get("sliding_window") or 0
    act, act_note = active_params(repo, cfg, meta)
    used = act
    total = (meta.get("safetensors") or {}).get("total")
    hint = name_active_hint(repo)
    if active_override:
        act, act_note = parse_active_arg(active_override), i18n.t("ユーザー指定")
    elif hint and act and abs(act - hint) / hint > 0.15:
        est = act
        act, act_note = hint, i18n.t("モデル名の A{hint}B を採用").format(hint=f"{hint/1e9:.1f}")
        print(i18n.t("警告: config からの推定 {act}B がモデル名の A{hint}B と合いません。").format(
            act=f"{est/1e9:.1f}", hint=f"{hint/1e9:.1f}"))
        print(i18n.t("      巨大な疎埋め込み（n-gram等）を含む構成では推定が破綻します。--active 3B のように指定してください。"))
        print(i18n.t("      → 以下は推定値をそのまま使います（この行の数値は信用しないでください）"))
    b = DTYPE_BYTES[bits] if bits in DTYPE_BYTES else float(bits) / 8
    # 実際の配布ファイルの合計（分かる時だけ）。量子化の実効バイト幅をこれで補正する
    real, b_eff = _real_weight_bytes(repo, total)
    upper = 2.2 if bits == "bf16" else 1.2
    if b_eff and (b_eff < 0.2 or b_eff > upper):
        real, b_eff = None, None      # 複数variant同居（bf16と量子化の同梱など）は式に戻す
    if b_eff:
        b = b_eff
    w_bytes = act * b
    w_all = (total or used or 0) * b

    # KV: full 層は文脈比例、sliding 層は窓で頭打ち、linear 層は定数（サイズ不明 → 不明表示）
    mla = bool(cfg.get("qk_rope_head_dim"))
    kv_full_tok = 0 if mla else (2 * n_full * kvh * hd * b if (kvh and hd) else None)
    kv_slide_const = 2 * n_slide * kvh * hd * b * win if (kvh and hd and win) else 0

    print(f"\n=== {repo} ===")
    print(i18n.t("層: {layers}（full {full} / sliding {slide} / linear {linear}）  KVヘッド {kvh}  head_dim {hd}  窓 {win}").format(
        layers=L, full=n_full, slide=n_slide, linear=n_linear, kvh=kvh, hd=hd, win=win or "-"))
    print(i18n.t("重み: 1トークンで読む {act} × {bits} = {w} GB ／ VRAMに常駐 {used} = {wall} GB   （{note}）").format(
        act=f"{int(act or 0):,}", bits=bits, w=f"{w_bytes/1e9:.1f}",
        used=f"{used:,}", wall=f"{w_all/1e9:.1f}", note=act_note))
    if n_linear:
        print(i18n.t("注意: linear_attention 層の状態量は config から読めない → KVの合計は『下限』。不明として扱う"))
    if mix_note:
        print(i18n.t("注意:"), mix_note)
    if mla:
        print(i18n.t("KV: 不明（MLA。この式はGQA前提なので、KVは実測値が必要）"))
        print(i18n.t("→ 以降のKV依存の計算（交差・KV 1/k の速度表・適合表）は、実測KV/tokenが無いと出せません"))
        return
    if kv_full_tok is None:
        print(i18n.t("KV: 不明（kv_heads / head_dim が読めない）"))
        return
    print(i18n.t("KV: full層 {kv} KB/トークン + sliding層 定数 {slide} MiB").format(
        kv=f"{kv_full_tok/1024:.1f}", slide=f"{kv_slide_const/2**20:.0f}"))
    cross = w_bytes / kv_full_tok if kv_full_tok else float("inf")
    print(i18n.t("交差（KVが重みを追い越す文脈）: {cross} トークン").format(cross=f"{cross:,.0f}"))
    kk = k
    if cross > 262144:
        print(i18n.t("→ ひとこと: KV削減は実用文脈ではほぼ効かない（交差 {cross}M）").format(cross=f"{cross/1e6:.1f}"))
    elif cross > 32768:
        print(i18n.t("→ ひとこと: KV削減は {k}k 以上で効き始める。短い会話では誤差").format(k=f"{cross/1000:.0f}"))
    else:
        print(i18n.t("→ ひとこと: KV削減は {k}k 付近から効く。長文脈用途なら意味がある").format(k=f"{cross/1000:.0f}"))

    print("\n" + i18n.t("=== KVを 1/{k} にしたときの速度上限（ハード非依存）===").format(k=f"{k:.0f}"))
    print(f"{i18n.t('文脈'):>10} {i18n.t('並列1'):>8} {i18n.t('並列8'):>8} {i18n.t('並列32'):>8}")
    for ctx in ctxs:
        kv = kv_full_tok * ctx + kv_slide_const
        row = []
        for c in conc:
            w = w_bytes / c
            row.append(f"{(w + kv) / (w + kv / k):7.2f}x")
        print(f"{ctx:>10} " + " ".join(f"{x:>8}" for x in row))
    print(i18n.t("  上限は 並列→∞ で k に収束する。k を超える倍率は他の効果を含む"))

    max_pos = None
    for key in ("max_position_embeddings", "max_seq_len", "seq_length"):
        if cfg.get(key):
            max_pos = int(cfg[key]); break
    print("\n" + i18n.t("=== ハード適性（このモデルを回すなら）===  ※VRAM・帯域は公称値、効率はTP時{pct}%と仮定").format(
        pct=int(TP_EFF*100)))
    print(f"{i18n.t('ハード'):<20} {i18n.t('台'):>2} {i18n.t('VRAM'):>6} {i18n.t('理論tok/s'):>10} {i18n.t('最大文脈'):>10}  " + i18n.t("判定"))
    for h, p in HW.items():
        for ncards in (1, 2, 4):
            if p["kind"] == "unified" and ncards > 1:
                if h != "gb10":
                    continue
                eff = CLUSTER_EFF
            else:
                eff = TP_EFF if ncards > 1 else 1.0
            vram = ncards * p["vram"] - p["ovh"] * ncards
            w = w_bytes
            kv_budget = max(0.0, vram * 0.85 * 1e9 - w)
            if kv_budget <= 0:
                ctx_max, ctx_txt = 0.0, "—"
            elif kv_full_tok:
                ctx_max = kv_budget / kv_full_tok
                if max_pos: ctx_max = min(ctx_max, max_pos)
                ctx_txt = f"{ctx_max/1000:.0f}k" if ctx_max < 1e6 else "1M+"
            else:
                ctx_max, ctx_txt = float("inf"), i18n.t("依存小")
            thr = ncards * p["bw"] * eff / (w / 1e9)
            ok = kv_budget > 0 and (max_pos is None or ctx_max >= 1024)
            mark = "" if ok else i18n.t("✗ 重みが載らない")
            if p["kind"] == "unified" and ncards > 1:
                mark = (mark + " " + i18n.t("クラスタ(推測)")).strip()
            print(f"{h:<20} {ncards:>2} {vram:>5.0f}G {thr:>9.1f}  {ctx_txt:>10}  {mark}")
    print(i18n.t("  ※ 理論tok/s は「重みだけ」を読む上限。KVがあると下がる。最大文脈はVRAM85%でKVに使える分から算出"))
    print(i18n.t("  ※ TPは台数×帯域に効率係数を掛けた。実測はPCIeで0.7〜0.9程度が普通"))
    if fit:
        fit_table(repo, act, kv_full_tok, kv_slide_const, max_pos, ctxs[0], hw, n, eff_for(hw), total or used)
    if claim:
        claim_report(claim, w_bytes, kv_full_tok, kv_slide_const, HW[hw]["vram"] * n, k)
    if measured:
        base = HW[hw]["bw"] * (TP_EFF if n > 1 else 1.0)
        roof = base / (w_bytes / 1e9)
        e = measured / roof
        cal = load_calib()
        cal[hw] = dict(efficiency=round(e, 3), measured_tok_s=measured, roof=round(roof, 1),
                       model=repo, n=n, date=time.strftime("%Y-%m-%d"))
        save_calib(cal)
        print("\n" + i18n.t("実測 {m} tok/s ÷ 理論 {roof} = 効率 {eff}%（{hw}の校正として保存。次回から期待値に使う）").format(
            m=measured, roof=f"{roof:.1f}", eff=f"{e*100:.0f}", hw=hw))
    if json_out:
        json.dump(dict(model=repo, bits=bits, active_params=act, weights_gb=round(w_bytes/1e9, 2),
                       kv_kb_per_token=round((kv_full_tok or 0)/1024, 1),
                       kv_sliding_gib=round(kv_slide_const/2**30, 3),
                       crossover_tokens=(round(w_bytes/kv_full_tok) if kv_full_tok else None),
                       layers=dict(full=n_full, sliding=n_slide, linear=n_linear),
                       kv_heads=kvh, head_dim=hd, sliding_window=win, k=k,
                       efficiency=eff_for(hw)), sys.stdout, ensure_ascii=False, indent=1)
        print()


# ---------------------------------------------------------------- URL から本文を取る
def _strip_html(html):
    import re, html as _h
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?is)<br\s*/?>|</p>|</div>|</li>|</h[1-6]>", "\n", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    html = _h.unescape(html)
    lines = [" ".join(l.split()) for l in html.splitlines()]
    return "\n".join([l for l in lines if l])


def fetch_url(url, timeout=25):
    import re, json as _json, urllib.parse as _up
    m = re.search(r"(?:x|twitter)\.com/[^/]+/status/(\d+)", url)
    if m:
        api = "https://publish.twitter.com/oembed?omit_script=true&url=" + _up.quote(url, safe="")
        try:
            req = urllib.request.Request(api, headers={"User-Agent": "box-xray/0.2"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = _json.loads(r.read())
            return f"[X @{d.get('author_name','')}]\n" + _strip_html(d.get("html", ""))
        except Exception as e:
            return i18n.t("（Xの取得に失敗: {err}。本文を直接貼ってください）").format(err=e)
    import time as _time
    hdrs = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/125.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml", "Accept-Language": "ja,en;q=0.8"}
    raw, last = None, None
    for wait in (0, 3, 8):
        if wait:
            _time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            break
        except Exception as e:
            last = e
    if raw is None:
        raise RuntimeError(i18n.t("取得できませんでした（{err}）。429の場合は少し待つか、本文を --text に直接貼ってください").format(err=last))
    enc = "utf-8"
    if b"charset=" in raw[:2000]:
        mm = re.search(rb"charset=([\w-]+)", raw[:2000])
        if mm:
            enc = mm.group(1).decode()
    return _strip_html(raw.decode(enc, "ignore"))



# ---------------------------------------------------------------- 校正（実測の取り込み）
_NEW_CALIB = os.path.expanduser("~/.config/box-xray/calib.json")
_OLD_CALIB = os.path.expanduser("~/.config/claim-xray/calib.json")
CALIB = _NEW_CALIB if (os.path.exists(_NEW_CALIB) or not os.path.exists(_OLD_CALIB)) else _OLD_CALIB


def load_calib():
    try:
        return json.load(open(CALIB))
    except Exception:
        return {}


def save_calib(d):
    os.makedirs(os.path.dirname(CALIB), exist_ok=True)
    json.dump(d, open(CALIB, "w"), ensure_ascii=False, indent=1)


def eff_for(hw):
    d = load_calib().get(hw)
    return d.get("efficiency") if d else None


# ---------------------------------------------------------------- 量子化の適合表
QUANTS = [("nvfp4", 0.5), ("int4", 0.5), ("fp8", 1.0), ("bf16", 2.0)]


def fit_table(name, act, kv_tok, kv_const, max_pos, target_ctx, hw_key, n, eff, wpar=None):
    p = HW[hw_key]
    vram = n * p["vram"] - p["ovh"] * n
    bw = n * p["bw"] * (TP_EFF if n > 1 else 1.0)
    print("\n" + i18n.t("=== 量子化の適合（{hw} ×{n} / VRAM {vram}GB / 帯域 {bw}GB/s）===").format(
        hw=p["name"], n=n, vram=vram, bw=f"{bw:.0f}"))
    if eff:
        print(i18n.t("目標文脈: {ctx}   実測効率: {eff}% ").format(ctx=f"{target_ctx:,}", eff=f"{eff*100:.0f}"))
    else:
        print(i18n.t("目標文脈: {ctx}   実測効率: 未校正（100%で表示）").format(ctx=f"{target_ctx:,}"))
    print(f"{i18n.t('量子化'):>8} {i18n.t('重み'):>8} {i18n.t('最大文脈'):>9} {i18n.t('理論tok/s'):>10} {i18n.t('期待tok/s'):>10}  " + i18n.t("判定"))
    best = None
    for q, b in QUANTS:
        w = act * b                 # 1トークンで読む量（帯域の式に入る）
        wall = (wpar or act) * b    # VRAMに常駐する量（載るかどうかはこちら）
        kv_budget = vram * 0.85 * 1e9 - wall
        if kv_budget <= 0:
            print(f"{q:>8} {wall/1e9:>7.1f}G {'—':>9} {bw/(w/1e9):>9.1f} {'—':>10}  " + i18n.t("✗ 重みが載らない"))
            continue
        cmax = kv_budget / kv_tok if kv_tok else float("inf")
        if max_pos:
            cmax = min(cmax, max_pos)
        thr = bw / (w / 1e9)
        exp = thr * (eff if eff else 1.0)
        ok = cmax >= target_ctx
        print(f"{q:>8} {wall/1e9:>7.1f}G {cmax/1000:>8.0f}k {thr:>9.1f} {exp:>10.1f}  " + ("✓" if ok else i18n.t("✗ 文脈不足")))
        if ok:
            best = q          # 後ろほど高精度なので、満たす中で最後のものが最良
    if best:
        print(i18n.t("→ 目標 {ctx} を満たす中で最も高精度: {q}").format(ctx=f"{target_ctx:,}", q=best))
    else:
        print(i18n.t("→ この1台では目標文脈に届かない。台数を増やすか目標を下げる"))


def parse_claim(txt):
    """例: "11.4x at 1M kv/16 conc=16" / "8.3倍@32k,kv/10" """
    import re
    t = txt.lower().replace("，", ",")
    g = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(?:x|×|倍)", t)
    mult = float(g.group(1)) if g else None
    ctx = None
    m = re.search(r"@?\s*([0-9]+(?:\.[0-9]+)?)\s*(m|k|万)\b", t)
    if m:
        v, u = float(m.group(1)), m.group(2)
        ctx = int(v * (1_000_000 if u == "m" else 10000 if u == "万" else 1000))
    k = None
    m = re.search(r"(?:kv\s*/\s*|k\s*=\s*)([0-9]+(?:\.[0-9]+)?)", t)
    if m:
        k = float(m.group(1))
    conc = None
    m = re.search(r"(?:conc\s*=?\s*|並列\s*)([0-9]+)", t)
    if m:
        conc = int(m.group(1))
    return dict(mult=mult, ctx=ctx, k=k, conc=conc)


def claim_report(claim_txt, w_bytes, kv_per_tok, kv_const, vram_gb, default_k):
    c = parse_claim(claim_txt)
    print("\n" + i18n.t("=== 主張の検算 ==="))
    print(i18n.t("入力: {claim}  → 倍率 {mult}, 文脈 {ctx}, KV圧縮 1/{k}, 並列 {conc}").format(
        claim=claim_txt, mult=c["mult"], ctx=c["ctx"], k=c["k"] or default_k, conc=c["conc"]))
    if not c["mult"]:
        print(i18n.t('倍率が読めません。例: --claim "11.4x at 1M kv/16"'))
        return
    k = c["k"] or default_k
    ctx = c["ctx"] or 131072
    kv = kv_per_tok * ctx + kv_const
    W = w_bytes
    gmax = k  # 並列を無限に増やしても、KV圧縮率 k を超えない
    print(i18n.t("文脈 {ctx} のKV: {kv} GB ／ 重み(単流): {w} GB").format(
        ctx=f"{ctx:,}", kv=f"{kv/1e9:.1f}", w=f"{W/1e9:.1f}"))
    print(i18n.t("KV圧縮 1/{k} の理論上限（並列→∞）: {g}x").format(k=f"{k:.0f}", g=f"{gmax:.1f}"))
    if c["mult"] > gmax:
        print(i18n.t("→ 判定: 不成立。KV圧縮だけでは {g}x が上限（主張 {mult}x）。").format(
            g=f"{gmax:.1f}", mult=c["mult"]))
        print(i18n.t("   他の効果（注意の計算削減・量子化・投機デコード・ベースラインの非最適化）を"))
        print(i18n.t("   主張に含めている可能性が高い。内訳を要求すべき。"))
        return
    # 主張を満たすのに必要な並列数
    need = W * (c["mult"] - 1) / (kv * (1 - c["mult"] / k))
    print(i18n.t("→ この倍率を満たすのに必要な並列数: {need} 本").format(need=f"{need:.1f}"))
    mem = W + need * kv
    print(i18n.t("   その並列でのメモリ: {mem} GB（VRAM {vram} GB）").format(mem=f"{mem/1e9:.1f}", vram=vram_gb)
          + ("  " + i18n.t("✗ 載らない") if mem > vram_gb * 0.85 else "  " + i18n.t("収まる")))
    if c["conc"]:
        g = (W / c["conc"] + kv) / (W / c["conc"] + kv / k)
        print(i18n.t("   主張の並列 {conc} での上限: {g}x → ").format(conc=c["conc"], g=f"{g:.2f}")
              + (i18n.t("成立する") if g >= c["mult"] else i18n.t("成立しない")))
    if need <= 1:
        print(i18n.t("→ 判定: 単流でも成立する主張。条件としては妥当。"))
    elif mem > vram_gb * 0.85:
        print(i18n.t("→ 判定: 必要な並列数がVRAMに載らない。このハードでは到達不能。"))
    elif not c["conc"]:
        print(i18n.t("→ 判定: 条件不足。並列 {need} 本以上と明記されていない主張は検算できない。").format(need=f"{need:.0f}"))
    else:
        print(i18n.t("→ 判定: 条件付きで成立（並列数を満たす場合のみ）。"))




# ---------------------------------------------------------------- テキストから主張を抜く
CTX_RE = r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(万|億)?\s*(?:トークン|tokens?|tok\b)"
MULT_RE = r"([0-9]+(?:\.[0-9]+)?)\s*(?:倍|times|fold|x\b|×)"


def to_tokens(num, unit):
    v = float(str(num).replace(",", ""))
    return int(v * {"万": 1e4, "億": 1e8}.get(unit, 1))


def _conds(s0):
    import re
    m = re.search(r"\b(B300|B200|H200|H100|GB10|RTX\s*\d{4}|A100|TPU)\b", s0, re.I)
    ratio = re.search(r"([0-9]+)\s*[:：]\s*([0-9]+)(?!\s*%)", s0)
    hit = re.search(r"(?<![0-9.])([0-9]+)\s*%", s0)
    conc = re.search(r"(同時|並列|concurren\w*)\D{0,8}([0-9]+)", s0)
    ctxs = re.findall(CTX_RE, s0)
    return dict(gpu=(m.group(1) if m else None),
                ratio=(f"{ratio.group(1)}:{ratio.group(2)}" if ratio else None),
                hit=(int(hit.group(1)) if hit else None),
                conc=(int(conc.group(2)) if conc else None),
                ctx=(to_tokens(*ctxs[0]) if ctxs else None))


def extract_claims(text):
    import re
    sents = [x.strip() for x in re.split(r"(?<=[。．！？!?])\s*|\n+|(?<=[a-z])\.\s+", text) if x.strip()]
    conds = [_conds(x) for x in sents]
    out = []
    for i, s0 in enumerate(sents):
        mspans = [(m.start(), float(m.group(1))) for m in re.finditer(MULT_RE, s0)]
        cspans = [(m.start(), to_tokens(m.group(1), m.group(2))) for m in re.finditer(CTX_RE, s0)]
        if not mspans:
            continue
        mine = dict(conds[i])
        # 欠けている条件は前後の文から借りる（借用したことは明示）
        borrowed = set()
        for j in (i - 1, i + 1):
            if 0 <= j < len(sents):
                for key in ("gpu", "ratio", "conc", "ctx"):   # hit は借用しない（別の主張の%を拾うため）
                    if not mine.get(key) and conds[j].get(key):
                        mine[key] = conds[j][key]
                        borrowed.add(key)
        base = re.search(r"(変換前|ベースライン|baseline|比較|than\s+[A-Za-z0-9][\w4 .-]{2,30})", s0)
        metric = "per-gpu" if re.search(r"per\s*gpu|GPU\s*あたり|マルチクエリ|multi-?query", s0, re.I) else "stream"
        for pos, v in mspans:
            # 文内の文脈は、倍率にいちばん近いものを選ぶ（同距離なら前）
            ctx_here = None
            if cspans:
                ctx_here = min(cspans, key=lambda cs: (abs(cs[0] - pos), cs[0] > pos))[1]
            out.append(dict(mult=float(v),
                            ctx=(ctx_here if ctx_here else mine["ctx"]), gpu=mine["gpu"], ratio=mine["ratio"],
                            hit=mine["hit"], conc=mine["conc"],
                            borrowed=sorted(borrowed),
                            base=(base.group(1).strip() if base else None),
                            metric=metric,
                            text=s0[:110]))
    return out


def text_report(text, k_default):
    claims = extract_claims(text)
    print("\n" + i18n.t("=== テキストから抽出した主張: {n}件 ===").format(n=len(claims)))
    if not claims:
        print(i18n.t("倍率（〜倍 / 〜x）が見つかりませんでした。"))
        return
    seen = set()
    for i, c in enumerate(claims, 1):
        key = (c["mult"], c["ctx"], c["gpu"])
        if key in seen:
            continue
        seen.add(key)
        missing = []
        if not c["ctx"]:
            missing.append(i18n.t("文脈長"))
        if not c["gpu"]:
            missing.append(i18n.t("GPU"))
        if not c["conc"]:
            missing.append(i18n.t("並列数"))
        if not c["ratio"]:
            missing.append(i18n.t("入出力比"))
        if not c["hit"]:
            missing.append(i18n.t("KVキャッシュヒット率"))
        if not c["base"]:
            missing.append(i18n.t("比較対象"))
        print("\n" + i18n.t("#{n} {mult}倍").format(n=len(seen), mult=c["mult"])
              + (i18n.t(" @ {ctx} トークン").format(ctx=f"{c['ctx']:,}") if c["ctx"] else i18n.t(" @ 文脈不明")))
        b = i18n.t("（{keys}は近傍の文から）").format(keys="/".join(c["borrowed"])) if c.get("borrowed") else ""
        print(i18n.t("   読み取れた条件: GPU={gpu} 入出力比={ratio} ヒット={hit}% 並列={conc} 比較対象={base}{borrowed}").format(
            gpu=c["gpu"] or i18n.t("不明"), ratio=c["ratio"] or i18n.t("不明"),
            hit=c["hit"] or i18n.t("不明"), conc=c["conc"] or i18n.t("不明"),
            base=c["base"] or i18n.t("不明"), borrowed=b))
        print(i18n.t("   欠けている条件: {missing}").format(
            missing=", ".join(missing) if missing else i18n.t("なし")))
        print(i18n.t("   原文: {text}").format(text=c["text"]))
        if c.get("metric") == "per-gpu":
            print(i18n.t("   → メトリクスが「GPUあたり・多クエリ」。単流の上限式とは比較できない（別の土俵）"))
        elif c["mult"] > k_default:
            print(i18n.t("   → KV圧縮 1/{k} では {km}倍が上限。この倍率は他の効果を含む").format(
                k=f"{k_default:.0f}", km=f"{k_default:.1f}"))
    print("\n" + i18n.t("=== 判定の考え方 ==="))
    print(i18n.t("・並列数が書かれていない倍率は検算できない（KVは並列で共有されないため）"))
    print(i18n.t("・KV圧縮率が書かれていなければ、その倍率の上限が決まらない"))
    print(i18n.t("・「最大」「up to」は上限の主張なので、代表値として読まない"))



# ---------------------------------------------------------------- モデルの数値だけ取り出す

def params_from_config(cfg):
    """config だけで総数と活性を組む（APIの safetensors が無い/gated の時の受け皿）。"""
    h = int(cfg.get("hidden_size") or 0)
    L = int(cfg.get("num_hidden_layers") or 0)
    V = int(cfg.get("vocab_size") or 0)
    if not (h and L):
        return None, None
    inter = int(cfg.get("intermediate_size") or 0)
    m = int(cfg.get("moe_intermediate_size") or 0)
    E = int(cfg.get("n_routed_experts") or cfg.get("num_experts") or 0)
    topk = int(cfg.get("num_experts_per_tok") or 0)
    shared = int(cfg.get("n_shared_experts") or 0)
    types = cfg.get("mlp_layer_types") or []
    n_sparse = sum(1 for x in types if str(x).lower() in ("sparse", "moe", "expert")) if types else (
        L - int(cfg.get("first_k_dense_replace") or 0) if E else 0)
    n_dense = L - n_sparse
    attn = 4 * h * h                    # q/k/v/o の概算（線形注意は過大評価ぎみ）
    emb = 2 * V * h if not cfg.get("tie_word_embeddings") else V * h
    total = emb + L * attn
    active = emb + L * attn
    if E and m and topk:
        per = 3 * h * m
        total += n_sparse * E * per + n_dense * (3 * h * inter if inter else 0)
        active += n_sparse * (topk + shared) * per + n_dense * (3 * h * inter if inter else 0)
    else:
        total += L * (3 * h * inter if inter else 0)
        active = total
    return int(total), int(active)


def _real_weight_bytes(repo, total):
    """HFのsiblingsから重みファイルの実サイズを合計。全ファイルにサイズがある時だけ返す。"""
    try:
        d = hf(f"/api/models/{repo}?blobs=true")
    except Exception:
        return None, None
    sibs = d.get("siblings") or []
    wf = [x for x in sibs if (x.get("rfilename") or "").lower().endswith((".safetensors", ".gguf", ".bin", ".photon"))]
    if not wf or any(not x.get("size") for x in wf):
        return None, None
    real = sum(int(x["size"]) for x in wf)
    b_eff = (real / total) if (total and real) else None
    # 同じrepoに複数の精度が同居していると合計が膨らむ（bf16超は異常）。その時は式に戻す
    if b_eff and not (0.2 <= b_eff <= 3.0):
        return None, None
    return real, b_eff


def model_stats(repo, bits, active_override=None):
    cfg, raw = get_config(repo)
    try:
        meta = hf(f"/api/models/{repo}") or {}
    except Exception:
        meta = {}          # gated は 401 が返る。total 無しでも進む
    L = cfg.get("num_hidden_layers")
    kvh = cfg.get("num_key_value_heads")
    hd = cfg.get("head_dim") or (cfg.get("hidden_size") // cfg.get("num_attention_heads") if cfg.get("num_attention_heads") else None)
    mix, _ = layer_mix(cfg)
    n_full = mix.get("full_attention", 0)
    n_slide = mix.get("sliding_attention", 0)
    n_linear = mix.get("linear_attention", 0)
    win = cfg.get("sliding_window") or 0
    used, note = active_params(repo, cfg, meta)
    total = (meta.get("safetensors") or {}).get("total")
    act = used
    hint = name_active_hint(repo)
    if active_override:
        act = parse_active_arg(active_override)
    elif hint and act and abs(act - hint) / hint > 0.15:
        act = hint          # 名前のA表記を優先（推定より信頼できる）
    b = DTYPE_BYTES[bits] if bits in DTYPE_BYTES else float(bits) / 8
    # 実際の配布ファイルの合計（分かる時だけ）。量子化の実効バイト幅をこれで補正する
    real, b_eff = _real_weight_bytes(repo, total)
    upper = 2.2 if bits == "bf16" else 1.2
    if b_eff and (b_eff < 0.2 or b_eff > upper):
        real, b_eff = None, None      # 複数variant同居（bf16と量子化の同梱など）は式に戻す
    if b_eff:
        b = b_eff          # 実ファイルの平均バイト幅（fp4専門家＋fp8注意の混合を表す）
    mla = bool(cfg.get("qk_rope_head_dim"))   # DeepSeek系のMLAは、この式（GQA前提）でKVを出せない
    quant = bool(raw.get("quantization_config"))
    kv_tok = 0 if mla else (2 * n_full * kvh * hd * b if (kvh and hd) else 0)
    kv_const = 2 * n_slide * kvh * hd * b * win if (kvh and hd and win) else 0
    mp = None
    for key in ("max_position_embeddings", "max_seq_len", "seq_length"):
        if cfg.get(key):
            mp = int(cfg[key]); break
    estimated = False
    if not act or (total and act >= total and (cfg.get("n_routed_experts") or cfg.get("num_experts"))):
        t_est, a_est = params_from_config(cfg)
        if a_est:
            act, estimated = a_est, True
            if not total:
                total = t_est
    act_is_total = bool(cfg.get("n_routed_experts") or cfg.get("num_experts")) and act == total
    w = act * b if act else None
    return dict(repo=repo, act=act, w=w, used=used or act, mla=mla, quant=quant,
                act_is_total=act_is_total, estimated=estimated, params_total=total,
                real_bytes=real, bits_eff=b_eff,
                w_all=((total or used or act) * b) if (total or used or act) else None,
                kv_tok=kv_tok, kv_const=kv_const,
                full=n_full, slide=n_slide, linear=n_linear, kvh=kvh, hd=hd,
                win=win, max_pos=mp, cfg=cfg)


def hw_capacity(st, hw_key, n):
    p = HW[hw_key]
    vram = n * p["vram"] - p["ovh"] * n
    bw = n * p["bw"] * (TP_EFF if n > 1 else 1.0)
    kv_budget = vram * 0.85 * 1e9 - st.get("w_all", st["w"])
    if kv_budget <= 0:
        return dict(fit=False, ctx=0.0, thr=bw / (st["w"] / 1e9), vram=vram, bw=bw)
    ctx = kv_budget / st["kv_tok"] if st["kv_tok"] else float("inf")
    if st["max_pos"]:
        ctx = min(ctx, st["max_pos"])
    return dict(fit=True, ctx=ctx, thr=bw / (st["w"] / 1e9), vram=vram, bw=bw)


def fmt_ctx(c):
    if c == float("inf"):
        return i18n.t("依存小")
    if c < 1000:
        return "—"
    return f"{c/1000:.0f}k" if c < 1e6 else "1M+"


def compare(repo_a, repo_b, bits, hw, n, target_ctx, active_a=None, active_b=None):
    A = model_stats(repo_a, bits, active_a)
    B = model_stats(repo_b, bits, active_b)
    ca, cb = hw_capacity(A, hw, n), hw_capacity(B, hw, n)
    eff = eff_for(hw)
    print("\n" + i18n.t("=== 比較（{hw} ×{n} / {bits} / 目標 {ctx}）===").format(
        hw=HW[hw]["name"], n=n, bits=bits, ctx=f"{target_ctx:,}"))
    print(f"{'':<22} {'A':>20} {'B':>20}")
    rows = [
        (i18n.t("モデル"), repo_a, repo_b),
        (i18n.t("活性パラメータ"), f"{A['act']/1e9:.1f}B", f"{B['act']/1e9:.1f}B"),
        (i18n.t("重み/トークン"), f"{A['w']/1e9:.1f} GB", f"{B['w']/1e9:.1f} GB"),
        (i18n.t("KV/トークン"), f"{A['kv_tok']/1024:.0f} KB", f"{B['kv_tok']/1024:.0f} KB"),
        (i18n.t("層 (full/slide/linear)"), f"{A['full']}/{A['slide']}/{A['linear']}", f"{B['full']}/{B['slide']}/{B['linear']}"),
        (i18n.t("交差文脈"), fmt_ctx(A['w']/A['kv_tok'] if A['kv_tok'] else float('inf')),
                   fmt_ctx(B['w']/B['kv_tok'] if B['kv_tok'] else float('inf'))),
        (i18n.t("最大文脈"), (fmt_ctx(ca['ctx']) if ca['fit'] else i18n.t("✗ 載らない")),
                    (fmt_ctx(cb['ctx']) if cb['fit'] else i18n.t("✗ 載らない"))),
        (i18n.t("理論tok/s"), f"{ca['thr']:.1f}", f"{cb['thr']:.1f}"),
        (i18n.t("期待tok/s"), (f"{ca['thr']*(eff or 1):.1f}" if eff else "—"), (f"{cb['thr']*(eff or 1):.1f}" if eff else "—")),
    ]
    for label, va, vb in rows:
        print(f"{label:<22} {va:>20} {vb:>20}")
    if A["linear"] or B["linear"]:
        print(i18n.t("※ linear層の状態量は含まない（KVは下限）。MLA等の圧縮も不明"))
    ok_a = ca["fit"] and ca["ctx"] >= target_ctx
    ok_b = cb["fit"] and cb["ctx"] >= target_ctx
    if ok_a and ok_b:
        faster = "A" if ca["thr"] > cb["thr"] else "B"
        print(i18n.t("→ 両方とも目標文脈に載る。速いのは {faster}（理論値）").format(faster=faster))
    elif ok_a:
        print(i18n.t("→ 目標文脈に載るのは A だけ"))
    elif ok_b:
        print(i18n.t("→ 目標文脈に載るのは B だけ"))
    else:
        print(i18n.t("→ どちらも目標文脈に載らない"))


def read_card(repo, max_tables=3, max_rows=8):
    """HFのモデルカードから markdown の表を抜いて、数字の行だけ見せる。"""
    import re
    url = f"https://huggingface.co/{repo}/raw/main/README.md"
    try:
        txt = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "box-xray"}), timeout=30).read().decode("utf-8", "ignore")
    except Exception as e:
        print(i18n.t("カードの取得に失敗: {err}").format(err=e))
        return
    lines = txt.splitlines()
    tables, cur = [], []
    for ln in lines:
        if ln.strip().startswith("|"):
            cur.append(ln.rstrip())
        else:
            if len(cur) >= 3:
                tables.append(cur)
            cur = []
    if len(cur) >= 3:
        tables.append(cur)
    print("\n" + i18n.t("=== モデルカードの表: {n}件（数字を含む先頭 {m}件）===").format(n=len(tables), m=max_tables))
    shown = 0
    for t in tables:
        body = [r for r in t[2:] if re.search(r"[0-9]", r)]
        if len(body) < 2:
            continue
        cells0 = [c.strip() for c in t[0].strip().strip("|").split("|")]
        print("\n" + i18n.t("[表{n}] 列: {cols}  行数 {rows}").format(n=shown+1, cols=" / ".join(cells0[:6]), rows=len(body)))
        for r in body[:max_rows]:
            cells = [c.strip() for c in r.strip().strip("|").split("|")]
            print("   " + " | ".join(cells[:6]))
        if len(body) > max_rows:
            print(i18n.t("   … 他 {n} 行").format(n=len(body)-max_rows))
        shown += 1
        if shown >= max_tables:
            break
    if shown == 0:
        print(i18n.t("数字を含む表が見つかりませんでした"))


def list_models(repos, bits, hw, n, target_ctx, active_map):
    print("\n" + i18n.t("=== 一覧（{hw} ×{n} / {bits} / 目標 {ctx}）===").format(
        hw=HW[hw]["name"], n=n, bits=bits, ctx=f"{target_ctx:,}"))
    print(f"{'model':<42} {i18n.t('活性'):>6} {'KV/tok':>7} {i18n.t('交差'):>7} {i18n.t('最大文脈'):>8} {i18n.t('期待tok/s'):>9} " + i18n.t("判定"))
    eff = eff_for(hw)
    for r in repos:
        try:
            st = model_stats(r, bits, active_map.get(r))
            c = hw_capacity(st, hw, n)
        except Exception as e:
            print(f"{r:<42} " + i18n.t("取得失敗（{err}）").format(err=str(e)[:30]))
            continue
        verdict = "✓" if (c["fit"] and c["ctx"] >= target_ctx) else (i18n.t("✗ 文脈不足") if c["fit"] else i18n.t("✗ 載らない"))
        exp = f"{c['thr']*(eff or 1):.1f}"
        print(f"{r:<42} {st['act']/1e9:>5.1f}B {st['kv_tok']/1024:>6.0f}K {fmt_ctx(st['w']/st['kv_tok'] if st['kv_tok'] else float('inf')):>7} "
              f"{fmt_ctx(c['ctx']) if c['fit'] else '—':>8} {exp:>9} {verdict}")
    print(i18n.t("※ linear層の状態量は含まない（KVは下限）。活性は名前のA表記かconfig推定"))


def main():
    i18n.preset(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", default="-")
    ap.add_argument("--bits", default="8", choices=list(DTYPE_BYTES))
    ap.add_argument("--ctx", nargs="+", type=int, default=[32768, 131072, 1048576])
    ap.add_argument("--conc", nargs="+", type=int, default=[1, 8, 32])
    ap.add_argument("--k", type=float, default=8.0, help="KV compression factor claimed by the paper/vendor (e.g. 8 or 16)")
    ap.add_argument("--active", default=None, help=i18n.t("活性パラメータの上書き（例 3B / 3.8B / 4395325006）"))
    ap.add_argument("--claim", default=None, help=i18n.t('主張の検算 例: "11.4x at 1M kv/16 conc=16"'))
    ap.add_argument("--hw", default="gb10", choices=list(HW), help=i18n.t("対象ハード"))
    ap.add_argument("--n", type=int, default=1, help=i18n.t("台数（TP）"))
    ap.add_argument("--fit", action="store_true", help=i18n.t("量子化ごとの適合表を出す（--ctx の先頭を目標文脈に使う）"))
    ap.add_argument("--measured", type=float, default=None, help=i18n.t("手元の実測 tok/s。校正として保存し、次回から期待値に使う"))
    ap.add_argument("--json", action="store_true", help=i18n.t("結果をJSONで出す"))
    ap.add_argument("--vs", default=None, help=i18n.t("比較する2つ目のモデル（HF repo）"))
    ap.add_argument("--card", action="store_true", help=i18n.t("モデルカードの表（ベンチ）を抜き出す"))
    ap.add_argument("--list", default=None, help=i18n.t("複数モデルをカンマ区切りで一覧比較"))
    ap.add_argument("--text", default=None, help=i18n.t("主張を含むテキスト（URL / ファイルパス / 文字列）"))
    ap.add_argument("--max-chars", type=int, default=200000, help=i18n.t("本文の上限文字数"))
    i18n.add_lang_arg(ap)
    a = ap.parse_args()
    i18n.set_lang(a.lang or i18n.LANG)
    if a.text:
        import os as _os
        src = a.text
        if src.startswith(("http://", "https://")):
            print(i18n.t("取得中: {src}").format(src=src))
            t = fetch_url(src)
        elif _os.path.exists(src):
            t = open(src, encoding="utf-8").read()
        else:
            t = src
        if a.max_chars:
            t = t[:a.max_chars]
        text_report(t, a.k)
        if a.repo == "-":
            return
    if a.list:
        repos = [x.strip() for x in a.list.split(",") if x.strip()]
        list_models(repos, a.bits, a.hw, a.n, a.ctx[0], {})
        return
    if a.vs:
        compare(a.repo, a.vs, a.bits, a.hw, a.n, a.ctx[0], a.active, None)
        return
    if a.card:
        read_card(a.repo)
        return
    analyse(a.repo, a.bits, a.ctx, a.conc, a.k, a.active, a.claim, a.hw, a.n, a.fit, a.measured, a.json)


if __name__ == "__main__":
    main()