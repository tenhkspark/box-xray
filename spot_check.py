#!/usr/bin/env python3
"""spot_check — 主張を拾って、判定できる型だけ機械で判定する。

対応する出所:
  huggingface.co/<repo>   モデルカード（frontmatter の base_model を使う）
  github.com/<o>/<r>      README
  note.com/<...>          記事（HTML → 本文）
  x.com/...               本文の取得は不可。--text で貼るか、x_search の結果を渡す
  その他の URL           HTML → 本文

判定の型:
  倍率(x/倍) … 帯域モデルから上限を出す（decode前提）
  文脈(k/M)  … config の max_position_embeddings と突き合わせる
  tok/s      … ハードが本文にあれば帯域の上限と比べる
  ベンチ(%)  … 条件（shot/tool/thinking）が本文にあるかだけ見る
  時刻(ms/s) … 判定不能（prefillは計算律速で、この道具のモデルは適用外）

不明は「判定不能」と書き、理由を付ける。推測で埋めない。
"""
import argparse
import json
import subprocess
import os
import re
import sys
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import i18n  # noqa: E402
import model_xray as mx
import reader_agent as ra  # noqa: E402


# ---------------------------------------------------------------- 取得
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PAPER_URL = re.compile(r"arxiv\.org|openreview\.net|proceedings|/\.pdf|\.pdf(?:$|\?)", re.I)
NOISE_CTX = re.compile(r"faster|speedup|speed-up|throughput|times|倍|高速|スループット|tok/s|tpm|reduc(?:e|es|ed|tion)?|increase[ds]?|memory|kv|削減|増加|メモリ", re.I)


def sanitize(text):
    """PDF/HTMLの制御文字と不可視の区切りを落とす（0\x0bs のような化けた数値を消す）。"""
    t = CTRL.sub(" ", (text or "").replace("\t", " "))
    t = t.replace("\u00ad", "").replace("\u200b", "").replace("\xa0", " ")
    return t


def is_noise_claim(c):
    """単位や文脈の無い裸の数値（9,s / 5x / 年号）は主張として扱わない。桁区切り(1,856)は残す。"""
    v = str(c.get("value") or "").strip()
    v = re.sub(r"\.0$", "", v)
    unit = str(c.get("unit") or "")
    quote = str(c.get("quote") or "").strip()
    q = str(c.get("quote") or "").strip()
    if not v:
        return True
    if re.search(r"[\x00-\x1f]", v):                 # 制御文字
        return True
    if re.search(r"\d,\D|\D,\d|,\s*$", v):         # 「9,s」型。桁区切りは通す
        return True
    if re.fullmatch(r"(?:19|20)\d{2}", v):
        if re.fullmatch(r"(?:19|20)\d{2}", q):
            return True
        if not re.search(r"tok/s|tokens|ctx|GB|GiB|×|\bx\b|params|bits|k\b", q, re.I):
            return True                                # 年号。単位つきの 2048 tok/s 等は残す
    if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:x|×|倍)", quote):
        if not NOISE_CTX.search(quote + " " + str(c.get("context") or "")):
            return True
    return False


def is_paper(url):
    return bool(url and PAPER_URL.search(url))

def strip_html(html):
    html = re.sub(r"(?is)<(script|style|nav|header|footer)[^>]*>.*?</\1>", " ", html)
    text = re.sub(r"(?s)<[^>]+>", "\n", html)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


EXTRACT = {"tool": "", "warn": False}
CARD_OPEN = None   # エージェントが読み取った条件の開示数（run ごとに設定）


def pdf_quality(t):
    """(非空白字数, 数値トークン数, 短行率, 列結合率)。抽出の欠落と崩れを数で見る。"""
    ns = len(re.sub(r"\s+", "", t))
    nums = len(re.findall(r"\d+(?:\.\d+)?", t))
    lines = [l for l in t.splitlines() if l.strip()]
    n = max(1, len(lines))
    short = sum(1 for l in lines if len(l.strip()) < 40) / n
    merged = sum(1 for l in lines if len(l) > 120 and re.search(r"\S\s{4,}\S", l)) / n
    return ns, nums, short, merged


def pick_pdf_text(cands):
    """数値の欠落が無い候補の中から、非空白字数が多いものを採る。崩れは別に警告する。"""
    best_nums = max(q[1] for _, _, q in cands)
    ok = [(t, tool, q) for t, tool, q in cands if q[1] >= best_nums * 0.98]
    ok.sort(key=lambda x: x[2][0], reverse=True)
    t, tool, q = ok[0]
    worst_nums = min(x[2][1] for x in cands)
    floor = max(2, int(best_nums * 0.02))
    lost = (best_nums - worst_nums) >= floor
    plain_merged = min(x[2][3] for x in cands)
    jumped = ("layout" in tool) and (q[3] - plain_merged > 0.10)
    warn = lost or jumped or q[2] > 0.65 or q[3] > 0.15
    return tool, t, warn


def pdf_to_text(raw):
    """PDFのバイト列を本文に。pdftotext があれば使い、無ければ pypdf。"""
    import os
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as fh:
        fh.write(raw)
        path = fh.name
    cands = []
    for args in (["-layout"], []):
        try:
            out = subprocess.run(["pdftotext"] + args + [path, "-"], capture_output=True, timeout=120)
            if out.returncode == 0 and out.stdout.strip():
                t = out.stdout.decode("utf-8", "ignore")
                cands.append((t, "pdftotext" + (" -layout" if args else ""), pdf_quality(t)))
        except Exception:
            pass
    if cands:
        tool, txt, warn = pick_pdf_text(cands)
        EXTRACT["tool"] = tool
        EXTRACT["warn"] = warn
        return txt
    try:
        import pypdf
        rd = pypdf.PdfReader(path)
        txt = "\n".join((p.extract_text() or "") for p in rd.pages)
        q = pdf_quality(txt)
        EXTRACT["tool"] = "pypdf"
        EXTRACT["warn"] = q[2] > 0.65 or q[3] > 0.15
        return txt
    except Exception:
        return ""
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def fetch(url, timeout=40):
    if not re.match(r"https?://", url):
        raise ValueError(f"only http(s) URLs are fetched: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 spot_check"})
    raw = urllib.request.urlopen(req, timeout=timeout).read()
    if raw[:5] == b"%PDF-" or url.lower().endswith(".pdf"):
        txt = pdf_to_text(raw)
        if txt.strip():
            return txt
    return raw.decode("utf-8", "ignore")


def resolve(url):
    """(kind, text, model_repo) を返す。"""
    u = url.strip()
    m = re.match(r"https?://huggingface\.co/([\w.\-]+/[\w.\-]+)", u)
    if m:
        repo = m.group(1)
        try:
            txt = fetch(f"https://huggingface.co/{repo}/raw/main/README.md")
        except Exception:
            txt = strip_html(fetch(u))
        base = re.search(r"^base_model:\s*([\w.\-]+/[\w.\-]+)", txt, re.M)
        return "hf", txt, (base.group(1) if base else repo)
    m = re.match(r"https?://github\.com/([\w.\-]+)/([\w.\-]+)", u)
    if m:
        o, r = m.group(1), m.group(2)
        for br in ("main", "master"):
            for fn in ("README.md", "readme.md", "README.rst"):
                try:
                    return "github", fetch(f"https://raw.githubusercontent.com/{o}/{r}/{br}/{fn}", timeout=12), None
                except Exception:
                    continue
        return "github", strip_html(fetch(u)), None
    if "x.com/" in u or "twitter.com/" in u:
        return "x", "", None
    return "web", strip_html(fetch(u)), None


MODEL_ARG = re.compile(r"(?:--model(?:[= ]|\s+)|(?:MODEL|MODEL_NAME|HF_MODEL|SERVED_MODEL_NAME|MODEL_ID|BASE_MODEL)\s*[=:]\s*)"
                       r"['\"]?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]{2,60})", re.I)


def model_from_repo(url, text="", limit=6):
    """GitHub の起動スクリプトから HF のモデルIDを拾う（README に書かれていない時）。

    本文に出てくる .sh と start.sh を見て、--model / MODEL= の値を取り、
    config が引けるものだけ返す（存在しないIDを掴まない）。
    """
    m = re.search(r"github\.com/([^/]+)/([^/#?]+)", url or "")
    if not m:
        return None
    slug = f"{m.group(1)}/{m.group(2)}"
    names = re.findall(r"([A-Za-z0-9_.-]+\.sh)\b", text or "")
    names = list(dict.fromkeys(["start.sh"] + [n for n in names if re.search(r"start|serve|run|launch", n, re.I)] + names))[:min(limit, 3)]
    started = __import__("time").time()
    for br in ("main", "master"):
        for fn in names:
            if __import__("time").time() - started > 40:
                return None          # 起動スクリプト探しに時間を掛けない（無いリポジトリが多い）
            try:
                t = fetch(f"https://raw.githubusercontent.com/{slug}/{br}/{fn}", timeout=8)
            except Exception:
                continue
            for cand in MODEL_ARG.findall(t):
                cand = cand.strip("./")
                if re.search(r"\.(md|py|sh|json)$", cand):
                    continue
                try:
                    if mx.get_config(cand):
                        return cand
                except Exception:
                    continue
    return None


FAMILY_OWNER = {"DeepSeek": "deepseek-ai", "Qwen": "Qwen", "Gemma": "google", "GLM": "zai-org",
                "MiniMax": "MiniMaxAI", "Step": "stepfun-ai", "Llama": "meta-llama",
                "Mistral": "mistralai", "Leanstral": "mistralai", "Nemotron": "nvidia",
                "Cosmos": "nvidia", "Phi": "microsoft"}

THIRD_PARTY = ("mia-ailab", "unsloth", "incoai", "lukealonso", "jarrelscy", "dealignai",
               "wrldsuksgo2mars", "sapidlabs", "drowzeys", "lovesenko")
BASE_ORGS = ("zai-org", "Qwen", "deepseek-ai", "nvidia", "thinkingmachines", "ornith-ai",
             "mistralai", "meta-llama", "google", "MiniMaxAI", "stepfun-ai")


_CFG_MEMO = {}


def _cfg_ok(repo):
    if repo in _CFG_MEMO:
        return _CFG_MEMO[repo]
    try:
        mx.get_config(repo)
        _CFG_MEMO[repo] = True
    except Exception:
        _CFG_MEMO[repo] = False
    return _CFG_MEMO[repo]


def resolve_repo(cand):
    """config が引けるまで、接尾辞を落とす／本家のorgを試す。gated・GGUF の受け皿。

    第三者（MLX/AWQ等の別variant）を掴むと構成が変わるので、orgの一致を優先する。
    """
    if _cfg_ok(cand):
        return cand
    org, _, name = cand.partition("/")
    tries = []
    cur = name
    chain = [name]
    for _ in range(5):
        nxt = re.sub(r"[-_][^-_]+$", "", cur)
        if nxt == cur or not nxt:
            break
        cur = nxt
        chain.append(cur)
        tries.append(f"{org}/{cur}")
    # 本家（モデル名の頭から配布元orgを引く）— 接尾辞を落とした各段も試す
    fam = None
    for f, o in FAMILY_OWNER.items():
        if name.lower().startswith(f.lower()):
            fam = o
            break
    if fam and fam != org:
        for nm in chain:
            tries.append(f"{fam}/{nm}")
    for alt in tries:
        if _cfg_ok(alt):
            return alt
    # HF 検索は「同じorg」か「本家org＋名前の前方一致」だけ
    try:
        hits = mx.hf(f"/api/models?search={name}&limit=8") or []
    except Exception:
        hits = []
    for h in hits:
        hid = h.get("id") or h.get("modelId") or ""
        if "/" not in hid:
            continue
        h_org, _, h_name = hid.partition("/")
        same_org = h_org.lower() == org.lower()
        same_fam = fam and h_org == fam and (h_name.lower().startswith(name.lower()[:8]) or name.lower().startswith(h_name.lower()[:8]))
        if not (same_org or same_fam):
            continue
        if _cfg_ok(hid):
            return hid
    return None


ALIASES = (
    (r"qwen\s*4[\s-]*35\s*b(?:[\s-]*a3\s*b)?", "Qwen/Qwen4-35B-A3B"),
    (r"qwen\s*3(?:\.\d)?[\s-]*32\s*b", "Qwen/Qwen3-32B"),
    (r"qwen\s*3(?:\.\d)?[\s-]*8\s*b", "Qwen/Qwen3-8B"),
    (r"gemma\s*4[\s-]*26\s*b", "google/gemma-4-26B-A4B-it"),
    (r"llama[\s-]*3\.1[\s-]*8\s*b", "meta-llama/Llama-3.1-8B"),
)


def detect_model_in_text(text, limit=20):
    """本文の org/name を HF の repo とみなして config を引く。HF のURL由来を先に見る。"""
    t = text or ""
    cands = []
    for rx, repo in ALIASES:
        if re.search(rx, t, re.I):
            cands.append(repo)
    # 1) huggingface.co のURL（いちばん確実）
    for m in re.finditer(r"huggingface\.co/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]{2,60})", t):
        cands.append(f"{m.group(1)}/{m.group(2)}")
    # 2) 素の org/name（ホスト名・ファイル名・列挙URLを除く）
    for m in re.finditer(r"\b([A-Za-z0-9][A-Za-z0-9_.-]{1,30})/([A-Za-z0-9][A-Za-z0-9_.-]{1,60})\b", t):
        cands.append(f"{m.group(1)}/{m.group(2)}")
    def score(c):
        org, _, nm = c.partition("/")
        s = 0
        if org in BASE_ORGS:
            s += 3
        if re.search(r"NVFP4|FP8|FP4|BF16", nm, re.I):
            s += 2
        if re.search(r"MLX|AWQ|GPTQ|GGUF|4bit|8bit|bnb|GGML", nm, re.I):
            s -= 3
        return s

    cands = list(dict.fromkeys(cands))
    cands.sort(key=score, reverse=True)
    seen = []
    for cand in cands:
        low = cand.lower()
        if low.endswith((".git", ".md", ".py", ".sh", ".json", ".yml", ".yaml", ".png", ".jpg")):
            continue
        if re.match(r"^(x\.com|twitter\.com|github\.com|img\.shields\.io|ko-fi\.com|storage\.ko-fi\.com|"
                    r"huggingface\.co|docs\.|src\.|scripts\.|assets\.|config\.|collections\.|sponsors\.)", low):
            continue
        if low.split("/")[-1] in ("commits", "issues", "releases", "blob", "tree", "raw", "wiki", "sponsors",
                                  "actions", "pull", "tags", "discussions", "settings", "archive", "compare",
                                  "network", "stargazers", "watchers", "screenshot.png"):
            continue          # GitHub のURLのパス部分を repo 名と取り違えない
        if cand in seen:
            continue
        seen.append(cand)
        if len(seen) > limit:
            break
        r = resolve_repo(cand)
        if r:
            return r
    return None


# ---------------------------------------------------------------- 主張の抽出
NUMRE = r"(\d[\d,]*(?:\.\d+)?)"
PAT = [
    ("ratio", re.compile(r"(?<![A-Za-z0-9.])" + NUMRE + r"\s*(?:×|x\b|倍)", re.I)),
    ("ratio", re.compile(r"(?<![A-Za-z0-9.])(\+?\d[\d,]*(?:\.\d+)?)\s*%\s*\)?\s*(?:faster|boost|speedup|speed-?up|improvement|高速|向上|改善)", re.I)),
    ("toks", re.compile(NUMRE + r"\s*(?:tok/s|t/s|tokens?/s|tok/sec|tokens?\s+(?:per|a)\s+second|tps|トークン/秒|字/秒|tok/秒)", re.I)),
    ("toks", re.compile(r'"?tokens?_per_sec"?\s*:\s*(' + NUMRE[1:-1] + r')')),
    ("ctx", re.compile(NUMRE + r"\s*(k|K|M|万)?\s*(?:tokens?|トークン|文脈|context|ctx|上下文|컨텍스트|문맥)", re.I)),
    ("kv", re.compile(r"(?:KV|キャッシュ|KVキャッシュ)[^。\n]{0,24}?" + NUMRE + r"\s*%")),
    ("pct", re.compile(NUMRE + r"\s*%")),
    ("time", re.compile(NUMRE + r"\s*(ms|ミリ秒|秒|\bs\b)")),
    ("size", re.compile(r"(?<![A-Za-z0-9./_-])(\d[\d,]*(?:\.\d+)?)\s*B(?![A-Za-z0-9-])", re.I)),
    ("mem", re.compile(r"(?<![A-Za-z0-9./_-])(\d[\d,]*(?:\.\d+)?)\s*(?:GB|GiB|MB|TB)\b", re.I)),
]

BENCH_WORDS = ("MMLU", "GPQA", "AIME", "LiveCodeBench", "Codeforces", "HLE", "BBEH",
               "Tau2", "MRCR", "IFEval", "HumanEval", "SWE-bench", "MMMU", "GSM8K")
HW_WORDS = {"RTX PRO 6000": "rtxpro6000", "PRO 6000": "rtxpro6000",
            "H200": "h200", "H100": "h100", "B200": "b200", "A100": "a100",
            "5090": "rtx5090", "4090": "rtx4090", "3090": "rtx3090", "5080": "rtx5080", "5070Ti": "rtx5070ti", "5070 Ti": "rtx5070ti", "Strix Halo": "strixhalo",
            "GB10": "gb10", "Spark": "gb10", "M3 Ultra": "m3ultra", "M4 Max": "m4max"}


def line_at(text, pos):
    """その位置を含む行（表の行・箇条書きの1行）。文脈の取り違えを防ぐ。"""
    lo = text.rfind("\n", 0, pos) + 1
    hi = text.find("\n", pos)
    return text[lo:hi if hi >= 0 else len(text)].strip()


def sentence_at(text, pos, window=110):
    lo = max(0, pos - window)
    hi = min(len(text), pos + window)
    frag = text[lo:hi].replace("\n", " ")
    return re.sub(r"\s+", " ", frag).strip()


UNIT_TOKS = re.compile(r"tok/s|tokens?/s|tokens?\s+per\s+second|\btps\b", re.I)
CELLNUM = re.compile(r"^(\d[\d,]*(?:\.\d+)?)$")


def _cells(line):
    s = line.strip()
    if not s.startswith("|"):
        return None
    return [c.strip().strip("`").strip() for c in s.strip("|").split("|")]


def table_claims(text):
    """表のセル内の tok/s を拾う（列見出しが tok/s の表だけ）。行ラベルを文脈に入れる。"""
    out = []
    lines = text.splitlines(keepends=True)
    starts, pos = [], 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln)
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        j = i
        block = []
        while j < len(lines) and lines[j].lstrip().startswith("|"):
            block.append(j)
            j += 1
        header = _cells(lines[block[0]]) if block else None
        if header and len(block) >= 2 and any(UNIT_TOKS.search(h or "") for h in header):
            for k in block[1:]:
                raw = lines[k].strip()
                if re.match(r"^\|[\s:|-]+\|?$", raw):
                    continue
                cells = _cells(lines[k])
                if not cells or len(cells) != len(header):
                    continue
                label = cells[0]
                for ci, cell in enumerate(cells[1:], start=1):
                    if not UNIT_TOKS.search(header[ci] or ""):
                        continue          # tok/s の列だけ。TTFT・tokens・KV の列は見ない
                    m = CELLNUM.fullmatch(cell)
                    if m:
                        val = float(m.group(1).replace(",", ""))
                    else:
                        # 「`198.5` / `170.4`」のような複数値セルは先頭の数だけ拾う。
                        # 時刻（ms/s）が混ざる列は速度ではないので飛ばす
                        if re.search(r"\b(?:ms|s)\b", cell):
                            continue
                        m2 = re.search(r"(\d[\d,]*(?:\.\d+)?)", cell)
                        if not m2:
                            continue
                        val = float(m2.group(1).replace(",", ""))
                    if val < 1 or val > 20000:
                        continue          # 0.258 のような比や、544,395 のような別物を除く
                    cellpos = lines[k].find(cell)
                    out.append(dict(kind="toks", value=val, unit="tok/s", quote=cell,
                                    offset=starts[k] + max(0, cellpos),
                                    context=f"{label} | {header[ci]}", table=True))
        i = j if j > i else i + 1
    return out


def extract(text):
    claims = []
    for kind, pat in PAT:
        for m in pat.finditer(text):
            num = float(m.group(1).replace(",", ""))
            if kind == "ratio" and "%" in m.group(0):
                num = 1.0 + num / 100.0      # 「+40% boost」は 1.4倍として扱う
            if kind == "ctx" and m.start() > 0 and re.match(r"[\d,]", text[m.start() - 1]):
                continue          # 「20,352」の一部を別の数として拾わない
            if kind == "ratio":
                if re.match(r"\s*[0-9]", text[m.end():m.end() + 4]):
                    continue          # 「13,160 × 256」は掛け算
                after = text[m.end():m.end() + 18].lower()
                before = text[max(0, m.start() - 3):m.start()].lower()
                if re.match(r"\s*(nvidia|gpu|h100|h200|a100|b200|spark|rtx|rx|radeon|arc|instinct|gb10)", after):
                    continue          # 装置数の「1x H200」は倍率ではない
                if num == 1 and before.strip() == "":
                    continue
            unit = m.group(2) if m.lastindex and m.lastindex >= 2 else None
            claims.append(dict(kind=kind, value=num, unit=unit, quote=m.group(0),
                               offset=m.start(), context=sentence_at(text, m.start())))
    # 表のセル（列見出しが tok/s）を足す。同じ位置の既存主張があれば除く
    seen = {(c["offset"], c["kind"]) for c in claims}
    for c in table_claims(text):
        if (c["offset"], c["kind"]) not in seen:
            claims.append(c)
    claims.sort(key=lambda c: c["offset"])
    return claims


def nearest_ctx(text, pos, window=260):
    ls = text.rfind("\n", 0, pos) + 1
    le = text.find("\n", pos)
    line = text[ls:le if le >= 0 else len(text)]
    for frag in (line, text[max(0, pos - window):pos + window]):
        v = _ctx_in(frag)
        if v:
            return v
    return None


def _ctx_in(frag):
    m = re.search(NUMRE + r"\s*(k|K|M|万)?\s*(?:tokens?|トークン|文脈|context|ctx)", frag, re.I)
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    u = (m.group(2) or "").lower()
    if not u and v < 512:
        return None
    if u == "k":
        v *= 1e3
    elif u == "m":
        v *= 1e6
    elif u == "万":
        v *= 1e4
    return v


def section_before(text, off):
    """直前の見出し行（# で始まる行）を返す。表の列名だけでは文脈が足りない時に使う。"""
    best = ""
    for m in re.finditer(r"(?m)^#{1,4}\s*(.+)$", text[:off]):
        best = m.group(1)
    return best


AGGREGATE = re.compile(r"aggregate|\btotal\b|combined|合計|合算|across\s+\d+|"
                       r"@\s*\d+\s*u\b|\b\d+\s*u\b|/\s*u\b|\b\d+\s*(?:streams?|users?|concurrent|simultaneous|並列|同時)", re.I)

MOD_WEIGHTS = re.compile(r"abliterat|EXL3|\bbpw\b|MXFP4|GGUF|Q[2-8]_[K0]|AWQ|GPTQ", re.I)


DISCLOSE = (
    ("hw", r"rtx|h100|h200|b200|a100|gb10|spark|m4 max|m3 ultra|strix|5070|5080|5090|4090|3090|gpu"),
    ("model", r"qwen|llama|gemma|deepseek|glm|mistral|mixtral|phi|step|inkling|laguna"),
    ("precision", r"q4|q5|q8|fp8|fp4|nvfp4|bf16|int4|int8|awq|gptq|exl3|bpw"),
    ("context", r"\d+\s*(?:k|m|万)?\s*(?:token|tokens|ctx|context|文脈)"),
    ("batch", r"batch|bs\s*\d|concurren|並列|同時|streams?"),
    ("baseline", r"vllm|sglang|llama\.cpp|than\s+\w+|vs\.?|compared|比べて|より|previous|前版"),
    ("spec_breakdown", r"acceptance|受理率|accepted|draft.*\d|\d+.*draft|tokens?/step|num_speculative"),
)


def disclosure(text):
    """数字を「条件つきで使えるか」の開示。大きさではなく、条件が書かれているかを見る。"""
    t = text or ""
    got = []
    for key, rx in DISCLOSE:
        got.append((key, bool(re.search(rx, t, re.I))))
    return got

def undisclosed_weights(c, text):
    """計測の重みが公式の配布物と違うのに、その主張の近くに書かれていない時だけ返す。"""
    m = MOD_WEIGHTS.search(text)
    if not m:
        return None
    near = c["context"] + " " + text[max(0, c["offset"] - 150):c["offset"] + 150]
    if MOD_WEIGHTS.search(near):
        return None
    return m.group(0)


def is_batched(s):
    """並列・バッチの表記を拾う。B1/c1・×1 は単流なので除外。"""
    if re.search(r"concurren|並列|同時|並行|/str|batched|batching", s, re.I):
        return True
    m = re.search(r"batch\s*=?\s*(\d{1,3})", s, re.I)
    if m and int(m.group(1)) >= 2:
        return True
    for m in re.finditer(r"[×x]\s*(\d{1,3})\b", s):
        if int(m.group(1)) >= 2:
            return True
    for m in re.finditer(r"(?<![A-Za-z0-9])-[bc]\s+(\d{1,3})(?!\d)|(?<![A-Za-z0-9])[bc]\s*=\s*(\d{1,3})(?!\d)", s, re.I):
        if int(m.group(1) or m.group(2)) >= 2:
            return True
    return False


NODES_RE = (r"(\d+)\s*[×x]\s*(?:DGX\s*)?Sparks?|(\d+)[\s-]*Sparks?\b|"
            r"(four|three|two|six|eight)\s+(?:DGX\s+)?Sparks?\b")
WORDS = {"two": 2, "three": 3, "four": 4, "six": 6, "eight": 8}


def detect_nodes(text):
    """本文の台数（1台・4台…）。範囲はベンチの基準形（4台）を見る。"""
    if re.search(r"\b(?:\d+|three|four|five|six|eight)\s*(?:to|-|–)\s*(?:\d+|three|four|five|six|eight)\b\s*(?:dgx\s*)?sparks", text, re.I):
        return 4
    m = re.search(NODES_RE, text, re.I)
    if not m:
        return 1
    for g in m.groups():
        if g:
            if g.isdigit():
                return max(1, min(16, int(g)))
            return WORDS.get(g.lower(), 1)
    return 1


def bits_from_name(s):
    """モデル名/URL の接尾辞から精度を決める（本文より優先。Int4 リポジトリを int8 と呼ばない）。"""
    t = (s or "").lower()
    if re.search(r"int4|4bit|4-bit|q4|iq4|awq|exl3|gptq.*4", t):
        return "int4"
    if re.search(r"int8|8bit|8-bit|q8|iq8", t):
        return "int8"
    if "nvfp4" in t or "fp4" in t:
        return "nvfp4"
    if "fp8" in t:
        return "fp8"
    return None


def bits_from_text(text):
    t = text or ""
    for rx, bits in ((r"nvfp4|fp4", "nvfp4"), (r"int8|w8a8", "int8"), (r"q8|fp8", "fp8"),
                     (r"iq4|q4|exl3|4bpw|4[- ]bit", "nvfp4"), (r"q3|iq3|3bpw", "nvfp4"),
                     (r"bf16|bfloat16", "bf16")):
        if re.search(rx, t, re.I):
            return bits
    return None

def detect_hw(text):
    t = re.sub(r"\s+", "", (text or "").lower())
    for k, hw in HW_WORDS.items():
        if re.sub(r"\s+", "", k.lower()) in t:
            return hw
    return None


# ---------------------------------------------------------------- 判定
def judge(c, text, st, bits="bf16"):
    k = c["kind"]
    q = c["quote"]
    if k == "ratio":
        off = c["offset"]
        if re.fullmatch(r"10\d\s*(?:×|x|倍)", str(c.get("quote") or "").strip()):
            return "判定不能", i18n.t("PDFで上付きが落ちた可能性（10の累乗）。累乗を確かめずに倍率として使えない")
        near_all = text[max(0, off - 20):off + len(c["quote"]) + 14].lower()
        if any(w in near_all for w in ("ttft", "first token", "最初の出力", "初回の出力")):
            return "判定不能", i18n.t("TTFT/prefillの倍率で、帯域モデル（decode前提）の適用外")
        sent = (sentence_at(text, off, 120) or line_at(text, off) or "").lower()
        scope = sent + " " + near_all
        _seps = "。．.,，,;；、"
        _ls = max(text.rfind(x, 0, off) for x in _seps) + 1
        _le_c = [text.find(x, off + len(c["quote"])) for x in _seps if text.find(x, off + len(c["quote"])) >= 0]
        local = text[_ls: min(_le_c) if _le_c else off + len(c["quote"]) + 40]
        if re.search(r"学習速度|学習の速度|学習スループット|training\s+speed|train\s+speed|fine-?tun|epoch", local, re.I):
            return "判定不能", i18n.t("訓練・学習の指標（推論速度の比ではない）")
        speed = any(w in scope for w in ("速度", "速く", "高速", "speed", "faster", "tok/s", "throughput"))
        mem = any(w in scope for w in ("文脈", "context", "kv", "メモリ", "memory", "効率"))
        # 速度の比で相手が別エンジンなら、この式では検算できない（条件が書かれていても同じ）
        if speed and re.search(r"vllm|sglang|llama\.cpp|lmdeploy|tensorrt|trt-llm", scope, re.I):
            return "判定不能", i18n.t("エンジン間の比較で、同一モデル・同一条件の実測が要る（この式の対象外）")
        wide = text[max(0, off - 120):off + len(c["quote"]) + 60].lower()
        speed_near = re.search(r"faster|speed|tok/s|throughput|高速", text[max(0, off - 60):off + 80], re.I)
        if speed_near:
            pass  # 速度の比。品質の語が別の文にあっても速度として扱う
        elif re.search(r"ppl|perplexity|nats|\bloss\b|quality|品質|teacher-forced|教師", wide, re.I):
            tight = sentence_at(text, off, 100) or line_at(text, off) or text[max(0, off - 80):off + 80]
            speed25 = re.search(r"faster|speed|tok/s|throughput|高速", tight, re.I)
            if not speed25 and re.search(r"ppl|perplexity|accuracy|精度|正解率", tight, re.I):
                return "判定不能", i18n.t("品質（PPL等）の比で、速度の比ではない")
        if mem and not speed:
            # 「みんなより2倍」のような比較は、相手も条件も無いので値として使えない
            if re.search(r"than (?:everyone|everybody|all|any|others?|the rest)|みんな|他社|あらゆる|every other", scope):
                return "判定不能", i18n.t("比較対象が不明（「みんなより」は基準にならない）")
            cond = re.search(r"context|文脈|batch|バッチ|precis|精度|fp8|bf16|nvfp4|int4|quant|同一|identical|same setting|条件", scope)
            base = re.search(r"vllm|sglang|llama\.cpp|than\s+[\w.-]+|vs\.?|より|previous|前版", scope)
            if not (cond and base):
                return "判定不能", i18n.t("比較の条件（相手・文脈・精度など）が書かれていない")
            return "あり得る", i18n.t("文脈・メモリ側の倍率（速度の主張ではない）。KV削減の範囲内なら矛盾しない")
        if re.search(r"gqa|mtp|verify|re-?read|再読|offload|ホスト", text[max(0, off - 200):off + 200], re.I):
            return "判定不能", i18n.t("KV削減以外の効果（GQA共有・MTPの再読・オフロード）を含む主張で、この式の範囲外")
        if st and not st.get("kv_tok"):
            if st and st.get("mla"):
                return "判定不能", i18n.t("MLAのKVはこの式の対象外（実測KV/tokenが必要）")
            return "判定不能", i18n.t("KVの大きさが不明（configが無い）ので、KV削減由来かどうか決められない")
        if st and not st.get("w"):
            return "判定不能", i18n.t("重みが不明（実測のKVしか無い）ので、倍率の上限が出せない")
        ctxw0 = text[max(0, c["offset"] - 90):c["offset"] + 90]
        HW_NAMES = r"GB10|DGX Spark|RTX|H100|H200|A100|B200|5090|4090|M3 Ultra|M4 Max|GDDR|HBM|TB/s"
        if re.search(HW_NAMES, ctxw0, re.I) and re.search(r"\bthan\b|vs\.?|compared|rate|より|比", ctxw0, re.I):
            return "判定不能", i18n.t("ハード間の速度比（同じモデル・同じ設定での比較が要る）")
        ctx = nearest_ctx(text, c["offset"])
        if not st:
            return "判定不能", i18n.t("モデルが特定できない（倍率の分母が決まらない）")
        if not ctx:
            _opened = CARD_OPEN if CARD_OPEN is not None else sum(1 for _, ok in disclosure(text) if ok)
            if _opened < 4:
                return "判定不能", i18n.t("速度の比だが、相手モデル・文脈・バッチ・精度・ハードが書かれていない（比較に使えない）")
            return "判定不能", i18n.t("文脈長が書かれていない（KVの寄与が決まらない）")
        near = text[max(0, c["offset"] - 200):c["offset"] + 200]
        # 「×」が速度でないもの: 同時実行数・容量・カーネル単体。ここを取り違えると誤って「不成立」にする
        ctxw = text[max(0, c["offset"] - 90):c["offset"] + 90]
        speed_near = re.search(r"faster|speed|tok/s|throughput|高速", ctxw, re.I)
        if not speed_near and re.search(r"concurren|capacity|KV cache size|tokens?\b|sequences|contexts|ctx\b", ctxw, re.I):
            return "判定不能", i18n.t("同時実行数・容量の倍率（速度の主張ではない）")
        if re.search(r"kernel", ctxw, re.I) and not re.search(r"end-to-end|overall|tok/s", ctxw, re.I):
            return "判定不能", i18n.t("カーネル単体の倍率（全体の速度ではない）")
        # モデル変換（同一モデルの前後比較）は帯域比ではない
        if re.search(r"変換|convert|architecture|アーキテクチャ|PHOTON", ctxw, re.I):
            return "判定不能", i18n.t("モデル変換の前後比（同じ重みの帯域比ではない）")
        # 主張の文に、この文書で特定したモデルとは別のモデル名がある
        fams = re.findall(r"Laguna|Inkling|Gemma|Qwen|DeepSeek|GLM|Mixtral|Llama|Nemotron|Step", ctxw, re.I)
        if fams and st and st.get("repo"):
            me = st["repo"].split("/")[-1].lower()
            if not any(f.lower() in me for f in fams):
                return "判定不能", i18n.t("別モデルの速度比（この文書で特定したモデルと一致しない）")
        # エンジン間の比較は、この式（同一モデルの帯域）で検算できない。条件が書かれていても同じ
        if re.search(r"vllm|sglang|llama\.cpp|lmdeploy|tensorrt|trt-llm|engine|エンジン", scope, re.I):
            return "判定不能", i18n.t("エンジン間の比較で、同一モデル・同一条件の実測が要る（この式の対象外）")
        if not re.search(r"KV|cache|キャッシュ|量子化|quant|offload|オフロード|精度|precision", near, re.I):
            opened = CARD_OPEN if CARD_OPEN is not None else sum(1 for _, ok in disclosure(text) if ok)
            if opened < 4:
                return "判定不能", i18n.t("速度の比だが、相手モデル・文脈・バッチ・精度・ハードが書かれていない（比較に使えない）")
            return "判定不能", i18n.t("別モデル・別条件の速度比（同一モデルの前後比ではない。相手・条件が要る）")
        w = st["w"]
        kv = st["kv_tok"] * ctx + st["kv_const"]
        ceiling = (w + kv) / w if w else 0
        if c["value"] > ceiling * 1.05:
            return ("不成立" if "TTFT" not in c["context"] else "判定不能"), (
                i18n.t("KVを全部消しても {v1:.1f}x が上限（重み {v2:.1f}GB、KV {v3:.1f}GB@{v4:,.0f}）").format(v1=ceiling, v2=w/1e9, v3=kv/1e9, v4=ctx))
        return "あり得る", i18n.t("上限 {v1:.1f}x の範囲内").format(v1=ceiling)
    if k == "ctx":
        if c["value"] < 512 and (c["unit"] or "").lower() not in ("k", "m", "万"):
            return None, None      # 「5 tokens」のような極小値は文脈長の主張ではない
        v = c["value"]
        u = (c["unit"] or "").lower()
        if u == "k":
            v *= 1e3
        elif u == "m":
            v *= 1e6
        elif u == "万":
            v *= 1e4
        wide_ctx = text[max(0, c["offset"] - 220):c["offset"] + 140]
        if st and st.get("max_pos") and v > st["max_pos"] * 1.5 and re.search(
                r"pool|holds|capacity|at once|batched|node|nodes|total|session|合計|クラスタ|容量|"
                r"room for|budget|per rank|GiB per|windows?|pages?|tokens\b", wide_ctx, re.I):
            return None, None      # 複数ノード・複数セッション・KV容量の合算
        if re.search(r"pool|holds|capacity|at once|batched|バッチ|容量", c["context"], re.I):
            return None, None      # KVプールの総トークン数で、文脈長ではない
        if re.search(r"parallel|セッション|session|合計|total|across", c["context"], re.I):
            return "判定不能", i18n.t("複数セッションの合算で、1本の文脈長ではない")
        if st and st.get("max_pos"):
            if v > st["max_pos"] * 1.02:
                ext = re.search(r"yarn|rope|scal|extend|拡張|hosted|cloud|サービス|api", c["context"], re.I)
                if ext:
                    return "判定不能", (i18n.t("config の max_position_embeddings は {v1:,} だが、「{v2}」の記載があり、拡張・ホスト版なら成立しうる").format(v1=st['max_pos'], v2=ext.group(0)))
                return "判定不能", (i18n.t("config の max_position_embeddings は {v1:,}。rope拡張・ホスト版なら成立するので、configだけで不成立とは言えない").format(v1=st['max_pos']))
            opened = CARD_OPEN if CARD_OPEN is not None else sum(1 for _, ok in disclosure(text) if ok)
            if opened < 4:
                return "判定不能", i18n.t("本文だけでは未確認（条件の開示 {n}/7。前後の連投・画像・リンク先は未読）").format(n=opened)
            return "成立", i18n.t("config の上限 {v1:,} 以内").format(v1=st['max_pos'])
        return "判定不能", i18n.t("モデルの config が無い")
    if k == "toks":
        win = text[max(0, c["offset"] - 120):c["offset"] + 120]
        off = int(c["offset"])
        near = text[max(0, off - 70):off + 70]
        rel = off - max(0, off - 70)
        left = re.split(r"[*\n•;]", near[:rel])[-1]
        right = re.split(r"[*\n•;]", near[rel:])[0]
        clause = left + right          # 箇条書きの同じ項目の中だけを見る
        cstart = off - len(left)

        def _dist(rx):
            ds = [abs(cstart + m.start() - off) for m in rx.finditer(clause)]
            return min(ds) if ds else None

        SINGLE = re.compile(r"single[- ]user|per[- ]user|single[- ]stream|1ユーザ|単体(?:の)?(?:実行|速度)?|1本", re.I)
        sd, ad = _dist(SINGLE), _dist(AGGREGATE)
        single_near = sd is not None and (ad is None or sd < ad)   # 近い方が勝つ
        if not single_near and (ad is not None or (c.get("table") and AGGREGATE.search(c.get("context") or ""))):
            return "判定不能", i18n.t("同時実行の合計値（1ストリームの速度ではない）")
        sent = sentence_at(text, off, 90)
        col = table_col_kind(text, off)
        prefill_hit = col == "prompt" or (col != "decode" and re.search(
            r"prefill|プロンプト処理|TTFT|prompt", sent, re.I) and not re.search(r"\bdecode\b", sent, re.I))
        if prefill_hit:
            return "判定不能", i18n.t("prefillの処理速度で、decodeの帯域上限とは別物")
        if st and not st.get("w"):
            return "判定不能", i18n.t("重みが不明（実測のKVしか無い）ので、帯域の上限が出せない")
        if re.search(r"tok/s/GiB|TPM|tokens?/GiB", c["context"], re.I):
            return "判定不能", i18n.t("メモリ効率の指標（tok/s/GiB・TPM）で、速度ではない")
        wide = text[max(0, off - 400):off + 150]
        if re.search(r"tokens?/s/GPU|TFLOPs?/s|training|train(?:ing)?\s+throughput|訓練|MFU|epoch|steps?/s", sent + " " + wide, re.I):
            return "判定不能", i18n.t("訓練スループット（推論の帯域上限の対象外）")
        layout = sent + " " + line_at(text, off) + " " + table_header(text, off)
        if re.search(r"\bTP\s*=|\bPP\s*=|\bEP\s*=|per[- ]node|cluster|NVLink|\bQPS\b|req(?:uests)?/s|pp\d{2,4}", layout, re.I):
            return "判定不能", i18n.t("クラスタ・並列構成・要求レートの指標（単流decodeの上限の対象外）")
        if is_batched(clause):
            return "判定不能", i18n.t("並列時の合算値で、単流の帯域上限とは別物")
        hw = detect_hw(text)
        nodes = detect_nodes(text)
        if not st:
            return "判定不能", i18n.t("モデルが特定できない")
        if not hw:
            return "判定不能", i18n.t("ハードが書かれていない（帯域の上限が出せない）")
        thr = mx.HW[hw]["bw"] * nodes / (st["w"] / 1e9)
        SPEC = r"drafter|DSpark|DFlash|MTP|speculative|投機|draft model"
        # 投機の名前だけ書いて受理率・draft長の数字が無い場合は、上限以内でも「使える」にしない
        if re.search(SPEC, c["context"] + " " + win, re.I) and not re.search(DISCLOSE[6][1], text, re.I):
            return "判定不能", i18n.t("投機（drafter）の名前だけで、受理率・draft長の数字が無い。この数値をそのまま使えない")
        if c["value"] > thr * 1.2 and re.search(SPEC, c["context"] + " " + win, re.I):
            return "判定不能", i18n.t("投機（drafter）を含む値で、倍率・受入率の内訳が書かれていない")
        if c["value"] > thr * 1.2 and re.search(SPEC, text, re.I):
            return "判定不能", i18n.t("本文の別の箇所に投機の記載。この数値が投機込みか不明")
        qw = undisclosed_weights(c, text)
        if qw and c["value"] > thr * 1.05:
            return "判定不能", i18n.t("計測の重みが公式の配布物と違う（{w}）。既定構成の数字として使えない").format(w=qw)
        if c["value"] > thr:
            act = st["act"]
            thr_fp8 = mx.HW[hw]["bw"] * nodes / (act / 1e9)
            thr_i4 = mx.HW[hw]["bw"] * nodes / (act * 0.5 / 1e9)
            if c["value"] <= thr_fp8:
                if bits_from_text(text) is None:
                    return "判定不能", (i18n.t("bf16の上限{v1:.0f}を超えるが、fp8なら上限{v2:.0f}。本文に精度が書かれていない").format(v1=thr, v2=thr_fp8))
                return "判定不能", (i18n.t("bf16の上限{v1:.0f}を超えるが、この精度の重み次第（実際の tok/s は要実測）").format(v1=thr))
            hdr = table_header(text, off)
            if c.get("table") and hdr and not re.search(r"decode|生成|解码|디코드", hdr, re.I):
                return "判定不能", i18n.t("表の列がdecodeと明記されていない（prefill・訓練・合算の区別が確定しない）")
            if c["value"] <= thr_i4:
                if bits_from_text(text) is None:
                    return "判定不能", (i18n.t("bf16/fp8の上限を超えるが、int4なら上限{v1:.0f}。本文に精度が書かれていない").format(v1=thr_i4))
                return "判定不能", (i18n.t("この精度でも上限の外側（実際の tok/s は要実測）"))
            return "不成立", i18n.t("{v1} の理論上限は int4 でも {v2:.1f} tok/s").format(v1=mx.HW[hw]['name'], v2=thr_i4)
        opened = CARD_OPEN if CARD_OPEN is not None else sum(1 for _, ok in disclosure(text) if ok)
        if opened < 4:
            return "判定不能", i18n.t("条件の開示が {n}/7。数字だけでは使えない（ハード・精度・文脈・バッチ・基準）").format(n=opened)
        return "あり得る", i18n.t("理論上限 {v1:.1f} tok/s 以内").format(v1=thr)
    if k == "kv":
        if re.search(r"ヒット率|hit\s*rate|cache\s*hit|キャッシュヒット", c.get("context") or "", re.I):
            return "判定不能", i18n.t("KVキャッシュのヒット率は前提条件で、KV削減や速度の主張ではない")
        return "あり得る", i18n.t("KV削減の主張自体は矛盾しない（速度効果は交差文脈次第）")
    if k == "pct":
        near = c["context"]
        if re.search(r"ヒット率|hit\s*rate|cache\s*hit|キャッシュヒット", near, re.I):
            return "判定不能", i18n.t("KVキャッシュのヒット率は前提条件で、KV削減や速度の主張ではない")
        hit = [b for b in BENCH_WORDS if b.lower() in near.lower()]
        if hit:
            conds = []
            for pat, lab in ((r"\d+[\s-]*shot", "shot"), (r"no\s+tools?|with\s+tools?", "tool"),
                             (r"thinking|reasoning", "thinking")):
                if re.search(pat, near, re.I):
                    conds.append(lab)
            if conds:
                return "判定不能", i18n.t("ベンチ（{v1}）だが、条件は {v2} だけ。単位・分母が不明").format(v1=hit[0], v2=', '.join(conds))
            return "判定不能", i18n.t("ベンチ（{v1}）だが、条件（shot/tool/thinking）が書かれていない").format(v1=hit[0])
        if re.search(r"recall|accuracy|drop|retention|再現|精度", c["context"], re.I):
            return "判定不能", i18n.t("独自指標（外部の比較対象がない）")
        return None, None
    if k == "time":
        return "判定不能", i18n.t("時刻の主張は prefill/待ち行列に依存し、帯域モデルの適用外")
    return None, None


# ---------------------------------------------------------------- 本体

# ---------------------------------------------------------------- LLMの拾い出し（任意）
LLM_URL = "http://127.0.0.1:4000/v1/chat/completions"
LLM_MODEL = "DeepSeek V4.1 Flash 1017"


def chunks_of(text, size=3000, overlap=200, cap=6):
    out, i = [], 0
    while i < len(text) and len(out) < cap:
        out.append(text[i:i + size])
        i += size - overlap
    return out


def llm_claims(text, timeout=180):
    """ローカル板に主張を拾わせる。長文は分割して舐める。返すのは逐語一致のみ。"""
    got = []
    for ch in chunks_of(text):
        got.extend(_llm_once(ch, timeout))
    # 重複を落とす
    uniq, seen = [], set()
    for c in got:
        k = (c["kind"], c["value"], c["offset"])
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


def _llm_once(text, timeout=180):
    prompt = ("次の記事から「性能の主張」だけを抜き、JSON配列で返してください。\n"
              "各要素: {\"quote\": 記事の原文の連続した一節（そのまま写す。20〜60字）, "
              "\"kind\": \"ratio|ctx|toks|pct|kv|time\", \"value\": 数値, \"unit\": 単位}\n"
              "原文に無い語を足さないこと。前置きなし。\n\n" + text)
    body = json.dumps({"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 1500, "temperature": 0,
                       "chat_template_kwargs": {"thinking": False}}).encode()
    req = urllib.request.Request(LLM_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())
        txt = out["choices"][0]["message"]["content"] or ""
        m = re.search(r"\[.*\]", txt, re.S)
        cands = json.loads(m.group(0)) if m else []
    except Exception:
        return []
    got = []
    for c in cands:
        q = (c.get("quote") or "").strip()
        if not q or q not in text:
            continue                      # 逐語一致しないものは捨てる
        got.append(dict(kind=c.get("kind") or "pct", value=float(c.get("value") or 0),
                        unit=c.get("unit"), quote=q, offset=text.index(q),
                        context=sentence_at(text, text.index(q))))
    return got



# ---------------------------------------------------------------- 画像（macOS Vision OCR）
def ocr_image(path, timeout=240):
    """Vision OCR: turn an image into text (uses the system python3 for Quartz)."""
    script = os.environ.get("CLAIM_XRAY_OCR") or os.path.join(HERE, "ocr-vision.py")
    if not os.path.exists(script):
        raise FileNotFoundError(
            "OCRスクリプトが見つかりません。--text を使うか、CLAIM_XRAY_OCR で "
            "macOS Vision の ocr-vision.py を指定してください")
    p = subprocess.run(["/usr/bin/python3", script, path],
                       capture_output=True, text=True, timeout=timeout)
    return (p.stdout or "") + (p.stderr or "")



# ---------------------------------------------------------------- 本文の表記からモデルを結ぶ
# 値は実測済みのものだけ。不明は None のまま（推測で埋めない）。
LOCAL_SPECS = {
    "deepseek v4.1 flash": dict(name="DeepSeek V4.1 Flash", repo="deepseek-v4.1-flash",
                                kv_tok=1024, kv_const=0.0, max_pos=1048576, act=None, w=None),
    "qwen4 35b a3b": dict(name="Qwen4 35B A3B", repo="Qwen/Qwen4-35B-A3B",
                          kv_tok=10 * 1024, kv_const=0.0, max_pos=1048576, act=3.0e9, w=None),
    "gemma 4 26b": dict(name="Gemma 4 26B A4B", repo="google/gemma-4-26B-A4B-it",
                        kv_tok=20 * 1024, kv_const=200 * 1024 * 1024, max_pos=262144,
                        act=4.395e9, w=None),
    "glm-5.3-flash": dict(name="GLM-5.3-Flash", repo="zai-org/GLM-5.3-Flash",
                          kv_tok=None, kv_const=None, max_pos=None, act=None, w=None),
}
ALIASES_MODEL = {
    "deepseek v4.1 flash": ("deepseek v4.1 flash", "deepseek-v4.1-flash", "deepseek v4.1"),
    "qwen4 35b a3b": ("qwen4 35b a3b", "qwen4-35b-a3b"),
    "gemma 4 26b": ("gemma 4 26b", "gemma-4-26b"),
    "glm-5.3-flash": ("glm-5.3-flash", "glm53-flash", "glm 5.3 flash"),
}


def bind_model(text):
    """本文の表記から、実測値を持っているモデルに結ぶ。結べなければ None。"""
    low = text.lower()
    for key, names in ALIASES_MODEL.items():
        for n in names:
            if n in low:
                sp = dict(LOCAL_SPECS[key])
                if sp.get("w") is None and sp.get("act"):
                    sp["w"] = sp["act"] * 1.0          # fp8想定（不明なら act のみ使う）
                return sp
    return None


def pseudo_model(text, bits="bf16"):
    """規模が明示されている時だけ組む（"1M tokens" のような文脈長をパラメータ数と誤認しない）。"""
    m = re.search(r"(?:paper|model|params?|パラメータ)\s*[=:]?\s*(\d+(?:\.\d+)?)\s*[mM]\b", text, re.I) \
        or re.search(r"(\d+(?:\.\d+)?)\s*[mM]\s*(?:params|parameters|パラメータ)", text, re.I)
    if not m:
        return None
    tail = text[m.end():m.end() + 20].lower()
    if re.match(r"\s*(tokens?|context|ctx|トークン|文脈)", tail):
        return None
    params = float(m.group(1)) * 1e6
    b = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int4": 0.5, "nvfp4": 0.5}.get(bits, 2.0)
    return dict(act=params, w=params * b, kv_tok=0.0, kv_const=0.0, max_pos=None)



COND_WORDS = ("モデルが特定", "ハードが書かれて", "文脈長が書かれて", "条件が書かれて",
              "精度", "config")
SCOPE_WORDS = ("prefill", "TTFT", "時刻", "並列", "合算", "独自指標", "tok/s/GiB",
               "メモリ効率", "KV削減以外", "品質", "重みが不明", "KVの大きさが不明")



# ---------------------------------------------------------------- 容量の算術（何本の文脈が載るか）

# ---------------------------------------------------------------- 自己整合（測った数字どうしの算術）
PAIR_PCT = re.compile(r"(?<![0-9,.])([0-9]{1,3}(?:,[0-9]{3})+(?:[.][0-9]+)?|[0-9]+(?:[.][0-9]+)?)[ ]*(?:→|->|to)[ ]*([0-9]{1,3}(?:,[0-9]{3})+(?:[.][0-9]+)?|[0-9]+(?:[.][0-9]+)?)"
                      r".{0,24}?[(]([+-]?[0-9]+(?:[.][0-9]+)?)[ ]*%[)]")
PAIR_X = re.compile(r"(?<![0-9,.])([0-9]{1,3}(?:,[0-9]{3})+(?:[.][0-9]+)?|[0-9]+(?:[.][0-9]+)?)[ ]*(?:→|->|to)[ ]*([0-9]{1,3}(?:,[0-9]{3})+(?:[.][0-9]+)?|[0-9]+(?:[.][0-9]+)?)"
                    r".{0,24}?[(]([0-9]+(?:[.][0-9]+)?)[ ]*[x×][)]")


def consistency_checks(text):
    """「A → B (+x%)」「A → B (N×)」の算術を検算する。測った文書ほど効く。"""
    out = []
    for m in PAIR_PCT.finditer(text):
        a, b, p = (float(m.group(1).replace(",", "")), float(m.group(2).replace(",", "")),
                   float(m.group(3).replace(",", "")))
        if a == int(a) and a <= 32 and ("|" in m.group(0) or b != int(b)):
            continue          # 表の行番号・列番号を数値と取り違えない
        if a == 0:
            continue
        real = (b - a) / a * 100
        quote = m.group(0).replace("\n", " ")[:80]
        if abs(real - p) <= max(0.3, abs(p) * 0.08):
            out.append((dict(kind="calc", value=p, quote=quote, offset=m.start(), context=quote),
                        "成立", i18n.t("算術が合う（{real:+.1f}% 対 主張 {claim:+.1f}%）").format(
                            real=real, claim=p)))
        else:
            out.append((dict(kind="calc", value=p, quote=quote, offset=m.start(), context=quote),
                        "不成立", i18n.t("増分が合わない（{real:+.1f}% 対 主張 {claim:+.1f}%）").format(
                            real=real, claim=p)))
    for m in PAIR_X.finditer(text):
        a, b, x = (float(m.group(1).replace(",", "")), float(m.group(2).replace(",", "")),
                   float(m.group(3).replace(",", "")))
        if a == 0 or b == 0 or x == 0:
            continue
        r1, r2 = b / a, a / b
        quote = m.group(0).replace("\n", " ")[:80]
        if min(abs(r1 - x), abs(r2 - x)) <= x * 0.08:
            out.append((dict(kind="calc", value=x, quote=quote, offset=m.start(), context=quote),
                        "成立", i18n.t("算術が合う（比 {ratio:.2f} 対 主張 {claim:g}×）").format(
                            ratio=max(r1, r2), claim=x)))
        else:
            out.append((dict(kind="calc", value=x, quote=quote, offset=m.start(), context=quote),
                        "不成立", i18n.t("比が合わない（{ratio:.2f} 対 主張 {claim:g}×）").format(
                            ratio=max(r1, r2), claim=x)))
    return out



# ---------------------------------------------------------------- KVの内訳（JSONのメトリクス）
def kv_unit_checks(text):
    """global/local/vanilla のKVバイト数と kv_reduction_ratio の算術を検算する。"""
    def num(key):
        m = re.search(r'"?' + key + r'"?\s*:\s*([0-9]+(?:\.[0-9]+)?)', text)
        return float(m.group(1)) if m else None
    g, l, v = num("global_kv_bytes"), num("local_kv_bytes"), num("vanilla_equivalent_kv_bytes")
    r = num("kv_reduction_ratio")
    if None in (g, l, v) or not r:
        return []
    used = g + l
    if used <= 0:
        return []
    real = v / used
    quote = f"kv_reduction_ratio {r:g}（vanilla {v:,.0f} B / 使用 {used:,.0f} B）"
    vd = "成立" if abs(real - r) <= max(0.2, r * 0.05) else "不成立"
    why = (i18n.t("算術が合う（{real:.2f} ≒ 主張 {claim:g}）").format(real=real, claim=r) if vd == "成立"
           else i18n.t("比が合わない（{real:.2f} 対 主張 {claim:g}）").format(real=real, claim=r))
    return [(dict(kind="kvcalc", value=r, quote=quote, offset=text.find("kv_reduction_ratio"),
                  context=quote), vd, why)]


def capacity_checks(text, st):
    """KVプールと「N本の文脈／Nセッション」から、容量の算術を照合する。
    プールは per-rank の値なので、KV/トークンも per-rank の実測と比べる。"""
    if not st or not st.get("kv_tok"):
        return []
    out = []
    cap_tokens = None
    # 文脈長（1M / 1,048,576）— 見出しの最大を使う
    ctx = None
    for m in re.finditer(r"(\d{3}(?:,\d{3})+|\d+(?:\.\d+)?\s*[MK])\s*(?:tokens?|トークン)?", text):
        g = m.group(1)
        if "," in g:
            v = float(g.replace(",", ""))
        elif re.search(r"[MK]", g):
            num = float(re.match(r"([\d.]+)", g).group(1))
            v = num * (1e6 if "M" in g else 1e3)
        else:
            v = 0
        if 65536 <= v <= 2_000_000 and (ctx is None or v > ctx):
            ctx = v
    if not ctx:
        return out

    # (a) 「N本の文脈」— 小数も許す（11.02 full 1M contexts）
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:full\s*)?(?:1M\s*)?contexts?\b", text, re.I):
        n = float(m.group(1))
        if not (0.5 <= n <= 512):
            continue
        pool = _nearest_pool(text, m.start())
        if not pool:
            continue
        local = m.group(0).lower()
        ctx_here = 1048576 if "1m" in local else ctx
        cap_tokens = pool * (1024 ** 3) / st["kv_tok"]
        claimed = n * ctx_here
        ratio = claimed / cap_tokens if cap_tokens else 0
        quote = f"{m.group(0)} / pool {pool:g} GiB @ {ctx_here:,.0f}"
        v, why = _cap_verdict(ratio, cap_tokens, claimed)
        out.append((dict(kind="cap", value=n, quote=quote, offset=m.start(), context=quote), v, why))
        break

    # (b) 「N sessions at once」— 同時セッションの合計も見る
    for m in re.finditer(r"(\d+)\s*(?:sessions?|sequences?)\b[^\n]{0,40}?(?:at once|concurrent|simultaneous)", text, re.I):
        n = int(m.group(1))
        if not (1 <= n <= 512):
            continue
        pool = _nearest_pool(text, m.start())
        if not pool:
            continue
        # 1セッションの上限（up to X tok each）があれば使う
        each = None
        w = text[m.start():m.start() + 160]
        em = re.search(r"up to\s*([\d,]+)\s*tok", w)
        if em:
            each = float(em.group(1).replace(",", ""))
        per = each or ctx
        cap_tokens = pool * (1024 ** 3) / st["kv_tok"]
        claimed = n * per
        ratio = claimed / cap_tokens if cap_tokens else 0
        quote = f"{m.group(0)} / pool {pool:g} GiB @ {per:,.0f} each"
        v, why = _cap_verdict(ratio, cap_tokens, claimed)
        out.append((dict(kind="cap", value=n, quote=quote, offset=m.start(), context=quote), v, why))
        break
    return out


def _nearest_pool(text, pos, window=(120, 200)):
    lo, hi = max(0, pos - window[0]), pos + window[1]
    win = text[lo:hi]
    cands = []
    for g in re.finditer(r"(\d+(?:\.\d+)?)\s*GiB", win):
        tail = win[g.end():g.end() + 14].lower()
        head = win[max(0, g.start() - 40):g.start()].lower()
        if ("/rank" in tail or "per rank" in tail or "kv pool" in head
                or "kv cache" in head or "pool" in head[-16:]):
            cands.append((abs(lo + g.start() - pos), float(g.group(1))))
    return min(cands)[1] if cands else None


def _cap_verdict(ratio, cap_tokens, claimed):
    if ratio > 1.25:
        return "不成立", i18n.t("容量に収まらない（容量 {cap:.1f}M 対 主張 {claimed:.1f}M トークン）").format(
            cap=cap_tokens / 1e6, claimed=claimed / 1e6)
    if ratio >= 0.6:
        return "成立", i18n.t("算術が合う（容量 {cap:.1f}M 対 主張 {claimed:.1f}M トークン）").format(
            cap=cap_tokens / 1e6, claimed=claimed / 1e6)
    return "成立", i18n.t("容量に余裕（容量 {cap:.1f}M 対 主張 {claimed:.1f}M トークン）").format(
        cap=cap_tokens / 1e6, claimed=claimed / 1e6)



# ---------------------------------------------------------------- トイモデルの検出
# 「toy」の語だけで判定する。C1=…などの構成数値や d=64 は実モデルにも出るので使わない
TOY_PAT = re.compile(r"\binit-toy\b|\btoy model\b|\btoy\b|demo model|dummy model|microbenchmark|"
                     r"random[- ]weight|randomly initialized|\buntrained\b|ランダム|学習していない|"
                     r"synthetic model", re.I)



# ---------------------------------------------------------------- 配布物の整合（HF）
def repo_from_text(text, model):
    m = re.search(r"huggingface\.co/([\w.\-]+/[\w.\-]+)", text)
    if m:
        return m.group(1)
    m = re.search(r"base_model:\s*([\w.\-]+/[\w.\-]+)", text)
    return m.group(1) if m else model


def dist_checks(text, repo):
    """HFのリポジトリ情報と本文の記述（private・サイズ）を突き合わせる。"""
    if not repo:
        return []
    out = []
    try:
        req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}?blobs=true",
                                     headers={"User-Agent": "spot_check"})
        d = json.loads(urllib.request.urlopen(req, timeout=25).read().decode())
    except Exception:
        return out

    # 「このリポジトリは private」と言っている時だけ。HF_TOKEN の説明にある
    # 「need a private repo」のような一般的な言及は拾わない（誤検出の実例あり）
    m_priv = re.search(r"(?:this|the)\s+(?:repository|repo)\s+is\s+private|"
                       r"private\s+(?:repository|repo)\s+(?:is|と書)|"
                       r"^\(private\s+repository\)", text, re.I | re.M)
    if m_priv and not re.search(r"(need|reach|for|or)\s+(?:a\s+)?private", text[max(0, m_priv.start() - 30):m_priv.end()], re.I) and not d.get("private"):
        out.append((dict(kind="dist", value=0, quote="「private repository」の記述",
                         offset=text.lower().find("private"), context=""),
                    "不成立",
                    i18n.t("公開リポジトリ（private={pv}, gated={gated}）なのに private と書かれている").format(
                        pv=d.get('private'), gated=d.get('gated'))))

    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*GB", text)
    big = None
    size_sum = 0
    n_weights = 0
    missing = 0          # サイズ不明のファイルがあると合計が過小になり、誤って「不成立」になる
    sizes = []
    for sib in (d.get("siblings") or []):
        fn = sib.get("rfilename") or ""
        if fn.lower().endswith((".photon", ".gguf", ".safetensors", ".bin")):
            n_weights += 1
            sz = int(sib.get("size") or 0)
            if not sz:
                missing += 1
            size_sum += sz
            if sz:
                sizes.append((fn, sz))
            if big is None:
                big = fn
    if m and n_weights > 1 and size_sum and not missing:
        claim = float(m.group(1))
        gpu_near = text[max(0, m.start() - 30):m.start() + 30]
        if re.search(r"RTX|GPU|VRAM|GB10|Spark|H100|H200|B200|A100|M4 |M3 |Strix|4070|5080|5090|3090|4090|5070|laptop", gpu_near, re.I):
            return []  # これはカードのVRAM。重みのサイズではない

        wide_ctx = text[max(0, m.start() - 140):m.start() + 140]
        if re.search(r"HF\s*cache|storage|disk|requirement|sufficient|headroom|around|about|見積|余裕", wide_ctx, re.I):
            return []      # 「キャッシュ込み」「必要ストレージ」は重みの実寸と比べない
        near = text[max(0, m.start() - 80):m.start() + 80]
        scale = 1.0
        prec = ""
        if re.search(r"fp8|q8", near, re.I):
            scale, prec = 0.5, "fp8"
        elif re.search(r"fp4|int4|q4", near, re.I):
            scale, prec = 0.25, "fp4/int4"
        elif re.search(r"bf16|fp16", near, re.I):
            scale, prec = 1.0, "bf16"
        # 「分割1枚のサイズ」を指す主張（例: 9.1GB が第1シャード）は、合計と比べない
        for fn, sz in sizes:
            if abs(sz / 1e9 - claim) <= max(0.5, claim * 0.08):
                return [(dict(kind="dist", value=claim,
                              quote=f"「{m.group(0)}」/ {fn} のサイズ {sz/1e9:.2f} GB（{n_weights}分割の1枚）",
                              offset=m.start(), context=""),
                         "成立",
                         i18n.t("分割1枚（{fn}）のサイズと一致。合計ではない").format(fn=fn))]
        real = size_sum * scale / 1e9
        ok = abs(real - claim) <= max(1.0, claim * 0.1)
        out.append((dict(kind="dist", value=claim,
                         quote=f"「{m.group(0)}」/ 実ファイル合計 {real:.2f} GB（{n_weights}分割）",
                         offset=m.start(), context=""),
                    "成立" if ok else "判定不能",
                    (i18n.t("サイズの会計が合う（{real:.2f} GB ≒ 主張 {claim:g} GB、{n}分割、{prec}）").format(
                        real=real, claim=claim, n=n_weights, prec=prec or i18n.t("同精度")) if ok else
                     i18n.t("本文の {claim:g} GB は実ファイル合計 {real:.2f} GB（{prec}換算）と一致しない").format(
                        claim=claim, real=real, prec=prec or i18n.t("同精度")))))
        return out
    if m and big:
        try:
            url = f"https://huggingface.co/{repo}/resolve/main/{big}"
            rq = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "spot_check"})
            with urllib.request.urlopen(rq, timeout=30) as resp:
                n = int(resp.headers.get("Content-Length") or 0)
            claim = float(m.group(1))
            real = n / 1e9
            if n and abs(real - claim) <= max(1.0, claim * 0.1):
                out.append((dict(kind="dist", value=claim, quote=f"「{m.group(0)}」/ 実ファイル {real:.2f} GB",
                                 offset=m.start(), context=""),
                            "成立", i18n.t("サイズの会計が合う（{real:.2f} GB ≒ 主張 {claim:g} GB）").format(
                                real=real, claim=claim)))
            elif n:
                out.append((dict(kind="dist", value=claim, quote=f"「{m.group(0)}」/ 実ファイル {real:.2f} GB",
                                 offset=m.start(), context=""),
                            "判定不能", i18n.t("本文の {claim:g} GB は実ファイル {real:.2f} GB と一致しない（キャッシュ等の別枠かもしれない）").format(
                                claim=claim, real=real)))
        except Exception:
            pass
    return out


def toy_evidence(text):
    """トイモデル（学習していない小さな模型）の合図を返す。無ければ None。"""
    m = TOY_PAT.search(text)
    if not m:
        return None
    i = m.start()
    return text[max(0, i - 60):i + 60].replace("\n", " ").strip()


def display_quote(c):
    """表示用。PDFで上付きが落ちた「103 ×」は10^3の崩れとして注記する。"""
    q = (c.get("quote") or "").strip().replace("\n", " ")
    if re.fullmatch(r"10\d\s*×", q):
        q = q + i18n.t("（10の累乗の崩れの可能性）")
    return q

def usage(c, v, why):
    """判定の言葉を「単体で信頼」「比較に使えない」「再現しないと決められない」に分ける。"""
    if v == "不成立":
        return "不可"
    if v in ("成立", "あり得る"):
        return "単体:信頼"
    w = why or ""
    if any(x in w for x in ("重みが不明", "時刻", "帯域", "メモリ効率", "守備範囲")):
        return "再現:未実施"
    if any(x in w for x in ("条件", "モデルが特定", "ハードが書かれて", "文脈長が書かれて", "独自指標")):
        return "比較:不可"
    return "比較:不可"      # 判定できない理由が上記以外でも、比較の根拠にはならない


REASON_CLASSES = (
    ("守備範囲外（prefill・latency・時刻）",
     r"prefill|TTFT|時刻|待ち行列|latency|応答時間|初回の出力|first token|queue|wall-clock|time-to|延迟|首次输出|排队|带宽模型不适用|지연|첫 출력|대기 행렬|대역 모델의 적용 밖"),
    ("訓練・学習の指標", r"訓練|学習|training|训练|학습"),
    ("並列・合算の主張", r"並列|合算|セッション|batched|aggregate|session|parallel|cluster|并行|集群|병렬|합산|클러스터"),
    ("モデルが特定できない",
     r"モデルが特定|モデルの config|config が無い|config の max_position|model cannot be identified|No model config|model.*not identified|无法确定模型|没有模型的 config|모델을 특정|config 가 없다"),
    ("文脈長が書かれていない",
     r"文脈長が書かれていない|Context length is not stated|context length not stated|未写明上下文长度|문맥 길이가 적혀|컨텍스트 길이가 적혀"),
    ("ベンチの条件が書かれていない",
     r"the only condition is|条件（shot|条件は |条件が書かれて|shot/tool/thinking|conditions are not stated|conditions not stated|未写明条件|条件只有 thinking|벤치.*적혀 있지 않다|조건은 thinking"),
    ("KV削減以外の効果を含む", r"KV削減以外の効果|effects other than KV|KV 削减以外|KV 절감 이외"),
    ("トイモデルの値", r"トイモデル|(?i:toy model)|玩具模型|토이 모델"),
    ("品質の比（速度ではない）", r"品質（PPL|(?i:quality ratio)|(?i:ppl)|质量之比|质量比|품질 비율"),
    ("ファイルサイズの記載不一致", r"does not match the actual file|実ファイル合計.*一致しない|与文件合计.*不一致|파일 합계.*일치하지 않음"),
    ("投機的デコードを含む", r"投機|投机|추측|투기|drafter|speculat"),
    ("MLAのKVは式の外", r"MLAのKVはこの式の対象外|MLA KV is outside this formula|MLA 的 KV 不适用本式|MLA의 KV는 이 식의 대상 밖"),
    ("KV・重みが不明", r"^KV・重みが不明|重みが不明|weights unknown|KV size unknown|KV or weights unknown|KV·权重不明|KV·가중치 불명"),
    ("独自指標", r"独自指標|(?i:proprietary metric)|独有指标|독자 지표"),
)



def history_note(path, opened_now, min_posts=5, ratio=0.8):
    """ユーザーが手で用意した過去投稿の jsonl から、数値投稿のうち条件未記載の割合を数える。

    形式: 1行1投稿 {"text": "..."} または {"text": ..., "id": ...}
    出力は「分母と分子の事実」だけ。アカウントの評価語は出さない。
    """
    import json as _json
    try:
        rows = [(_json.loads(l) or {}).get("text") or "" for l in open(path, encoding="utf-8") if l.strip()]
    except Exception:
        return None
    nums, low = 0, 0
    for t in rows:
        if not re.search(r"\d+(?:\.\d+)?\s*(?:tok/s|tokens?/s|tokens?\s+per\s+second|\btps\b|×|x\b|倍)", t, re.I):
            continue
        nums += 1
        flags = [ok for _, ok in disclosure(t)]
        hw, model, prec = flags[0], flags[1], flags[2]
        if not (hw and model and prec):      # 必須3項目のどれかが欠けている
            low += 1
    if opened_now >= 4 or nums < min_posts or (low / nums) < ratio:
        return None
    return i18n.t("直近の数値投稿 {m}件中 {k}件で検証条件が未記載（この投稿も未記載）").format(m=nums, k=low)

def nothing_report(text):
    """判定できる主張が0件のとき、何を見て何を捨てたかを出す（無言で終わらせない）。"""
    fenced = re.findall(r"(?s)```.*?```", text)
    indented = "\n".join(l for l in text.splitlines() if l.startswith("    ") and l.strip())
    code = " ".join(fenced) + "\n" + indented
    body = re.sub(r"(?s)```.*?```", " ", text)
    body = "\n".join(l for l in body.splitlines() if not (l.startswith("    ") and l.strip()))
    nums_all = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    nums_body = re.findall(r"\b\d+(?:\.\d+)?\b", body)
    num_code = len(nums_all) - len(nums_body)
    samples = []
    for m in re.finditer(r"[^\n]{0,40}\b(\d+(?:\.\d+)?)\b[^\n]{0,40}", body):
        snip = m.group(0).strip()
        if len(snip) > 10 and snip not in samples:
            samples.append(snip[:80])
        if len(samples) >= 3:
            break
    if num_code:
        print(i18n.t("  本文の数字: {all}個（うちコード・コマンド内 {code}個）").format(
            all=len(nums_all), code=num_code))
    else:
        print(i18n.t("  本文の数字: {all}個").format(all=len(nums_all)))
    print(i18n.t("  ただし倍率・文脈長・tok/s・ベンチ%・サイズ・時刻の型は0件"))
    for x in samples:
        print(i18n.t("    ・{snip}").format(snip=x))


def reason_class(why):
    """判定不能の理由を、利用者に意味のある分類に丸める。"""
    for label, pat in REASON_CLASSES:
        if re.search(pat, why or ""):
            return label
    return "その他"


def reason_counts(rows):
    """判定不能だけを分類して、(分類, 件数) を多い順に返す。"""
    from collections import Counter
    c = Counter()
    for _c, v, why in rows:
        if v == "判定不能":
            c[reason_class(why)] += 1
    return c.most_common()


def usage_counts(rows):
    cnt = {"単体:信頼": 0, "比較:不可": 0, "再現:未実施": 0, "不可": 0}
    for c, v, why in rows:
        u = usage(c, v, why)
        if u in cnt:
            cnt[u] += 1
    return cnt


CTX_WORD = re.compile(r"context|ctx|prompt|window|chat|文脈|トークン長|上下文|컨텍스트|문맥", re.I)
CTX_EXCL = re.compile(r"output|generated|generation|trained|training|corpus|price|pricing|cost|per day|/\s*day|\$", re.I)


def drop_bare_token_ctx(claims, text):
    """単位も文脈語も無い「N tokens」は文脈長の主張にしない（速度の言い換えなどを拾わない）。"""
    out = []
    for c in claims:
        if c["kind"] == "ctx":
            off = int(c.get("offset", 0))
            ls = max(text.rfind(x, 0, off) for x in ("\n", ",", ";", "|", "、", "。"))
            le_cands = [text.find(x, off) for x in ("\n", ",", ";", "|", "、", "。") if text.find(x, off) >= 0]
            clause = text[ls + 1: min(le_cands) if le_cands else len(text)]
            rel = off - (ls + 1)
            near = clause[max(0, rel - 25):rel + 35]
            line = line_at(text, off)
            if "|" in line and re.search(r"prompt\s*\(", line, re.I):
                continue        # 表の見出し「Prompt (4K tokens)」は主張ではない
            if CTX_EXCL.search(near) or not CTX_WORD.search(near):
                continue
        out.append(c)
    return out


UNIT_RANK = {"ratio": 6, "toks": 5, "time": 4, "kv": 3, "pct": 3, "ctx": 2}


def dedupe_overlapping(claims):
    """同じ数値で quote の範囲が重なるものは1つに。単位の具体性（tok/s 等）を優先する。"""
    def rank(c):
        return (UNIT_RANK.get(c["kind"], 0), len(c.get("quote") or ""))

    ratios = [x for x in claims if x["kind"] == "ratio"]
    claims = [x for x in claims if not (
        x["kind"] == "pct" and any(
            abs(int(x.get("offset", 0)) - int(r.get("offset", 0))) <= 2
            and abs(float(x["value"]) / 100.0 + 1.0 - float(r["value"])) < 1e-6
            for r in ratios))]
    kept = []
    for c in sorted(claims, key=rank, reverse=True):
        a0, a1 = int(c.get("offset", 0)), int(c.get("offset", 0)) + len(c.get("quote") or "")
        dup = False
        for k in kept:
            if ((c.get("quote") or "") == (k.get("quote") or "") and c["kind"] == k["kind"]
                    and a0 < int(k.get("offset", 0)) + len(k.get("quote") or "")
                    and int(k.get("offset", 0)) < a1):
                dup = True           # 同じ位置の同じ quote（範囲の両端）を2件と数えない
                break
            if round(float(c["value"]), 6) != round(float(k["value"]), 6):
                continue
            b0, b1 = int(k.get("offset", 0)), int(k.get("offset", 0)) + len(k.get("quote") or "")
            if a0 < b1 and b0 < a1:          # 文字範囲が重なる
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


def table_header(text, off, rows=8):
    """表の行なら、直前の見出し行（| を含む）を返す。"""
    ls = text.rfind("\n", 0, off) + 1
    pos = ls
    for _ in range(rows):
        nl = text.rfind("\n", 0, max(0, pos - 1))
        newpos = nl + 1 if nl >= 0 else 0
        if newpos == pos:
            break
        pos = newpos
        h = text[pos: text.find("\n", pos) if text.find("\n", pos) >= 0 else len(text)]
        if "|" in h:
            return h
    return ""


def table_col_kind(text, off):
    """表の行なら、列見出し（Prompt/Decode）から種類を返す。"""
    ls = text.rfind("\n", 0, off) + 1
    le = text.find("\n", off)
    line = text[ls: le if le >= 0 else len(text)]
    if line.count("|") < 2:
        return None
    col = line[:off - ls].count("|")
    pos = ls
    for _ in range(8):
        nl = text.rfind("\n", 0, max(0, pos - 1))
        newpos = nl + 1 if nl >= 0 else 0
        if newpos == pos:
            break
        pos = newpos
        h = text[pos: text.find("\n", pos)]
        if "|" in h and re.search(r"prompt|decode", h, re.I):
            cells = h.split("|")
            if col < len(cells):
                c = cells[col]
                if re.search(r"prompt", c, re.I):
                    return "prompt"
                if re.search(r"decode", c, re.I):
                    return "decode"
            return None
    return None


def is_truncated(text):
    t = re.sub(r"\s*(?:&mdash;|—)\s*[^—]{0,80}$", "", text or "")   # 末尾の著者・日付
    t = re.sub(r"\s*pic\.twitter\.com/\S+\s*$", "", t)            # 末尾の画像URL
    tail = t.rstrip()[-40:]
    return "…" in tail or tail.endswith("...")


def headline(rows, model_known=True, paper=False, truncated=False):
    """冒頭に結論を1行。相手の欠陥と、こちらの守備範囲を混ぜない。"""
    total = len(rows)
    if not total:
        if truncated:
            return i18n.t("【結論】本文が途中で切れているため、判定できる型の主張が見つかりません（全文はXで）")
        return i18n.t("【結論】判定できる型の主張がありませんでした。")
    n_imp = sum(1 for _, v, _ in rows if v == "不成立")
    n_ok = sum(1 for _, v, _ in rows if v in ("あり得る", "成立"))
    n_unk = total - n_imp - n_ok
    cond = sum(1 for _, v, w in rows if v == "判定不能" and any(x in w for x in COND_WORDS))
    scope = sum(1 for _, v, w in rows if v == "判定不能" and any(x in w for x in SCOPE_WORDS))
    # 「計測値の列挙」と「主張」を分ける。計測値は再実行しないと判定できない
    n_measure = sum(1 for c, v, w in rows if v == "判定不能"
                    and (c.get("kind") if isinstance(c, dict) else None) in ("toks", "pct", "time")
                    and ("重みが不明" in w or "帯域" in w or "時刻" in w))
    if not model_known and n_ok == 0:
        if paper and n_imp:
            return i18n.t("【未判定・矛盾のみ】矛盾 {imp}件（算術で否定できたもの）。論文モードのため残り {unk}件は未判定"
                          "（表の数値は手計算で検算し、「表N・条件」を明記する）").format(imp=n_imp, unk=n_unk)
        if paper:
            return i18n.t("【未判定】論文モード: モデル不明のため主張 {total}件はすべて自動判定なし"
                          "（不成立0は「検証済み」を意味しない）。表の数値は手計算で検算し、「表N・条件」を明記する").format(total=total)
        return i18n.t("【結論】モデルを特定できていません（こちらの制約）。判定不能 {n_unk}/{total}。"
                      "記事の条件の有無とは別の問題です").format(n_unk=n_unk, total=total)
    uc = usage_counts(rows)
    if n_imp == 0 and uc["再現:未実施"] >= max(3, total * 0.5):
        return i18n.t("【結論】単体で信頼できる {ok}件 / 比較に使えない {cmp}件 / "
                      "再現しないと決められない {rep}件（不成立 0）").format(
            ok=uc["単体:信頼"], cmp=uc["比較:不可"], rep=uc["再現:未実施"])
    if n_imp == 0 and uc["比較:不可"] >= max(3, total * 0.4):
        return i18n.t("【結論】単体で信頼できる {ok}件 / 比較に使えない {cmp}件 / "
                      "再現しないと決められない {rep}件（不成立 0）").format(
            ok=uc["単体:信頼"], cmp=uc["比較:不可"], rep=uc["再現:未実施"])
    if n_imp:
        return i18n.t("【結論】矛盾 {n_imp} 件（算術・記載の突き合わせで否定できたもの）。"
                      "判定不能 {n_unk} 件").format(n_imp=n_imp, n_unk=n_unk)
    if not model_known and n_ok == 0:
        return i18n.t("【結論】モデルを特定できていません（こちらの制約）。判定不能 {n_unk}/{total}。"
                      "記事の条件の有無とは別の問題です").format(n_unk=n_unk, total=total)
    if scope >= cond and scope >= max(2, total * 0.3):
        return i18n.t("【結論】判定不能 {n_unk}/{total}。主な理由はこの道具の守備範囲外"
                      "（prefill・並列の合算・時刻・独自指標など {scope} 件）。条件不足は {cond} 件").format(
            n_unk=n_unk, total=total, scope=scope, cond=cond)
    if cond >= max(2, total * 0.3):
        return i18n.t("【結論】本文だけでは未確認の主張が {cond}/{total}（前後の連投・画像・リンク先は未読）。"
                      "判定できたのは {n_ok} 件").format(cond=cond, total=total, n_ok=n_ok + n_imp)
    n_pos = sum(1 for _, v, _ in rows if v == "成立")
    n_maybe = sum(1 for _, v, _ in rows if v == "あり得る")
    return i18n.t("【結論】判定 {total} 件: 成立 {pos} / あり得る {maybe} / 判定不能 {unk}").format(
        total=total, pos=n_pos, maybe=n_maybe, unk=n_unk)


def run(url, text_override=None, model_override=None, bits="bf16", use_llm=False, image=None, tsv_path=None, table=False, agent="auto", history=None, verbose=False):
    EXTRACT.update(tool="", warn=False)
    if image:
        try:
            kind, text, model = "image", ocr_image(image), None
        except (FileNotFoundError, RuntimeError, OSError) as e:
            print(i18n.t("OCRを使えません: {e}").format(e=str(e)[:200]))
            print(i18n.t("代わりに --text で本文を渡してください（判定は行っていません）"))
            return 2
    elif text_override:
        kind, text, model = "text", text_override, None
    elif url:
        try:
            kind, text, model = resolve(url)
            if not model:
                model = detect_model_in_text(text)   # GitHub のレシピは本文に HF の repo 名を書く
                if not model:
                    model = model_from_repo(url, text)   # 無ければ起動スクリプトの --model を見る
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 410):
                print(i18n.t("取得不可（HTTP {c}）。ソースが非公開・削除・移動のいずれか。本文があれば --text で渡す").format(c=e.code),
                      file=sys.stderr)
                return 2
            raise
        except ValueError as e:
            print(i18n.t("取得不可: {e}").format(e=e), file=sys.stderr)
            return 2
    else:
        print(i18n.t("URLか--textが要る"), file=sys.stderr)
        return 2

    text = sanitize(text)
    noise_n = 0
    paper = is_paper(url or "")
    if kind == "x" and not text:
        print(i18n.t("Xの本文は取得できない。投稿文を --text で渡す（または x_search の結果を貼る）。"), file=sys.stderr)
        return 2

    model = model_override or model or detect_model_in_text(text)
    if bits == "bf16":                    # 明示が無い時だけ、名前→本文の順に精度を採る
        bits = bits_from_name(model or url) or bits_from_text(text) or bits
    st = None
    pre_msgs = []
    if not model:
        st = bind_model(text)
        if st:
            kv_kb = st['kv_tok'] / 1024 if st['kv_tok'] else i18n.t("不明")
            pre_msgs.append(i18n.t("モデル: {name}（本文の表記から。KV {kv}KB/token）").format(name=st['name'], kv=kv_kb))
        if not st:
            st = pseudo_model(text, bits)
            if st:
                pre_msgs.append(i18n.t("（記事に書かれた規模の数だけを使う。KVは不明）"))
    if model:
        try:
            st = mx.model_stats(model, bits)
        except Exception:
            st = None

    card, agent_issues, agent_used = {}, [], False
    if agent != "off" and (agent == "on" or ra.available()):
        card, agent_issues, agent_used = ra.read(text)
    global CARD_OPEN
    CARD_OPEN = sum(1 for x in ra.opened(card) if x) if agent_used else None

    shown_model = model or (st.get("name") if st else None) or i18n.t("不明")
    print(i18n.t("出所: {kind}  /  モデル: {model}  /  重み: {bits}  /  本文 {n:,} 字").format(
        kind=kind, model=shown_model, bits=bits, n=len(text)))
    for _m in pre_msgs:
        print(_m)
    if is_truncated(text):
        print(i18n.t("※ 本文は途中で切れています（Xの表示上限）。切れた先の数値は判定に含みません"))
    print(i18n.t("判定の種類: 道具（自動）。手計算の検算は含まない"))
    labels = ("ハード", "モデル", "精度", "文脈", "バッチ", "基準", "投機の内訳")
    if agent_used:
        flags = ra.opened(card)
        xs = " ".join(i18n.t(l) + ("○" if ok else "×") for l, ok in zip(labels, flags))
        print(i18n.t("■ 開示: {xs}（条件の開示 {n}/7・エージェント読取）").format(xs=xs, n=sum(1 for x in flags if x)))
        # 機械だけの見立てとの差分（補助で確定 / 機械は見たが補助は確認できず）
        hflags = [ok for _, ok in disclosure(text)]
        for lab, hf, cf in zip(labels, hflags, flags):
            if cf and not hf:
                q = (card.get("quotes") or {}).get({"ハード": "hardware", "モデル": "model", "精度": "precision",
                                                    "文脈": "context_tokens", "バッチ": "batch", "基準": "baseline"}.get(lab, ""), "")
                print(i18n.t("  ・補助で確定: {lab}{q}").format(
                    lab=i18n.t(lab), q=("（「" + q[:40] + "」）") if q else ""))
            elif hf and not cf:
                print(i18n.t("  ・機械は「{lab}」と見たが、補助は逐語で確認できず").format(lab=i18n.t(lab)))
        if agent_issues:
            print(i18n.t("  ・逐語で確認できず捨てた項目: {n}件").format(n=len(agent_issues)))
        if verbose:
            import json as _json
            print(i18n.t("  [verbose] 条件カード: {j}").format(j=_json.dumps(card, ensure_ascii=False)[:1200]))
            if agent_issues:
                print(i18n.t("  [verbose] 捨てた理由: {j}").format(j="; ".join(agent_issues)[:600]))
    else:
        disc = disclosure(text)
        xs = " ".join(i18n.t(l) + ("○" if ok else "×") for l, (_, ok) in zip(labels, disc))
        print(i18n.t("■ 開示: {xs}（条件の開示 {n}/7）").format(xs=xs, n=sum(1 for _, ok in disc if ok)))
    if history:
        note = history_note(history, sum(1 for _, ok in disclosure(text) if ok))
        if note:
            print("  " + note)
    if EXTRACT.get("warn"):
        print(i18n.t("⚠ 段組み・表崩れの疑い（本文抽出: {tool}）。数値と語の対応が崩れている可能性がある")
              .format(tool=EXTRACT.get("tool") or i18n.t("不明")))
    toy = toy_evidence(text)
    if toy:
        print(i18n.t("⚠ トイモデル（学習していない小さな模型）の数字です。性能の主張として使えません"))
        print(i18n.t("  根拠: 「{q}」").format(q=toy[:90]))
    claims = extract(text)
    if use_llm:
        extra = llm_claims(text)
        for c in extra:
            c["offset"] = text.find(c["quote"]) if text.find(c["quote"]) >= 0 else c["offset"]
        have = {(c["kind"], c["value"]) for c in claims}
        added = [c for c in extra if (c["kind"], c["value"]) not in have]
        print(i18n.t("拾い出し: 規則 {rule} 件 / LLM {llm} 件（逐語一致のみ）/ 追加 {added} 件").format(
            rule=len(claims), llm=len(extra), added=len(added)))
        claims = claims + added
    before_n = len(claims)
    if agent_used:
        have = {(c["kind"], round(float(c["value"]), 6)) for c in claims}
        added = 0
        for ac in card.get("claims", []):
            key = (ac["kind"], round(float(ac["value"]), 6))
            if key in have:
                continue
            pos = max(0, text.find(ac["quote"]))
            claims.append(dict(kind=ac["kind"], value=float(ac["value"]), unit=ac.get("unit"),
                               quote=ac["quote"], offset=pos, context=sentence_at(text, pos)))
            added += 1
        if added:
            print(i18n.t("  ・エージェントが追加で読んだ主張: {n}件（逐語一致のみ）").format(n=added))
    before_filter = len(claims)
    claims = [c for c in claims if not is_noise_claim(c)]
    claims = drop_bare_token_ctx(claims, text)
    claims = dedupe_overlapping(claims)
    meta = [c for c in claims if c["kind"] in ("size", "mem")]
    claims = [c for c in claims if c["kind"] not in ("size", "mem")]
    noise_n = max(0, before_filter - len(claims))
    seen, rows = set(), []
    for c in claims:
        key = (c["kind"], c["value"], c["quote"])
        if key in seen:
            continue
        seen.add(key)
        v, why = judge(c, text, st)
        if v is None:
            continue
        rows.append((c, v, why))

    rows.extend(consistency_checks(text))
    rows.extend(kv_unit_checks(text))
    page_repo = None
    if url and "huggingface.co/" in url:
        mrepo = re.search(r"huggingface\.co/([\w.\-]+/[\w.\-]+)", url)
        page_repo = mrepo.group(1) if mrepo else None
    rows.extend(dist_checks(text, page_repo or repo_from_text(text, model)))
    if toy:
        fixed = []
        for c, v, why in rows:
            if (c.get("kind") if isinstance(c, dict) else None) in ("toks", "pct", "time", "ratio", "kvcalc", "cap"):
                v, why = "判定不能", i18n.t("トイモデルの値。実モデルの性能として使えない")
            fixed.append((c, v, why))
        rows = fixed

    rows.extend(capacity_checks(text, st))
    order = {"不成立": 0, "判定不能": 1, "あり得る": 2, "成立": 3}
    rows.sort(key=lambda r: (order.get(r[1], 9), r[0]["offset"]))
    print(headline(rows, bool(model or (st and st.get("name"))), paper, is_truncated(text)))
    if tsv_path:
        with open(tsv_path, "w", encoding="utf-8") as fh:
            fh.write("verdict\tkind\tvalue\tquote\toffset\treason\tusage\n")
            for c, v, why in rows:
                q = (c["quote"] or "").replace("\t", " ").replace("\n", " ")
                fh.write(f"{v}\t{c['kind']}\t{c['value']}\t{q}\t{c['offset']}\t{why}\t{usage(c, v, why)}\n")
    if not rows:
        print(i18n.t("判定できる型の主張が見つからなかった。"))
        nothing_report(text)
        if tsv_path:
            print(i18n.t("書いた（0件）: {path}").format(path=tsv_path))
        print(i18n.t("--- ここまで自動出力（spot_check / 本文抽出: {tool} / 除外ノイズ: {n}件）---").format(
            tool=EXTRACT.get("tool") or i18n.t("なし"), n=noise_n))
        return 0
    if table:
        pad = 0 if i18n.LANG == "ja" else 1
        w_v = max(8, len(i18n.t("判定")), *(len(i18n.t(x)) for x in ("不成立", "成立", "あり得る", "判定不能"))) + pad
        w_u = max(14, len(i18n.t("使い方")), *(len(i18n.t(x)) for x in ("単体:信頼", "比較:不可", "再現:未実施", "不可"))) + pad
        print("\n" + f"{i18n.t('判定'):<{w_v}}{i18n.t('使い方'):<{w_u}}{i18n.t('型'):<8}{i18n.t('引用'):<22}{i18n.t('理由')}")
        for c, v, why in rows[:30]:
            print(f"{i18n.t(v):<{w_v}}{i18n.t(usage(c, v, why)):<{w_u}}{c['kind']:<8}{display_quote(c)[:20]:<22}{why}")
    else:
        for ukey, label in (("単体:信頼", "そのまま使える"), ("比較:不可", "比べるには使えない"),
                            ("再現:未実施", "測り直さないと決められない"), ("不可", "算術が否定した")):
            grp = [(c, v, why) for c, v, why in rows if usage(c, v, why) == ukey]
            if not grp:
                continue
            print("\n" + i18n.t("■ {label}（{n}）").format(label=i18n.t(label), n=len(grp)))
            for c, v, why in grp[:12]:
                q = display_quote(c)[:48]
                w = why if len(why) <= 150 else why[:150].rstrip() + "…"
                print(i18n.t("  ・{quote} — {why}").format(quote=q, why=w))
            if len(grp) > 12:   # 一覧は12件まで。残りは件数だけ出す（数えを合わせる）
                print(i18n.t("  ・…ほか {n}件").format(n=len(grp) - 12))

    rc = reason_counts(rows)
    if rc:
        print("\n" + i18n.t("■ 判定不能の内訳（なぜ決められないか）"))
        for label, n in rc:
            print(i18n.t("  ・{label}: {n}件").format(label=i18n.t(label), n=n))
    n_imp = sum(1 for _, v, _ in rows if v == "不成立")
    if meta:
        print("\n" + i18n.t("メタ情報（判定対象外）: サイズ {a}件 / メモリ {b}件").format(
            a=sum(1 for c in meta if c["kind"] == "size"), b=sum(1 for c in meta if c["kind"] == "mem")))
    print("\n" + i18n.t("主張 {total} 件: 不成立 {imp} / 判定不能 {unk}").format(
        total=len(rows), imp=n_imp, unk=sum(1 for _, v, _ in rows if v == '判定不能')))
    print(i18n.t("--- ここまで自動出力（spot_check / 本文抽出: {tool} / 除外ノイズ: {n}件）---").format(
        tool=EXTRACT.get("tool") or i18n.t("なし"), n=noise_n))
    return 0


def main():
    i18n.preset(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--text", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--model", default=None, help=i18n.t("HF repo（出所から特定できない時）"))
    ap.add_argument("--bits", default="bf16", help="bf16/fp8/int4/nvfp4")
    ap.add_argument("--verbose", action="store_true", help="dump the agent card and dropped items")
    ap.add_argument("--history", default=None,
                    help="local jsonl of past posts (manual; no scraping)")
    ap.add_argument("--agent", choices=["auto", "on", "off"], default="auto",
                    help="reader agent for conditions (auto: use the local board if it answers)")
    ap.add_argument("--llm", action="store_true", help=i18n.t("ローカル板で拾い出しも足す"))
    ap.add_argument("--image", default=None, help=i18n.t("画像をOCRして判定する"))
    ap.add_argument("--tsv", default=None, help=i18n.t("判定をTSVで書き出す"))
    ap.add_argument("--table", action="store_true", help=i18n.t("詳細な表で出す（従来の表示）"))
    i18n.add_lang_arg(ap)
    a = ap.parse_args()
    i18n.set_lang(a.lang or i18n.LANG)
    if a.url and re.match(r"^(github\.com|huggingface\.co|arxiv\.org|x\.com|twitter\.com|note\.com)/", a.url):
        a.url = "https://" + a.url
    if a.text and os.path.isfile(a.text):
        a.text = open(a.text, encoding="utf-8").read()
    return run(a.url, a.text, a.model, a.bits, a.llm, a.image, a.tsv, a.table, a.agent, a.history, a.verbose)


if __name__ == "__main__":
    sys.exit(main())