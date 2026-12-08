#!/usr/bin/env python3
"""bench-ledger — HFモデルカードのベンチ表を、機械の検証つきで台帳にする。

分担:
  機械 = セル分解・検算・比較可否の判定・拒否理由の記録
  LLM  = セルからの候補抽出（逐語引用つき）。検証を通らないものは捨てる

判定は3段:
  可   … 検証が通り、条件（shot/tool/thinking）も読めた
  参考 … 検証は通ったが条件が不明。同じ表の中だけで比べられる
  不可 … 棄却（理由を必ず付ける）

比較は10項目キー。別表・別カードをまたぐ時は条件が既知で一致する時だけ許す。
同じ表の中は条件が同一とみなす（同じ表に並ぶ＝同じ評価手順、という前提）。
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from collections import defaultdict

import reader_agent as ra

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import i18n  # noqa: E402

_NEW_CACHE = os.path.expanduser("~/.cache/box-xray/bench-ledger")
_OLD_CACHE = os.path.expanduser("~/.cache/claim-xray/bench-ledger")
# 旧名のキャッシュがあればそのまま使う（履歴を捨てない）
CACHE_DIR = _OLD_CACHE if (os.path.isdir(_OLD_CACHE) and not os.path.isdir(_NEW_CACHE)) else _NEW_CACHE
HF_RAW = "https://huggingface.co/{repo}/raw/main/README.md"
LLM_URL = "http://127.0.0.1:4000/v1/chat/completions"
LLM_MODEL = "deepseek-v4.1-flash"

# ---------------------------------------------------------------- 別名表
ALIASES = {
    "mmlu": ["mmlu"],
    "mmlu_pro": ["mmlupro"],
    "mmlu_redux": ["mmluredux"],
    "mmmlu": ["mmmlu"],
    "mmmu_pro": ["mmmupro"],
    "gpqa_diamond": ["gpqadiamond", "gpqad"],
    "aime_2026": ["aime2026"],
    "aime_2025": ["aime2025", "aime25"],
    "aime_2024": ["aime2024", "aime24"],
    "livecodebench": ["livecodebench", "lcb"],
    "codeforces_elo": ["codeforceselo", "codeforces"],
    "humaneval_plus": ["humanevalplus"],
    "swe_bench_verified": ["swebenchverified"],
    "hellaswag": ["hellaswag"],
    "arc_challenge": ["arcchallenge"],
    "gsm8k": ["gsm8k"],
    "math_500": ["math500"],
    "math_vision": ["mathvision"],
    "ifeval": ["ifeval"],
    "bbh": ["bbh"],
    "bbeh": ["bigbenchextrahard", "bbeh"],
    "hle": ["hle"],
    "tau2": ["tau2", "tau-bench"],
    "longbench": ["longbench"],
    "ruler": ["ruler"],
    "niah": ["niah", "needleinthehaystack"],
    "mrcr": ["mrcr"],
    "omnidocbench": ["omnidocbench"],
    "medxpertqa": ["medxpertqa"],
    "covost": ["covost"],
    "fleurs": ["fleurs"],
    "mt_bench": ["mtbench"],
    "arena_elo": ["arenaelo", "lmarena"],
    "tokens_per_sec": ["tokenspersecond", "throughput"],
}
_ALIAS_LOOKUP = {}
for canon, names in ALIASES.items():
    for n in names:
        _ALIAS_LOOKUP[re.sub(r"[\s_\-–—]+", "", n.lower())] = canon

MARK = re.compile(r"<sup>.*?</sup>|[†‡*¹²³⁴⁵⁶⁷⁸⁹⁰]+|\[\d+\]")
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def norm_key(s):
    s = MARK.sub("", s or "").strip().lower()
    s = re.sub(r"[\s_\-–—]+", "", s)
    s = re.sub(r"[()（）]", "", s)
    return s


def clean_bench(raw):
    s = re.sub(r"\b(no|with|without)\s+(tools?|search)\b", " ", raw or "", flags=re.I)
    s = re.sub(r"\(no\s*think(ing)?\)", " ", s, flags=re.I)
    s = re.sub(r"\bno\s*think(ing)?\b", " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def normalize_bench(raw):
    k = norm_key(clean_bench(raw))
    if not k:
        return None
    if k in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[k]
    for alias, canon in sorted(_ALIAS_LOOKUP.items(), key=lambda x: -len(x[0])):
        if alias and alias in k:
            return canon
    return None


# ---------------------------------------------------------------- カード取得

def fetch_url_text(url):
    """URLの本文を取る。GitHubは raw のREADMEを優先（表がmarkdownで残るため）。"""
    m = re.match(r"https?://github\.com/([\w.\-]+)/([\w.\-]+)/?$", url)
    if m:
        owner, repo = m.group(1), m.group(2)
        for br in ("main", "master"):
            raw = f"https://raw.githubusercontent.com/{owner}/{repo}/{br}/README.md"
            try:
                r = urllib.request.Request(raw, headers={"User-Agent": "box-xray"})
                return urllib.request.urlopen(r, timeout=45).read().decode("utf-8", "ignore")
            except Exception:
                continue
    r = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 box-xray"})
    html = urllib.request.urlopen(r, timeout=45).read().decode("utf-8", "ignore")
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    txt = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"[ \t]+", " ", txt)


def fetch_card(repo, cache=None, offline=False):
    cache = cache or CACHE_DIR
    name = repo.replace("/", "__") + ".md"
    for base in (cache, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures")):
        path = os.path.join(base, name)
        if os.path.exists(path):
            return open(path, encoding="utf-8", errors="ignore").read()
    path = os.path.join(cache, name)
    if offline:
        raise FileNotFoundError(i18n.t("オフラインでキャッシュ無し: {path}").format(path=path))
    os.makedirs(cache, exist_ok=True)
    req = urllib.request.Request(HF_RAW.format(repo=repo), headers={"User-Agent": "bench-ledger"})
    txt = urllib.request.urlopen(req, timeout=45).read().decode("utf-8", "ignore")
    open(path, "w", encoding="utf-8").write(txt)
    return txt


# ---------------------------------------------------------------- 表の分解
def split_row(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def is_sep(cells):
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c or "") for c in cells)


def parse_tables(text):
    lines = text.splitlines()
    tables, cur, start = [], [], None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("|"):
            if not cur:
                start = i
            cur.append(ln)
        else:
            if len(cur) >= 3:
                t = _mk_table(len(tables), cur, start)
                if t:
                    tables.append(t)
            cur = []
    if len(cur) >= 3:
        t = _mk_table(len(tables), cur, start)
        if t:
            tables.append(t)
    return tables


def _mk_table(idx, lines, start):
    rows = [split_row(l) for l in lines]
    if len(rows) < 3 or not is_sep(rows[1]):
        return None
    header = rows[0]
    if header and header[0] == "":
        header[0] = "Benchmark"
    body = rows[2:]
    width = max(len(r) for r in [header] + body)
    header += [""] * (width - len(header))
    body = [r + [""] * (width - len(r)) for r in body]
    return dict(idx=idx, header=header, rows=body, line_start=start,
                line_end=start + len(lines) - 1, raw=lines)


def is_divider(row):
    """見出し行（先頭セルだけ埋まり、他が空）は結合セルではなく区切り。"""
    return bool(row[0]) and not any(c for c in row[1:])



PERF_UNIT = re.compile(r"tok/s|tokens/s|\bms\b|\bms/|\bs\b|seconds|GiB|GB", re.I)


def perf_tables(tables):
    """性能表（行=指標、列=構成、単位が行名に書かれている）を拾う。
    スコア表（MMLU等）とは別物として扱い、同一表内の比較だけを許す。"""
    out = []
    for t in tables:
        body = [r for r in t["rows"] if any(c.strip() for c in r[1:])]
        if len(body) < 3:
            continue
        unit_rows = sum(1 for r in body if PERF_UNIT.search(r[0] or ""))
        num_cols = 0
        for j in range(1, len(t["header"])):
            vals = [r[j] for r in body if j < len(r)]
            if sum(1 for v in vals if re.search(r"\d", v or "")) >= max(3, len(vals) // 2):
                num_cols += 1
        if unit_rows >= 3 and num_cols >= 1:
            out.append(t)
    return out


def structure_issues(tab):
    issues = []
    if any(c == "" for c in tab["header"][1:]):
        issues.append("空ヘッダ(結合セルの疑い)")
    data = [r for r in tab["rows"] if not is_divider(r)]
    for r in data:
        if any(c == "" for c in r[1:]):
            issues.append("空セル(結合セルの疑い)")
            break
    if data:
        first = data[0]
        if not any(NUM.search(c) for c in first[1:]):
            if sum(1 for c in first if norm_key(c) and norm_key(c) in [norm_key(h) for h in tab["header"]]) >= 1:
                issues.append("階層ヘッダ(2段)")
    return issues


# ---------------------------------------------------------------- 値と条件
MISSING = ("-", "–", "—", "n/a", "na", "")


def parse_value(cell):
    raw = (cell or "").strip()
    if raw.lower() in MISSING:
        return None, "missing", raw
    s = MARK.sub("", raw).replace(",", "").replace("**", "").replace("`", "")
    if len(NUM.findall(s)) > 1:
        return None, "ambiguous", raw
    m = NUM.search(s)
    if not m:
        return None, "missing", raw
    v = float(m.group(0))
    low = s.lower()
    if "tok/s" in low or "tokens/s" in low:
        return v, "tok/s", raw
    if "%" in raw:
        return v, "%", raw
    if abs(v) <= 1.0 and "." in m.group(0):
        return v, "fraction", raw
    return v, "score", raw


LOWER_HINTS = ("lower is better", "lowerisbetter", "perplexity", "ppl", "latency",
               "ttft", "edit distance", "error rate", "wer")


def guess_direction(*texts):
    s = " ".join(t for t in texts if t).lower()
    if any(w in s for w in LOWER_HINTS):
        return "lower"
    if any(w in s for w in ("tok/s", "tokens/s", "throughput", "accuracy", "score", "elo", "pass")):
        return "higher"
    return "higher"          # ベンチの既定は高いほど良い


def cond_from_text(s):
    out = {}
    if not s:
        return out
    if re.search(r"\bno\s+tools?\b|\bwithout\s+tools?\b", s, re.I):
        out["tool"] = "no"
    elif re.search(r"\bwith\s+(tools?|search)\b|\bsearch\b", s, re.I):
        out["tool"] = "yes"
    if re.search(r"\bno\s*think(ing)?\b|non[\s-]*think", s, re.I):
        out["thinking"] = "off"
    m = re.search(r"(\d+)[\s-]*shot", s, re.I)
    if m:
        out["shots"] = m.group(1) + "-shot"
    elif re.search(r"zero[\s-]*shot", s, re.I):
        out["shots"] = "0-shot"
    elif re.search(r"few[\s-]*shot", s, re.I):
        out["shots"] = "few-shot"
    return out


def near_text(text, tab, window=12):
    """表の外側だけ（表そのものの行は含めない）。行内の条件は行名から取る。"""
    lines = text.splitlines()
    before = lines[max(0, tab["line_start"] - window):tab["line_start"]]
    after = lines[tab["line_end"] + 1:min(len(lines), tab["line_end"] + 1 + window)]
    return "\n".join(before + after)


def record_conditions(tab, r, c, near):
    """行名 → 列名 → 表の外側の文 の順に条件を重ねる（近い方が優先）。
    stated は「どこかに明記されていたか」。明記と不明を区別するために持つ。"""
    stated = {}
    for src in (cond_from_text(near), cond_from_text(tab["header"][c]),
                cond_from_text(tab["rows"][r][0])):
        for k, v in src.items():
            stated[k] = v
    return (dict(shots=stated.get("shots", "不明"), tool=stated.get("tool", "不明"),
                 thinking=stated.get("thinking", "不明")),
            {k: True for k in stated})


# ---------------------------------------------------------------- レコード
def verify(rec, cell_text):
    q = rec["quotes"]["value"]
    if not q or q not in cell_text:
        return False, "棄却:引用がセル外"
    qv = NUM.search(MARK.sub("", q).replace(",", ""))
    cv = NUM.search(MARK.sub("", cell_text).replace(",", ""))
    if not qv or not cv or float(qv.group(0)) != float(cv.group(0)):
        return False, "棄却:数値不一致"
    if rec["unit"] == "%" and not (0.0 <= rec["value"] <= 100.0):
        return False, "棄却:範囲外"
    if rec["unit"] == "fraction" and not (0.0 <= rec["value"] <= 1.0):
        return False, "棄却:範囲外"
    if rec["unit"] == "missing":
        return False, "棄却:値が読めない"
    return True, ""


MIXED = re.compile(r"reported by|taken from|as published|from the (paper|report)|"
                   r"cited from|per the (paper|report)", re.I)



def make_record(tab, r, c, cond, cond_quotes=None, stated=None):
    row = tab["rows"][r]
    cell = row[c]
    value, unit, vraw = parse_value(cell)
    return dict(
        model=tab["header"][c] or f"col{c}",
        bench_raw=row[0],
        bench=normalize_bench(row[0]) or "unknown",
        value=value if value is not None else 0.0,
        unit=unit,
        direction=guess_direction(row[0], tab["header"][c]),
        shots=cond.get("shots", "不明"), tool=cond.get("tool", "不明"),
        thinking=cond.get("thinking", "不明"),
        subset="不明", stated=dict(stated or {}),
        source=dict(table=tab["idx"], row=r, col=c),
        quotes=dict(bench=row[0], value=vraw, cond=(cond_quotes or {}).get("shots", "")),
        verdict="可", reason="",
    )


def build_records(tab, text):
    issues = structure_issues(tab)
    near = near_text(text, tab)
    if MIXED.search(near):
        issues.append("混在の合図(他所からの転記)")
    if issues:
        return [], issues
    recs = []
    for r in range(len(tab["rows"])):
        row = tab["rows"][r]
        if is_divider(row):
            continue
        for c in range(1, len(tab["header"])):
            cond, stated = record_conditions(tab, r, c, near)
            cell = row[c]
            if not cell:
                continue
            value, unit, vraw = parse_value(cell)
            if unit == "missing":
                continue
            if unit == "ambiguous":
                rec_amb = dict(model=tab["header"][c] or f"col{c}", bench_raw=row[0],
                               bench=normalize_bench(row[0]) or "unknown", value=0.0,
                               unit="unknown", direction="unknown", shots="不明", tool="不明",
                               thinking="不明", subset="不明", stated={},
                               source=dict(table=tab["idx"], row=r, col=c),
                               quotes=dict(bench=row[0], value=cell, cond=""),
                               verdict="不可", reason="要確認:複数数値")
                recs.append(rec_amb)
                continue
            rec = make_record(tab, r, c, cond, {}, stated)
            cell = row[c]
            ok, why = verify(rec, cell)
            if not ok:
                rec["verdict"], rec["reason"] = "不可", why
            elif MARK.search(cell):
                rec["verdict"], rec["reason"] = "不可", "要確認:脚注"
            elif rec["bench"] == "unknown":
                rec["verdict"], rec["reason"] = "不可", "未知:ベンチ"
            elif any(v == "不明" for v in (rec["shots"], rec["tool"], rec["thinking"])):
                rec["verdict"], rec["reason"] = "参考", "不明:条件"
            recs.append(rec)
    return recs, []


def mark_duplicates(recs):
    seen = {}
    for r in recs:
        if r["verdict"] not in ("可", "参考"):
            continue
        k = (r.get("repo"), r["model"], r["bench"], r["source"]["table"],
             r["shots"], r["tool"], r["thinking"])
        if k in seen and abs(seen[k]["value"] - r["value"]) > 1e-9:
            r["verdict"], r["reason"] = "不可", "棄却:重複"
            seen[k]["verdict"], seen[k]["reason"] = "不可", "棄却:重複"
        else:
            seen.setdefault(k, r)
    return recs


# ---------------------------------------------------------------- 比較
CMP_FIELDS = ("bench", "unit", "direction", "subset")


def cond_known(r):
    return all(r[f] != "不明" for f in ("shots", "tool", "thinking"))


def cond_compatible(a, b):
    """条件が両方既知で一致する時だけ True（不明は一致とみなさない）。"""
    for f in ("shots", "tool", "thinking"):
        if a[f] == "不明" or b[f] == "不明":
            return False
        if a[f] != b[f]:
            return False
    return True


def compare_records(recs):
    """同一表の中は条件同一とみなす。別表は条件が既知で一致する時だけ。"""
    pairs = []
    same = defaultdict(list)
    for r in recs:
        if r["verdict"] not in ("可", "参考"):
            continue
        key = (r.get("repo"), r["source"]["table"], r["bench"], r["unit"])
        if r["bench"] != "unknown" and r["unit"] not in ("unknown", "missing"):
            same[key].append(r)

    for key, rs in sorted(same.items(), key=lambda x: str(x[0])):
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                if a["model"] == b["model"]:
                    continue
                if not cond_compatible(a, b):
                    continue
                pairs.append((a, b, "同一表"))

    cross = defaultdict(list)
    for r in recs:
        if r["verdict"] == "可" and r["bench"] != "unknown":
            cross[(r["bench"], r["unit"], r["direction"], r["subset"],
                   r["shots"], r["tool"], r["thinking"])].append(r)
    for key, rs in sorted(cross.items(), key=lambda x: str(x[0])):
        models = {}
        for r in rs:
            models.setdefault((r.get("repo"), r["model"]), r)
        if len(models) < 2:
            continue
        vals = list(models.values())
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                a, b = vals[i], vals[j]
                if (a.get("repo"), a["source"]["table"]) == (b.get("repo"), b["source"]["table"]):
                    continue          # 同一表は上で数えている
                pairs.append((a, b, "条件一致"))
    return pairs


# ---------------------------------------------------------------- LLM（任意）
def llm_extract(text_excerpt, timeout=120):
    """ローカル板に候補を作らせる。返り値は検証前（必ず機械で検証する）。"""
    prompt = (
        "次の表からベンチマークの行だけを抽出してJSON配列で返してください。\n"
        "各要素: {\"bench_raw\": 行名の原文, \"model\": 列名の原文, "
        "\"value_quote\": セル内の数値の原文（そのまま写す）, "
        "\"shots\": \"0-shot|5-shot|不明\", \"tool\": \"yes|no|不明\", \"thinking\": \"on|off|不明\"}\n"
        "推測で補わないこと。前置きなし。\n\n" + text_excerpt
    )
    body = json.dumps({"model": LLM_MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 2048, "temperature": 0,
                       "chat_template_kwargs": {"thinking": False}}).encode()
    req = urllib.request.Request(LLM_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        out = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())
        txt = out["choices"][0]["message"]["content"] or ""
        m = re.search(r"\[.*\]", txt, re.S)
        return json.loads(m.group(0)) if m else []
    except Exception:
        return []


# ---------------------------------------------------------------- 出力
COLS = ["repo", "model", "bench", "bench_raw", "value", "unit", "shots", "tool", "thinking",
        "table", "row", "col", "verdict", "reason"]


def dump_tsv(recs, fh=sys.stdout):
    fh.write("\t".join(COLS) + "\n")
    for r in recs:
        fh.write("\t".join(str(x) for x in [
            r.get("repo", ""), r["model"], r["bench"], r["bench_raw"], f"{r['value']:.6g}",
            r["unit"], r["shots"], r["tool"], r["thinking"],
            r["source"]["table"], r["source"]["row"], r["source"]["col"],
            r["verdict"], r["reason"]]) + "\n")



# ---------------------------------------------------------------- 理由と講評
def pair_reason(a, b):
    """比較できない理由を1つ返す（比較できるなら None）。"""
    if a["bench"] != b["bench"]:
        return i18n.t("ベンチ名が違う")
    if a["unit"] != b["unit"]:
        return i18n.t("単位が違う（{ua} vs {ub}）").format(ua=a["unit"], ub=b["unit"])
    if a["direction"] != b["direction"]:
        return i18n.t("向きが違う（高いほど良い／低いほど良い）")
    for f, label in (("shots", i18n.t("shot数")), ("tool", i18n.t("tool有無")), ("thinking", "thinking")):
        s1, s2 = a.get("stated", {}).get(f), b.get("stated", {}).get(f)
        if bool(s1) != bool(s2):
            return i18n.t("{label}が片側だけ明記").format(label=label)
        if a[f] == "不明" or b[f] == "不明":
            return i18n.t("{label}が不明").format(label=label)
        if a[f] != b[f]:
            return i18n.t("{label}が違う（{va} vs {vb}）").format(label=label, va=a[f], vb=b[f])
    return None


def merge_ok(a, b):
    """同じ表の併記。条件の明記状態が同じで、明記があれば値も同じ時だけ。"""
    for f in ("shots", "tool", "thinking"):
        s1, s2 = a.get("stated", {}).get(f), b.get("stated", {}).get(f)
        if bool(s1) != bool(s2):
            return False
        if s1 and a[f] != b[f]:
            return False
    return True


BENCH_GROUP = {
    "mmlu": "知識", "mmlu_pro": "知識", "mmlu_redux": "知識", "mmmlu": "知識",
    "gpqa_diamond": "推論", "aime_2026": "推論", "aime_2025": "推論", "aime_2024": "推論",
    "hle": "推論", "bbeh": "推論", "tau2": "エージェント",
    "livecodebench": "コード", "codeforces_elo": "コード", "humaneval_plus": "コード",
    "swe_bench_verified": "コード", "math_500": "数学", "math_vision": "数学",
    "mrcr": "長文脈", "niah": "長文脈", "ruler": "長文脈", "longbench": "長文脈",
    "mmmu_pro": "視覚", "omnidocbench": "視覚", "medxpertqa": "視覚",
    "covost": "音声", "fleurs": "音声", "mt_bench": "対話", "arena_elo": "対話",
}


def better_delta(a, b):
    """正 = b が良い（向きを吸収した差）。"""
    raw = b["value"] - a["value"]
    return raw if a["direction"] != "lower" else -raw


def verdict_word(a, b):
    d = better_delta(a, b)
    mag = abs(d)
    if a["unit"] == "%":
        if mag < 1:
            return d, i18n.t("ほぼ同じ")
        if mag < 5:
            return d, i18n.t("差は小さい")
        if mag < 20:
            return d, i18n.t("差がはっきり出ている")
        return d, i18n.t("差が大きい")
    rel = mag / max(abs(a["value"]), abs(b["value"]), 1e-9)
    if rel < 0.03:
        return d, i18n.t("ほぼ同じ")
    if rel < 0.1:
        return d, i18n.t("差は小さい")
    if rel < 0.25:
        return d, i18n.t("差がはっきり出ている")
    return d, i18n.t("差が大きい")


SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*B\b")


def size_of(model):
    m = SIZE.search(model or "")
    return float(m.group(1)) if m else None


TONE = {
    "知識": "知識系はサイズ差が出にくい",
    "推論": "推論はサイズ差がそのまま出る",
    "コード": "コードはサイズ差が大きい",
    "長文脈": "長文脈はサイズ差が増幅される",
    "視覚": "視覚はモデルごとの作り込みの差が大きい",
    "音声": "音声は対応の有無が先に来る",
    "数学": "数学はサイズ差が出やすい",
    "エージェント": "エージェントは手順の実装差が混ざる",
    "対話": "対話は好みの差で、点数ほど離れないことがある",
}


def fmt_val(r):
    if r["unit"] == "%":
        return f"{r['value']:.4g}%"
    if r["unit"] == "tok/s":
        return f"{r['value']:.4g} tok/s"
    return f"{r['value']:.4g}"


def comment(a, b):
    unit = a["unit"]
    d, w = verdict_word(a, b)
    g = i18n.t(BENCH_GROUP.get(a["bench"], ""))
    head = i18n.t("{g}では").format(g=g) if g else ""
    sa, sb = size_of(a["model"]), size_of(b["model"])
    ratio = ""
    rv = None
    if sa and sb and sa != sb:
        big, small = max(sa, sb), min(sa, sb)
        rv = big / small
        ratio = i18n.t("サイズ{rv:.1f}倍").format(rv=rv)
    # 講評: サイズ差と点差の関係を見る（定型だが、数字に基づく）
    mag = abs(d)
    if rv and rv >= 3 and mag < 10:
        tone = i18n.t("サイズ差ほど離れていない")
    elif rv and rv <= 2 and mag >= 20:
        tone = i18n.t("同サイズ帯で大きく離れている（設計の差）")
    else:
        tone = i18n.t(TONE.get(g, "")) if TONE.get(g, "") else ""
    if unit == "%":
        core = i18n.t("{mag:.1f}pt差、{w}").format(mag=abs(d), w=w)
    else:
        rel = mag / max(abs(a["value"]), 1e-9) * 100
        core = i18n.t("{w}（{va} → {vb}、{rel:.0f}%差）").format(
            w=w, va=fmt_val(a), vb=fmt_val(b), rel=rel)
    if a["direction"] == "lower":
        core += i18n.t("（低いほど良い）")
    bits = [head + core]
    if ratio:
        bits.append(ratio)
    if tone:
        bits.append(tone)
    return i18n.t("／").join(bits)


def digest(recs, repo_names, text=""):
    pairs, notes = [], []
    groups = defaultdict(list)
    for r in recs:
        if r["verdict"] in ("可", "参考") and r["bench"] != "unknown":
            groups[(r.get("repo"), r["source"]["table"], r["bench"], r["unit"])].append(r)
    for key, rs in sorted(groups.items(), key=lambda x: str(x[0])):
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                if a["model"] == b["model"]:
                    continue
                why = pair_reason(a, b)
                if why is None:
                    pairs.append((a, b))
                elif merge_ok(a, b):
                    notes.append((a, b, why))

    print(i18n.t("\n=== 比べられた組（条件が既知で一致）: {n} ===").format(n=len(pairs)))
    for a, b in pairs:
        print(i18n.t("  {bench:<16} {modela} {vala} / {modelb} {valb}  … {cmt}").format(
            bench=a["bench"], modela=a["model"], vala=fmt_val(a),
            modelb=b["model"], valb=fmt_val(b), cmt=comment(a, b)))

    print(i18n.t("\n=== 同じ表に並んでいる組（比較ではない・条件が未記載）: {n} ===")
          .format(n=len(notes)))
    print(i18n.t("  ※同じ表なので手順は同じはずだが、条件が書かれていないため比較の判定には使わない"))
    by_bench = {}
    for a, b, why in notes:
        by_bench.setdefault(a["bench"], []).append((a, b, why))
    for bench, rows in sorted(by_bench.items()):
        for a, b, why in rows[:3]:
            print(i18n.t("  {bench:<16} {modela} {vala} / {modelb} {valb}  … {cmt}（{why}）").format(
                bench=bench, modela=a["model"], vala=fmt_val(a),
                modelb=b["model"], valb=fmt_val(b), cmt=comment(a, b), why=why))
        if len(rows) > 3:
            print(i18n.t("  {pad:<16} … 他 {n} 組（同じベンチ）").format(pad="", n=len(rows) - 3))

    preason = {}
    for a, b, why in notes:
        preason[why] = preason.get(why, 0) + 1
    if preason:
        print(i18n.t("\n=== 比べられなかった組の理由 ==="))
        for k, v in sorted(preason.items(), key=lambda x: -x[1]):
            print(i18n.t("  {k}: {v}組").format(k=i18n.t(k), v=v))

    tally = {}
    for r in recs:
        if r["verdict"] == "不可":
            tally[r["reason"]] = tally.get(r["reason"], 0) + 1
        elif r["verdict"] == "参考":
            tally["不明:条件（比較に使わない）"] = tally.get("不明:条件（比較に使わない）", 0) + 1
    perf = perf_tables(parse_tables(text)) if text else []
    if perf:
        print(i18n.t("\n=== 性能表（行=指標・列=構成）: {n}枚 ===").format(n=len(perf)))
        for t in perf[:3]:
            cols = [h for h in t["header"][1:] if h.strip()]
            print(i18n.t("  表{idx}: 行 {rows}・列 {cols}").format(
                idx=t["idx"], rows=len(t["rows"]), cols=", ".join(cols[:4]) or "—"))
            for r in [x for x in t["rows"] if any(c.strip() for c in x[1:])][:3]:
                vals = " / ".join(c.strip() for c in r[1:3])
                print(i18n.t("    ・{label}: {vals}").format(label=(r[0] or "")[:50], vals=vals))
        print(i18n.t("  ※ 同一表・同一行の値だけを比較に使える（条件は行名に書かれている）"))

    print(i18n.t("\n=== 比較できなかった理由 ==="))
    for k, v in sorted(tally.items(), key=lambda x: -x[1]):
        print(i18n.t("  {k}: {v}件").format(k=i18n.t(k), v=v))
    ex = {}
    for r in recs:
        if r["verdict"] == "不可" and r["reason"] not in ex:
            ex[r["reason"]] = r
    if ex:
        print(i18n.t("\n  代表例:"))
        for k, r in ex.items():
            print(i18n.t("  ・{k}: {bench} / {model} のセル「{cell}」").format(
                k=i18n.t(k), bench=r["bench_raw"][:40], model=r["model"][:24],
                cell=r["quotes"]["value"][:24]))



# ---------------------------------------------------------------- 一般向け
PLAIN = {
    "mmlu": "知識のテスト（MMLU）", "mmlu_pro": "知識のテスト（MMLU-Pro）",
    "gpqa_diamond": "大学院レベルの理科（GPQA）", "aime_2026": "数学の応用問題（AIME）",
    "hle": "超難問（HLE）", "bbeh": "難問セット（BIG-Bench Extra Hard）",
    "livecodebench": "プログラミング（LiveCodeBench）",
    "codeforces_elo": "競技プログラミングのレート（Codeforces）",
    "mrcr": "長い文脈の検索（MRCR 128k）", "niah": "長文の穴埋め（Needle）",
    "mmmu_pro": "図や表を読む（MMMU-Pro）", "omnidocbench": "書類の読み取り（OmniDocBench）",
    "math_vision": "図形の数学（MATH-Vision）", "covost": "音声の翻訳（CoVoST）",
    "tau2": "道具を使う課題（Tau2）", "gsm8k": "算数の文章題（GSM8K）",
    "ifeval": "指示の守り方（IFEval）", "hellaswag": "常識の続き（HellaSwag）",
    "arc_challenge": "科学の知識（ARC-Challenge）", "ruler": "長文脈（RULER）",
    "longbench": "長文脈（LongBench）", "humaneval_plus": "コード生成（HumanEval+）",
    "swe_bench_verified": "実務のコード修正（SWE-bench）",
    "fleurs": "音声の聞き取り（FLEURS）",
}


def plain(recs, top=1):
    """専門用語を避けて、大きい差だけ並べる。向きと条件の揃い方を尊重する。"""
    from collections import Counter
    groups = defaultdict(list)
    for r in recs:
        if r["verdict"] in ("可", "参考") and r["bench"] != "unknown" and r["value"] is not None:
            groups[(r["bench"], r["unit"], r.get("repo"))].append(r)

    rows = []
    for (bench, unit, repo), rs in groups.items():
        # 条件の明記状態が同じモデルだけ残す（no think の列を混ぜない）
        sigs = Counter(tuple(sorted(r.get("stated", {}).keys())) for r in rs)
        if not sigs:
            continue
        sig = sigs.most_common(1)[0][0]
        rs = [r for r in rs if tuple(sorted(r.get("stated", {}).keys())) == sig]
        uniq = {}
        for r in rs:
            uniq.setdefault(r["model"], r)
        vals = list(uniq.values())
        if len(vals) < 2:
            continue
        lower = vals[0]["direction"] == "lower"
        best = min(vals, key=lambda r: r["value"]) if lower else max(vals, key=lambda r: r["value"])
        worst = max(vals, key=lambda r: r["value"]) if lower else min(vals, key=lambda r: r["value"])
        if unit == "%":
            gap = best["value"] - worst["value"]
            score = gap
        else:
            gap = best["value"] / worst["value"] if worst["value"] else 0
            score = max(gap, 1 / gap) if gap else 0
        rows.append((score, bench, unit, best, worst, gap, lower))
    rows.sort(key=lambda x: -x[0])

    n_pairs = sum(1 for r in recs if r["verdict"] == "可")
    print(i18n.t("【結論】"))
    if n_pairs == 0:
        print(i18n.t("  まともに比べられる組はありませんでした。理由はかんたんで、"))
        print(i18n.t("  モデルカードに「何-shotか」「道具を使ってよいか」といった条件が書かれていないからです。"))
        print(i18n.t("  条件が違う数字を並べても意味がないので、この道具は「比べない」と返します。"))
    else:
        print(i18n.t("  条件が揃っている組が {n} 件ありました。").format(n=n_pairs))

    print(i18n.t("\n【それでも読める: 同じ表の中で、いちばん開いているところ】"))
    for i, (score, bench, unit, best, worst, gap, lower) in enumerate(rows[:top], 1):
        label = PLAIN.get(bench, bench)
        label = i18n.t(label)
        tail = i18n.t("（低いほど良い）") if lower else ""
        if unit == "%":
            body = i18n.t("{vb:.1f}% と {vw:.1f}%（{gap:.1f}点の差）").format(
                vb=best["value"], vw=worst["value"], gap=gap)
        else:
            body = i18n.t("{vb:.4g} と {vw:.4g}（{gap:.1f}倍）").format(
                vb=best["value"], vw=worst["value"], gap=gap)
        print(i18n.t("  {i}. {label}{tail}").format(i=i, label=label, tail=tail))
        print(i18n.t("     {best} と {worst} … {body}").format(
            best=best["model"], worst=worst["model"], body=body))

    print(i18n.t("\n【注意】"))
    print(i18n.t("  上の数字は「同じ表に並んでいる」だけです。条件が揃っている保証はないので、"))
    print(i18n.t("  宣伝文句として使うには足りません。条件が書かれたカードなら、ちゃんと比較できます。"))



def html_card(recs, path, top=1):
    """一般向けの1枚カード（HTML）。数値は台帳から作る。"""
    import html as H
    groups = defaultdict(list)
    for r in recs:
        if r["verdict"] in ("可", "参考") and r["bench"] != "unknown" and r["value"] is not None:
            groups[(r["bench"], r["unit"], r.get("repo"))].append(r)
    items = []
    from collections import Counter
    for (bench, unit, repo), rs in groups.items():
        # 条件の明記状態が同じモデルだけ（no think の列を混ぜない）
        sigs = Counter(tuple(sorted(r.get("stated", {}).keys())) for r in rs)
        if sigs:
            sig = sigs.most_common(1)[0][0]
            rs = [r for r in rs if tuple(sorted(r.get("stated", {}).keys())) == sig]
        uniq = {}
        for r in rs:
            uniq.setdefault(r["model"], r)
        vals = list(uniq.values())
        if len(vals) < 2:
            continue
        lower = vals[0]["direction"] == "lower"
        best = min(vals, key=lambda r: r["value"]) if lower else max(vals, key=lambda r: r["value"])
        worst = max(vals, key=lambda r: r["value"]) if lower else min(vals, key=lambda r: r["value"])
        if unit == "%":
            gap, score = best["value"] - worst["value"], best["value"] - worst["value"]
            fmt = lambda v: f"{v:.1f}%"
        else:
            gap = best["value"] / worst["value"] if worst["value"] else 0
            score = gap if gap >= 1 else (1 / gap if gap else 0)
            fmt = lambda v: f"{v:.4g}"
        items.append(dict(bench=bench, unit=unit, best=best, worst=worst, gap=gap, score=score, fmt=fmt, lower=lower))
    items.sort(key=lambda x: -x["score"])
    items = items[:top]
    n_pairs = sum(1 for r in recs if r["verdict"] == "可")
    top = items[0]["score"] if items else 1

    rows = []
    for it in items:
        label = PLAIN.get(it["bench"], it["bench"])
        label = i18n.t(label)
        delta = (i18n.t("{gap:.1f}点").format(gap=it["gap"]) if it["unit"] == "%"
                 else i18n.t("{gap:.1f}倍").format(gap=it["gap"]))
        vmax = max(it["best"]["value"], it["worst"]["value"]) or 1
        wb = max(4, int(100 * it["best"]["value"] / vmax))
        ww = max(4, int(100 * it["worst"]["value"] / vmax))
        rows.append(f"""
      <div class="item">
        <div class="lab">{H.escape(label)}</div>
        <div class="pair">
          <div class="m">{H.escape(it['best']['model'].strip())}</div>
          <div class="bar"><span style="width:{wb}%"></span></div>
          <div class="v">{it['fmt'](it['best']['value'])}</div>
        </div>
        <div class="pair">
          <div class="m">{H.escape(it['worst']['model'].strip())}</div>
          <div class="bar dim-bar"><span style="width:{ww}%"></span></div>
          <div class="v">{it['fmt'](it['worst']['value'])}</div>
        </div>
        <div class="delta">{H.escape(i18n.t("差 {d}").format(d=delta))}</div>
      </div>""")

    verdict = i18n.t("比べられる組は {n}").format(n=n_pairs)
    sub = (i18n.t("条件（何-shot・道具の有無）がカードに書かれていないので、この道具は比べません。")
           if n_pairs == 0 else i18n.t("条件が揃っている組だけを並べています。"))
    foot = i18n.t("数字は同じ表に並んでいるだけで、条件が揃っている保証はありません。\n"
                  "  宣伝文句に使うには足りません。")
    doc = f"""<!doctype html><html lang="{i18n.LANG}"><meta charset="utf-8">
<style>
  body {{ margin:0; background:transparent; color:var(--foreground,#111);
         font-family:inherit; }}
  .card {{ padding:18px 20px; border:1px solid var(--border,#e3e3e3); border-radius:14px; background:var(--card,transparent); }}
  .k {{ font-size:34px; font-weight:700; letter-spacing:-.5px; }}
  .s {{ color:var(--muted-foreground,#666); font-size:13px; margin-top:2px; }}
  .h {{ margin:16px 0 6px; font-size:12px; letter-spacing:.08em; color:var(--muted-foreground,#666); }}
  .item {{ margin:16px 0 6px; }}
  .lab {{ font-size:13px; margin-bottom:8px; }}
  .pair {{ display:grid; grid-template-columns:130px 1fr 74px; gap:8px; align-items:center; margin:5px 0; }}
  .m {{ font-size:12px; color:var(--muted-foreground,#666); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .bar {{ height:10px; background:var(--border,#e3e3e3); border-radius:5px; overflow:hidden; }}
  .bar span {{ display:block; height:10px; background:var(--accent,#5b6cff); border-radius:5px; }}
  .dim-bar span {{ opacity:.45; }}
  .v {{ font-size:12px; text-align:right; font-variant-numeric:tabular-nums; }}
  .delta {{ font-size:12px; color:var(--muted-foreground,#666); margin-top:6px; }}
  .f {{ margin-top:14px; font-size:11px; color:var(--muted-foreground,#666); line-height:1.5; }}
</style>
<div class="card">
  <div class="k">{H.escape(verdict)}</div>
  <div class="s">{H.escape(sub)}</div>
  <div class="h">{i18n.t("同じ表の中で、いちばん開いているところ")}</div>
  {''.join(rows)}
  <div class="f">{foot}</div>
</div></html>"""
    open(path, "w", encoding="utf-8").write(doc)
    print(i18n.t("書いた: {path}").format(path=path))


def analyze(repo, args):
    text = fetch_card(repo, args.cache or CACHE_DIR, args.offline)
    tabs = parse_tables(text)
    recs, skipped = [], []
    for t in tabs:
        rs, issues = build_records(t, text)
        if issues:
            skipped.append(dict(table=t["idx"], issues=issues))
            continue
        if rs and not any(r["bench"] != "unknown" for r in rs):
            skipped.append(dict(table=t["idx"], issues=["ベンチ表でない(既知のベンチ0)"]) )
            continue
        recs.extend(rs)
    if args.llm and not args.offline:
        for t in tabs:
            near = near_text(text, t)
            for cand in llm_extract("\n".join(t["raw"])):
                cell = (cand.get("value_quote") or "").strip()
                hits = [(r, c) for r in range(len(t["rows"]))
                        for c in range(1, len(t["header"])) if cell and cell in t["rows"][r][c]]
                if len(hits) != 1:
                    recs.append(dict(model=cand.get("model", "?"), bench_raw=cand.get("bench_raw", ""),
                                     bench=normalize_bench(cand.get("bench_raw", "")) or "unknown",
                                     value=0.0, unit="unknown", direction="unknown",
                                     shots=cand.get("shots", "不明"), tool=cand.get("tool", "不明"),
                                     thinking=cand.get("thinking", "不明"), subset="不明", stated={},
                                     source=dict(table=t["idx"], row=-1, col=-1),
                                     quotes=dict(bench=cand.get("bench_raw", ""), value=cell, cond=""),
                                     verdict="不可",
                                     reason="棄却:座標が一意でない" if cell else "棄却:引用なし"))
                    continue
                r, c = hits[0]
                cond, stated = record_conditions(t, r, c, near)
                rec = make_record(t, r, c, cond, {})
                rec["stated"] = dict(stated)
                cand_bench = normalize_bench(cand.get("bench_raw", ""))
                if rec["bench"] == "unknown" and cand_bench:
                    rec["bench"], rec["bench_raw"] = cand_bench, cand.get("bench_raw", "")
                ok, why = verify(rec, t["rows"][r][c])
                if not ok:
                    rec["verdict"], rec["reason"] = "不可", why
                elif rec["bench"] == "unknown":
                    rec["verdict"], rec["reason"] = "不可", "未知:ベンチ"
                else:
                    rec["verdict"], rec["reason"] = "可", ""
                    rec["from"] = "llm"
                recs.append(rec)
    mark_duplicates(recs)
    recs.sort(key=lambda r: (r["source"]["table"], r["source"]["row"], r["source"]["col"], r["model"]))
    return recs, skipped


def main():
    i18n.preset(sys.argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default=None, help=i18n.t("1枚を台帳にする（HF repo）"))
    ap.add_argument("--url", default=None, help=i18n.t("URLのREADMEを台帳にする（GitHub等）"))
    ap.add_argument("--compare", default=None, help=i18n.t("カンマ区切りのrepoを比較"))
    ap.add_argument("--ledger", default=None, help=i18n.t("TSVの出力先（- で stdout）"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--offline", action="store_true", help=i18n.t("ネットワークもLLMも使わない"))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--llm", action="store_true", help=i18n.t("ローカル板で候補抽出も行う"))
    ap.add_argument("--agent", choices=["auto", "on", "off"], default="auto",
                    help="reader agent for the table conditions (agent reads, the machine compares)")
    ap.add_argument("--digest", action="store_true",
                    help=i18n.t("比べられた組と講評、比べられない理由を並べる"))
    ap.add_argument("--plain", action="store_true", help=i18n.t("一般向けの言い方で要約する"))
    ap.add_argument("--html", default=None, help=i18n.t("一般向けの1枚カードをHTMLで書く"))
    ap.add_argument("--top", type=int, default=1, help=i18n.t("ハイライトの件数（既定1）"))
    i18n.add_lang_arg(ap)
    args = ap.parse_args()
    if args.url:
        txt_url = fetch_url_text(args.url)
        key = "url__" + hashlib.md5(args.url.encode("utf-8")).hexdigest()[:12]
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(os.path.join(CACHE_DIR, key + ".md"), "w", encoding="utf-8") as fh:
            fh.write(txt_url)
        url_text = txt_url
        args.card = key
    i18n.set_lang(args.lang or i18n.LANG)

    if args.compare:
        repos = [x.strip() for x in args.compare.split(",") if x.strip()]
    elif args.card:
        repos = [args.card]
    else:
        ap.error(i18n.t("--card か --compare が要る"))

    # 条件カード（エージェントは読むだけ。比較の判定は機械）
    card, agent_used = {}, False
    if args.agent != "off" and not args.offline and (args.agent == "on" or ra.available()):
        txt = locals().get("url_text") or ""
        if not txt and len(repos) == 1:
            try:
                txt = fetch_card(repos[0], cache=None, offline=args.offline)
            except Exception:
                txt = ""
        if txt:
            card, _iss, agent_used = ra.read(txt)
    if agent_used:
        n_open = sum(1 for x in ra.opened(card) if x)
        extra = []
        if card.get("precision"):
            extra.append(i18n.t("精度 {p}").format(p=card["precision"]))
        if card.get("single_stream") is False:
            extra.append(i18n.t("合算の可能性"))
        print(i18n.t("■ 条件: エージェント読取（開示 {n}/7）{extra}").format(
            n=n_open, extra=(" " + "／".join(extra)) if extra else ""))
    else:
        print(i18n.t("■ 条件: 機械の表記から（エージェント off）"))

    all_recs, all_skipped = [], []
    for repo in repos:
        try:
            recs, skipped = analyze(repo, args)
        except FileNotFoundError as e:
            print(i18n.t("取得不可: {e}").format(e=e), file=sys.stderr)
            return 2
        for r in recs:
            r["repo"] = repo
        all_recs.extend(recs)
        all_skipped.extend(skipped)

    if args.json:
        json.dump(all_recs, sys.stdout, ensure_ascii=False, indent=1)
        print()
        return 0

    if args.ledger:
        if args.ledger == "-":
            dump_tsv(all_recs, sys.stdout)
        else:
            with open(args.ledger, "w", encoding="utf-8") as fh:
                dump_tsv(all_recs, fh)

    if args.html:
        html_card(all_recs, args.html, args.top)
        return 0

    if args.plain:
        plain(all_recs, args.top)
        return 0

    if args.digest:
        digest(all_recs, repos, locals().get("url_text", ""))
        return 0

    if args.compare:
        pairs = compare_records(all_recs)
        print(i18n.t("\n=== 比較（{r}枚 / 組 {p}）===").format(r=len(repos), p=len(pairs)))
        for a, b, kind in pairs:
            unit = a["unit"] if a["unit"] != "%" else "%"
            d = b["value"] - a["value"]
            cond = f"{a['shots']}/tool={a['tool']}/think={a['thinking']}"
            tier = (i18n.t("比較可") if (a["verdict"] == "可" and b["verdict"] == "可")
                    else i18n.t("参考"))
            print(i18n.t("{tier}[{kind}]  {bench:<16} {ma}={va:.4g}{unit}  "
                         "{mb}={vb:.4g}{unit}  Δ{d:+.4g}  ({cond})").format(
                tier=tier, kind=i18n.t(kind), bench=a["bench"], ma=a["model"],
                va=a["value"], mb=b["model"], vb=b["value"], unit=unit, d=d, cond=cond))
        reasons = {}
        for r in all_recs:
            if r["verdict"] in ("不可", "参考"):
                k = r["reason"] or r["verdict"]
                reasons[k] = reasons.get(k, 0) + 1
        if reasons:
            print(i18n.t("\n=== 比べなかった理由 ==="))
            for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
                print(i18n.t("{k}: {v}件").format(k=i18n.t(k), v=v))
        if all_skipped:
            print(i18n.t("\n=== 自動判定しなかった表 ==="))
            for s in all_skipped:
                print(i18n.t("表{n}: {issues}").format(
                    n=s["table"], issues=" / ".join(i18n.t(x) for x in s["issues"])))
    elif not args.ledger:
        dump_tsv(all_recs)
    return 0


if __name__ == "__main__":
    sys.exit(main())