#!/usr/bin/env python3
"""全数監査: 本文の数字がすべて「主張」として説明されたかを数える。

標本のテストではなく、手元の全コーパス（掃引したX投稿・fixture）を回し、
拾えなかった数字の文脈を頻度順に出す。0件になるまで直すための道具。
"""
import glob
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import spot_check as sc  # noqa: E402

SIZE_MEM = re.compile(r"(?<![A-Za-z0-9./_-])(\d[\d,]*(?:\.\d+)?)\s*(B(?![A-Za-z0-9-])|GB|GiB|MB|TB)\b", re.I)

CTX_LEN = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(k|K|m|M|万)\s*(?:tokens?|context|文脈|ctx)", re.I)

# 判定に使う型（速度の倍率・tok/s・%）だけを全数監査の対象にする。
# モデルサイズ(35B)・メモリ(32GB)・量子化は主張ではないので対象外（別の検査で見る）。
NUM_WITH_UNIT = re.compile(
    r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*"
    r"(tok/s|t/s|tokens?/s|tokens?\s+per\s+second|tokens?\s+a\s+second|tps|トークン/秒|字/秒|tok/秒|"
    r"×|x\b|X\b|倍|%)",
    re.I)


def corpus():
    items = []
    sweep = os.path.join(os.path.dirname(HERE), "..", "sweep100")
    for p in ("posts.json", "hype_posts.json"):
        f = os.path.join(sweep, p)
        if os.path.exists(f):
            for x in json.load(open(f, encoding="utf-8")):
                t = re.sub(r"\s*(?:&mdash;|—)\s*[^—]{0,90}$", "", x["text"] or "")
                t = re.sub(r"\s*pic\.twitter\.com/\S+\s*$", "", t)
                items.append((p + " " + x.get("url", ""), t.strip()))
    for f in glob.glob(os.path.join(HERE, "tests/fixtures/*.md")):
        items.append((os.path.basename(f), open(f, encoding="utf-8").read()))
    for f in glob.glob(os.path.join(sweep, "extra", "*.md")):
        items.append(("extra/" + os.path.basename(f), open(f, encoding="utf-8").read()))
    return items


def invariants(texts):
    """出力の不変条件（負の件数・未置換のプレースホルダ・None・例外）。"""
    import subprocess
    bad = []
    for name, t in texts:
        r = subprocess.run(["python3", os.path.join(os.path.dirname(HERE), "spot_check.py"),
                            "--text", t, "--agent", "off"], capture_output=True, text=True, timeout=120)
        out = r.stdout
        for label, rx in (("neg-noise", r"除外ノイズ: -"),
                          ("placeholder", r"\{[a-z_][a-z_0-9:.,!]*\}"),
                          ("none", r"\bNone\b"),
                          ("crash", r"Traceback")):
            if __import__("re").search(rx, out):
                bad.append((label, name[-24:]))
    return bad


def main():
    texts = corpus()
    total_spans = explained = skipped = 0
    misses = Counter()
    examples = {}
    for name, t in texts:
        claims = sc.dedupe_overlapping(sc.drop_bare_token_ctx(sc.extract(t), t))
        spans = [(c["offset"], c["offset"] + len(c.get("quote") or "")) for c in claims]
        for m in NUM_WITH_UNIT.finditer(t):
            total_spans += 1
            a, b = m.start(), m.end()
            if any(s0 <= a < s1 or s0 < b <= s1 for s0, s1 in spans):
                explained += 1
                continue
            if (m.group(2) or "").lower() in ("x", "×") and (
                    re.match(r"\s*(rtx|nvidia|gpu|radeon|rx|arc|spark|instinct|node|nodes)", t[b:b + 24], re.I)
                    or re.match(r"\s*\d", t[b:b + 2])):
                skipped += 1      # 装置数（1× RTX 3090）・掛け算（4×262K）は倍率ではない
                continue
            key = (m.group(2) or "").lower()
            ctx = re.sub(r"\s+", " ", t[max(0, a - 30):b + 20]).strip()
            misses[key] += 1
            examples.setdefault(key, []).append(f"[{name[-28:]}] {ctx[:80]}")
    unexp = total_spans - explained - skipped
    print(f"sources {len(texts)}  numbers-with-unit {total_spans}  explained {explained} "
          f"({100.0 * explained / max(1, total_spans):.1f}%)  skipped {skipped}  unexplained {unexp}")
    ctx_total = ctx_hit = ctx_skip = 0
    for name, t in texts:
        claims = sc.dedupe_overlapping(sc.drop_bare_token_ctx(sc.extract(t), t))
        spans = [(c["offset"], c["offset"] + len(c.get("quote") or "")) for c in claims]
        for m in CTX_LEN.finditer(t):
            ctx_total += 1
            a, b = m.start(), m.end()
            if any(s0 <= a < s1 or s0 < b <= s1 for s0, s1 in spans):
                ctx_hit += 1
            else:
                _ls = t.rfind("\n", 0, a) + 1
                _le = t.find("\n", a)
                _line = t[_ls:_le if _le >= 0 else len(t)]
                if "|" in _line and re.search(r"prompt\s*\(", _line, re.I):
                    skipped += 1; ctx_skip += 1   # 表の見出し「Prompt (4K tokens)」は主張ではない
                    continue
                _near = t[max(0, a - 30):b + 20]
                if re.search(r"price|pricing|cost|\$|per\s+1M|/\s*1M|corpus|trained|KV\s*cache|KV\b|"
                             r"peaked|near\s+\d|at about", _near, re.I):
                    skipped += 1; ctx_skip += 1   # 価格・コーパス・学習量は文脈長ではない
                    continue
                _key = "ctx:" + (m.group(2) or "").lower()
                misses[_key] += 1
                _ctx = re.sub(r"\s+", " ", t[max(0, a - 25):b + 15])[:80]
                examples.setdefault(_key, []).append("[" + name[-28:] + "] " + _ctx)
    print(f"context-length spans {ctx_total}  explained {ctx_hit}  skipped {ctx_skip}  "
          f"unexplained {ctx_total - ctx_hit - ctx_skip}")

    sm_total = sm_hit = 0
    for name, t in texts:
        claims = sc.dedupe_overlapping(sc.drop_bare_token_ctx(sc.extract(t), t))
        spans = [(c["offset"], c["offset"] + len(c.get("quote") or "")) for c in claims]
        for m in SIZE_MEM.finditer(t):
            sm_total += 1
            a, b = m.start(), m.end()
            if any(s0 <= a < s1 or s0 < b <= s1 for s0, s1 in spans):
                sm_hit += 1
            else:
                _key = "size/mem:" + (m.group(2) or "").lower()
                misses[_key] += 1
                _ctx = re.sub(r"\s+", " ", t[max(0, a - 25):b + 15])[:80]
                examples.setdefault(_key, []).append("[" + name[-28:] + "] " + _ctx)
    print(f"size/memory spans {sm_total}  explained {sm_hit}  unexplained {sm_total - sm_hit}")

    print("\n== unexplained by unit (top 25) ==")
    for u, n in misses.most_common(25):
        print(f"{n:4d}  {u!r:12}  e.g. {examples[u][0]}")
    bad = invariants(texts)
    print(f"invariant violations {len(bad)}")
    for label, name in bad[:10]:
        print(f"  {label}: {name}")

    if bad:
        return 1
    if ctx_total - ctx_hit - ctx_skip > 0:
        return 1
    return 0 if not misses else 1


if __name__ == "__main__":
    sys.exit(main())
