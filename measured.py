#!/usr/bin/env python3
"""measured — 実測 tok/s の台帳（載せていない人のレシピにも、測った値で比べられるように）。

保存先: ~/.cache/box-xray/measured.json（BOXXRAY_MEASURED で差し替え可）
形: { "<model>": [ {"tok_s": 71.32, "hw": "gb10", "nodes": 4, "ctx": 1048576,
                     "bits": "fp8", "source": "spark-ds41f README single-stream c1",
                     "date": "2026-12-07"} ... ] }

使い方:
  python3 measured.py add --model deepseek-ai/DeepSeek-V4.1-Flash -t 71.32 --hw gb10 \
      --nodes 4 --ctx 1048576 --bits fp8 --source "spark-ds41f README"
  python3 measured.py lookup --model deepseek-ai/DeepSeek-V4.1-Flash --hw gb10 --nodes 4
  python3 measured.py list
"""
import argparse
import json
import os
import sys

import i18n


def path():
    return os.environ.get("BOXXRAY_MEASURED") or os.path.expanduser("~/.cache/box-xray/measured.json")


def load():
    try:
        with open(path(), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save(d):
    p = path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def add(model, tok_s, hw="", nodes=None, ctx=None, bits="", source="", date=""):
    d = load()
    rows = d.setdefault(model, [])
    rows = [r for r in rows if not (r.get("hw") == hw and r.get("nodes") == nodes and r.get("ctx") == ctx)]
    rows.append(dict(tok_s=float(tok_s), hw=hw, nodes=nodes, ctx=ctx, bits=bits,
                     source=source, date=date))
    d[model] = rows
    save(d)
    return rows


def lookup(model, hw="", nodes=None, ctx=None):
    """同じモデルの実測を探す。hw と台数が一致するものを優先し、次に近い台数。"""
    d = load()
    rows = d.get(model) or []
    if not rows:
        return None
    # 構成が違う実測は使わない（台数かHWが食い違うものは除外）
    if nodes is not None:
        rows = [r for r in rows if r.get("nodes") == nodes]
    if hw:
        rows = [r for r in rows if not r.get("hw") or r.get("hw") == hw]
    if not rows:
        return None
    def score(r):
        s = 0
        if r.get("hw") == hw:
            s += 2
        if r.get("nodes") == nodes:
            s += 2
        elif r.get("nodes") and nodes:
            s -= abs((r.get("nodes") or 0) - nodes)
        return s
    best = sorted(rows, key=score, reverse=True)[0]
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description="ledger of measured tok/s")
    ap.add_argument("--lang", default=None, choices=["ja", "en", "zh", "ko"])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--model", required=True)
    a.add_argument("-t", "--tok-s", type=float, required=True)
    a.add_argument("--hw", default="")
    a.add_argument("--nodes", type=int, default=None)
    a.add_argument("--ctx", type=int, default=None)
    a.add_argument("--bits", default="")
    a.add_argument("--source", default="", help="where the number comes from")
    a.add_argument("--date", default="")
    l = sub.add_parser("lookup")
    l.add_argument("--model", required=True)
    l.add_argument("--hw", default="")
    l.add_argument("--nodes", type=int, default=None)
    sub.add_parser("list")
    args = ap.parse_args(argv)
    if getattr(args, "lang", None):
        i18n.set_lang(args.lang)
    if args.cmd == "add":
        add(args.model, args.tok_s, args.hw, args.nodes, args.ctx, args.bits, args.source, args.date)
        print(i18n.t("台帳に追加: {m} {v} tok/s").format(m=args.model, v=args.tok_s))
    elif args.cmd == "lookup":
        r = lookup(args.model, args.hw, args.nodes)
        if not r:
            print(i18n.t("台帳に実測がありません"))
            return 1
        print(json.dumps(r, ensure_ascii=False))
    else:
        d = load()
        for m, rows in sorted(d.items()):
            for r in rows:
                print(f"{m}\t{r['tok_s']}\t{r.get('hw')}\t{r.get('nodes')}\t{r.get('ctx')}\t{r.get('source')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())