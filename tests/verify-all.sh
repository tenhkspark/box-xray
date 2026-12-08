#!/usr/bin/env bash
# full-sweep の最終ゲート。各行は chk "名前" $?（0=OK）。
set -uo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)          # box-xray/tests
BOX=$(cd "$DIR/.." && pwd)
SWEEP=$(cd "$BOX/.." && pwd)/fullsweep
ok=0; ng=0; skip=0
chk() { local n="$1" rc="$2"; if [ "$rc" -eq 0 ]; then echo "OK   $n"; ok=$((ok+1)); elif [ "$rc" -eq 2 ]; then echo "SKIP $n"; skip=$((skip+1)); else echo "NG   $n"; ng=$((ng+1)); fi; }
TMP=$(mktemp -d)

# 1. manifest
python3 - "$SWEEP" <<'PY'
import json, os, sys
p = os.path.join(sys.argv[1], "manifest.json")
d = json.load(open(p, encoding="utf-8"))
items = d["items"]
assert items, "empty manifest"
for it in items:
    assert it.get("org") and it.get("kind") and it.get("url") and it.get("id"), it
PY
chk "manifest has items with org/kind/url/id" $?

# 2-3. every item has a non-empty output with the three markers
python3 - "$SWEEP" <<'PY'
import json, os, sys
d = json.load(open(os.path.join(sys.argv[1], "manifest.json"), encoding="utf-8"))
missing = []
bad = []
for it in d["items"]:
    p = os.path.join(sys.argv[1], "out", it["id"] + ".txt")
    if not os.path.exists(p) or os.path.getsize(p) < 40:
        missing.append(it["id"]); continue
    t = open(p, encoding="utf-8").read()
    if not ("出所:" in t and "主張" in t and "ここまで自動出力" in t):
        bad.append(it["id"])
print("missing", len(missing), missing[:10])
print("bad", len(bad), bad[:10])
sys.exit(1 if missing or bad else 0)
PY
chk "out/: one file per item, non-empty, with markers" $?

# 4. exhaustive audit
python3 "$BOX/tests/audit.py" > "$TMP/audit.log" 2>&1; chk "audit (0 unexplained, 0 invariant violations)" $?
grep -q "unexplained 0" "$TMP/audit.log"; chk "audit: no unexplained judgeable number" $?

# 5. unit / acceptance / static
bash "$BOX/tests/run_all.sh" > "$TMP/tests.log" 2>&1; chk "unit tests" $?
python3 "$BOX/i18n_accept.py" > "$TMP/i18n.log" 2>&1; chk "i18n acceptance" $?
grep -q "RESULT: PASS" "$TMP/i18n.log"; chk "i18n PASS" $?
bash "$BOX/tests/ci_static.sh" > "$TMP/static.log" 2>&1; chk "ci_static" $?

# 6. structural equality across languages
T="8.3x faster at 32k context on RTX 5090, fp8, batch 1"
for L in ja en zh ko; do
  python3 "$BOX/spot_check.py" --text "$T" --agent off --lang $L > "$TMP/$L.log" 2>&1 || exit 1
done
python3 - "$TMP" <<'PY'
import re, sys
n = {}
for lang in ("ja", "en", "zh", "ko"):
    t = open(f"{sys.argv[1]}/{lang}.log", encoding="utf-8").read()
    m = re.search(r"(?:主張|主张|주장|Claims)\s*(\d+)", t)
    n[lang] = int(m.group(1)) if m else None
print(n)
sys.exit(0 if len(set(n.values())) == 1 and None not in n.values() else 1)
PY
chk "4-language structural equality (claim count)" $?

# 7. docs mention the full sweep (4 languages)
for f in README.md README.en.md README.zh.md README.ko.md; do
  grep -qiE "full.?sweep|全件|全数|sweep" "$BOX/$f" || { echo "missing: $f"; exit 1; }
done > /dev/null 2>&1; chk "README 4 languages mention the full sweep" $?

echo "----"
echo "OK=$ok NG=$ng SKIP=$skip"
rm -rf "$TMP"
[ "$ng" -eq 0 ] && { echo "DONE"; exit 0; } || { echo "NOT DONE"; exit 1; }
