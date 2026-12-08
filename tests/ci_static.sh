#!/usr/bin/env bash
# 静的な公開前チェック（git 不要）。CI とローカルで同じものを見る。
set -uo pipefail
DIR=$(cd "$(dirname "$0")/.." && pwd)
ok=0; ng=0
chk() { local n="$1" rc="$2"; if [ "$rc" -eq 0 ]; then echo "OK   $n"; ok=$((ok+1)); else echo "NG   $n"; ng=$((ng+1)); fi; }

# 1. README / AGENTS の4言語
n=0
for f in README.md README.en.md README.zh.md README.ko.md AGENTS.md AGENTS.en.md AGENTS.zh.md AGENTS.ko.md; do
  [ -s "$DIR/$f" ] && n=$((n+1))
done
[ "$n" -eq 8 ] && chk "README/AGENTS 4言語 (8ファイル)" 0 || chk "README/AGENTS 4言語 ($n/8)" 1

# 2. zh/ko にかな（日本語）が混ざっていない
kana=0
for f in README.zh.md README.ko.md AGENTS.zh.md AGENTS.ko.md; do
  kana=$((kana + $(grep -c '[ぁ-んァ-ン]' "$DIR/$f" 2>/dev/null || true)))
done
[ "$kana" -eq 0 ] && chk "zh/ko にかな0" 0 || chk "zh/ko にかな ($kana 行)" 1

# 3. 秘密・ローカルパスの混入（JSONも含む）
bad=$(find "$DIR" -name "*.json" -not -path "*/tests/*" -print0 2>/dev/null \
  | xargs -0 grep -lE "sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|/Users/|/home/" 2>/dev/null | wc -l | tr -d ' ')
[ "$bad" = "0" ] && chk "JSONに秘密・ローカルパスなし" 0 || chk "JSONに秘密・ローカルパスなし ($bad)" 1

# 4. 外部URL（許可リスト以外）
bad=$(grep -rhoE "https?://[^\"' )]+" "$DIR" --include="*.py" 2>/dev/null \
  | grep -vE "github\.com|githubusercontent\.com|huggingface\.co|127\.0\.0\.1|publish\.twitter\.com|example\.com" \
  | wc -l | tr -d ' ')
[ "$bad" = "0" ] && chk "外部URLなし" 0 || chk "外部URLなし ($bad)" 1

# 5. LICENSE
[ -s "$DIR/LICENSE" ] && grep -q "MIT" "$DIR/LICENSE" && chk "MIT LICENSE" 0 || chk "MIT LICENSE" 1

echo "----"
echo "OK=$ok NG=$ng"
[ "$ng" -eq 0 ] && exit 0 || exit 1
