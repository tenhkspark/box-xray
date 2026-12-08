#!/usr/bin/env bash
# テストの入口。拒否テスト・芯のテスト・i18nの完全性をまとめ、最後に "N/N" を出す。
set -uo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)

run_count() {  # $1=script  $2=数え方(refusals|ran)
  local out rc
  out=$(python3 "$DIR/$1" 2>&1); rc=$?
  if [ "$2" = "refusals" ]; then
    echo "$out" | grep -E "^[0-9]+/[0-9]+$" | tail -1 | cut -d/ -f1
  else
    echo "$out" | grep -E "^Ran [0-9]+ tests?" | grep -oE "[0-9]+" | head -1
  fi
  return $rc
}

out1=$(python3 "$DIR/test_refusals.py" 2>&1); rc1=$?
n1=$(echo "$out1" | grep -E "^[0-9]+/[0-9]+$" | tail -1 | cut -d/ -f1); [ -z "${n1:-}" ] && n1=0

out2=$(python3 "$DIR/test_boxxray.py" 2>&1); rc2=$?
n2=$(echo "$out2" | grep -E "^Ran [0-9]+ tests?" | grep -oE "[0-9]+" | head -1); [ -z "${n2:-}" ] && n2=0

out3=$(python3 "$DIR/test_i18n_complete.py" 2>&1); rc3=$?
n3=$(echo "$out3" | grep -E "^Ran [0-9]+ tests?" | grep -oE "[0-9]+" | head -1); [ -z "${n3:-}" ] && n3=0

[ "$rc1" -ne 0 ] && echo "$out1"
[ "$rc2" -ne 0 ] && echo "$out2"
[ "$rc3" -ne 0 ] && echo "$out3"

total=$((n1 + n2 + n3))
if [ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] && [ "$rc3" -eq 0 ]; then
  echo "${total}/${total}"
  echo "RESULT: ${total}/${total}"
  exit 0
else
  echo "RESULT: FAILED"
  exit 1
fi