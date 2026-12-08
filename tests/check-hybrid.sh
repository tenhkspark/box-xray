#!/usr/bin/env bash
# 依頼の検証入口。実体はリポジトリの外（release-model-xray/check-hybrid.sh）にある。
# 理由: 掃引の成果物（sweep100）はリポジトリに含めず、検証だけをここから回すため。
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
exec bash "$ROOT/check-hybrid.sh" "$@"
