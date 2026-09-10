#!/bin/bash
# test.sh
#
# 不再做环境初始化,只 source prepare_env.sh 导出的环境文件
#
# 用法: bash test.sh -p <test_file> [extra_args...]

ENV_FILE="/tmp/megakernel_env.sh"
if [ -f "$ENV_FILE" ]; then
    source "$ENV_FILE"
else
    echo "[test.sh] ERROR: $ENV_FILE not found. Run prepare_env.sh first."
    exit 1
fi

TEST_FILE=""
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p) TEST_FILE="$2"; shift 2 ;;
        *)  EXTRA_ARGS+=("$1"); shift ;;
    esac
done

[[ -z "$TEST_FILE" ]] && { echo "[test.sh] ERROR: -p <test_file> required"; exit 2; }
[[ ! -f "$TEST_FILE" ]] && { echo "[test.sh] ERROR: not found: $TEST_FILE"; exit 2; }

exec "$PYTHON" "$TEST_FILE" "${EXTRA_ARGS[@]}"