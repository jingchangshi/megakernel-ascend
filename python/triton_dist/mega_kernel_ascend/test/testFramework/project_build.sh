#!/usr/bin/env bash
# project_build.sh
# 在 cron_runner.py sync PR 代码之后执行,配置编译环境 + 构建 megakernel + 安装 Triton
#
# 用法: bash project_build.sh [build_flag]
#   build_flag=1: 执行 megakernel 构建 (Debug)
#   build_flag=0: 跳过构建 (默认)
#
# 本脚本由 run_tests.py 的 Phase 0 自动调用 (通过 prepare_env.sh)

set -Eeuo pipefail

# ============================================================
# 配置 (按目标平台实际路径修改)
# ============================================================

MEGA_DIR="${HOME}/testFramework/megakernel-mega_rebuild"
TD_DIR="${HOME}/testFramework/Triton-distributed-ascend"
ENV_SCRIPT_DIR="${HOME}/env_script"
TRITON_CACHE_DIR="${HOME}/testFramework/.triton_cache"

TD_SRC="${HOME}/third-party/TD"
MK_SRC="${HOME}/third-party/MK"

# Python
export PYTHON_HOME="${HOME}/.local/python3.11"
export PYTHON="${PYTHON_HOME}/bin/python3.11"
export PATH="${PYTHON_HOME}/bin:${PATH}"
export PYTHONNOUSERSITE=1

# CANN
export CANN_ROOT="${HOME}/cann-9.1.0-beta1"
export CANN_ENV="${CANN_ROOT}/ascend-toolkit/set_env.sh"

# LLVM / MLIR
export LLVM_INSTALL_PREFIX="${HOME}/tools/LLVM-f6ded0b-Ascend"
export LLVM_SYSPATH="${LLVM_INSTALL_PREFIX}"
export LLVM_DIR="${LLVM_INSTALL_PREFIX}/lib/cmake/llvm"
export MLIR_DIR="${LLVM_INSTALL_PREFIX}/lib/cmake/mlir"
export CMAKE_PREFIX_PATH="${LLVM_INSTALL_PREFIX}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"
export PATH="${LLVM_INSTALL_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${LLVM_INSTALL_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Triton build flags
export TRITON_BUILD_WITH_CLANG_LLD=ON
export TRITON_BUILD_PROTON=OFF
export TRITON_BUILD_LITTLE_KERNEL=ON
export TRITON_USE_ASCEND=ON
export TRITON_BUILD_DISTRIBUTED=ON
export TRITON_ALWAYS_COMPILE=1
export TRITON_DEBUG=1
export TRITON_OFFLINE_BUILD=1
export MAX_JOBS="${MAX_JOBS:-2}"
export BLADE_TILING_DISPATCH_READY=1
# bishengIR-tool
export PATH="${HOME}/tools/bishengIRTool/AscendNPU-IR/build/bin:${PATH}"

# Dedicated cache dir (避免与其他用户冲突)
rm -rf "$TRITON_CACHE_DIR"
export TRITON_CACHE_DIR
mkdir -p "$TRITON_CACHE_DIR"

BUILD_FLAG="${1:-0}"


log() {
    echo
    echo "============================================================"
    echo "[project_build] $*"
    echo "============================================================"
}

# ============================================================
# 1. source CANN 环境
# ============================================================
log "加载 CANN 环境"

[[ -f "$CANN_ENV" ]] || { echo "[ERROR] CANN set_env.sh 不存在: $CANN_ENV"; }

exec 3>&1
exec 4>&2
set +u
source "$CANN_ENV" 2>/dev/null || true
set -u
exec 1>&3
exec 2>&4
exec 3>&-
exec 4>&-

echo "[OK] CANN loaded"

# ============================================================
# 2. 导出环境到 /tmp/megakernel_env.sh (在构建之前!)
#    这样即使构建失败, test.sh 也能 source 到基本环境
# ============================================================
log "导出基础环境到 /tmp/megakernel_env.sh"

ENV_FILE="/tmp/megakernel_env.sh"
export -p > "$ENV_FILE"
echo "export PATH=\"${PATH}\"" >> "$ENV_FILE"
echo "export LD_LIBRARY_PATH=\"${LD_LIBRARY_PATH:-}\"" >> "$ENV_FILE"
echo "export PYTHONPATH=\"${PYTHONPATH:-}\"" >> "$ENV_FILE"
echo "export PYTHON=\"${PYTHON}\"" >> "$ENV_FILE"
echo "export TRITON_CACHE_DIR=\"${TRITON_CACHE_DIR}\"" >> "$ENV_FILE"
echo "export PYTHONNOUSERSITE=1" >> "$ENV_FILE"
echo "export TRITON_ALWAYS_COMPILE=1" >> "$ENV_FILE"
echo "export TRITON_DEBUG=1" >> "$ENV_FILE"

echo "[OK] Base environment exported to $ENV_FILE"

# ============================================================
# 3. 构建 megakernel (可选, 即使失败也不影响已有环境)
# ============================================================
if [[ "$BUILD_FLAG" -eq 1 ]]; then
    log "构建 megakernel (Debug)"

    if [[ -d "$MEGA_DIR" ]]; then
        cd "$MEGA_DIR"

        # 创建软链接
        [[ -d "$ENV_SCRIPT_DIR" ]] && {
            ln -sfn "${ENV_SCRIPT_DIR}/prepare.sh" "${TD_DIR}/prepare.sh" 2>/dev/null || true
            ln -sfn "${ENV_SCRIPT_DIR}/test.sh" "${TD_DIR}/test.sh" 2>/dev/null || true
        }

        # 修复 prepare.sh 的换行符问题
        if [[ -f "${TD_DIR}/prepare.sh" ]]; then
            sed -i 's/\r$//' "${TD_DIR}/prepare.sh" 2>/dev/null || true
        fi

        if [[ -f "./A5_prepare.sh" ]]; then
            # 尝试 source A5_prepare.sh (可能失败, 不影响)
            set +u
            source ./A5_prepare.sh 2>/dev/null || echo "[WARN] A5_prepare.sh failed, continuing..."
            set -u

            bash build.sh -c -p A5 -t Debug 2>/dev/null || echo "[WARN] build.sh failed, continuing..."
            bash install.sh 2>/dev/null || true
        fi

        cd "$TD_DIR"

        # 重新导出环境 (可能包含 A5_prepare.sh 设置的新变量)
        export -p > "$ENV_FILE"
        echo "export PATH=\"${PATH}\"" >> "$ENV_FILE"
        echo "export LD_LIBRARY_PATH=\"${LD_LIBRARY_PATH:-}\"" >> "$ENV_FILE"
        echo "export PYTHONPATH=\"${PYTHONPATH:-}\"" >> "$ENV_FILE"
        echo "export PYTHON=\"${PYTHON}\"" >> "$ENV_FILE"
        echo "export TRITON_CACHE_DIR=\"${TRITON_CACHE_DIR}\"" >> "$ENV_FILE"
        echo "export PYTHONNOUSERSITE=1" >> "$ENV_FILE"
        echo "export TRITON_ALWAYS_COMPILE=1" >> "$ENV_FILE"
        echo "export TRITON_DEBUG=1" >> "$ENV_FILE"
        [[ -n "${MEGA_KERNEL_HOME:-}" ]] && echo "export MEGA_KERNEL_HOME=\"${MEGA_KERNEL_HOME}\"" >> "$ENV_FILE"
        [[ -n "${MEGA_KERNEL_DIR:-}" ]] && echo "export MEGA_KERNEL_DIR=\"${MEGA_KERNEL_DIR}\"" >> "$ENV_FILE"

        echo "[OK] megakernel build done (or skipped on error)"
    else
        echo "[WARN] megakernel 目录不存在: $MEGA_DIR, skipping build"
    fi
else
    log "跳过 megakernel 构建 (BUILD_FLAG=0)"
fi

# 重新导出最终环境
export -p > "$ENV_FILE"
echo "export PATH=\"${PATH}\"" >> "$ENV_FILE"
echo "export LD_LIBRARY_PATH=\"${LD_LIBRARY_PATH:-}\"" >> "$ENV_FILE"
echo "export PYTHONPATH=\"${PYTHONPATH:-}\"" >> "$ENV_FILE"
echo "export PYTHON=\"${PYTHON}\"" >> "$ENV_FILE"
echo "export TRITON_CACHE_DIR=\"${TRITON_CACHE_DIR}\"" >> "$ENV_FILE"
echo "export PYTHONNOUSERSITE=1" >> "$ENV_FILE"
echo "export TRITON_ALWAYS_COMPILE=1" >> "$ENV_FILE"
echo "export TRITON_DEBUG=1" >> "$ENV_FILE"
[[ -n "${MEGA_KERNEL_HOME:-}" ]] && echo "export MEGA_KERNEL_HOME=\"${MEGA_KERNEL_HOME}\"" >> "$ENV_FILE"

# ============================================================
# 加载原版 test.sh 确保所有 CANN 和 torch_npu 依赖完整
# ============================================================
if [[ -f "${ENV_SCRIPT_DIR}/test.sh" ]]; then
    set +u
    source "${ENV_SCRIPT_DIR}/test.sh" 2>/dev/null || true
    set -u
    # 重新写入合并后的完整环境
    export -p > "$ENV_FILE"
    echo "export PATH=\"${PATH}\"" >> "$ENV_FILE"
    echo "export LD_LIBRARY_PATH=\"${LD_LIBRARY_PATH:-}\"" >> "$ENV_FILE"
    echo "export PYTHONPATH=\"${PYTHONPATH:-}\"" >> "$ENV_FILE"
    echo "export PYTHON=\"${PYTHON}\"" >> "$ENV_FILE"
fi

echo "[OK] Environment exported to $ENV_FILE"
echo
echo "============================================================"
echo " Environment Ready!"
echo "============================================================"

exit 0
