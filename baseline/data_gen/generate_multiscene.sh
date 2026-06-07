#!/bin/bash
# ============================================================================
# 多场景数据生成运行脚本
# ============================================================================
# 
# 使用方法:
#   bash generate_multiscene.sh        # 使用GPU 0
#   bash generate_multiscene.sh 1      # 使用GPU 1
#   bash generate_multiscene.sh cpu    # 禁用GPU
#
# 后台运行:
#   nohup bash generate_multiscene.sh > multiscene_gen.log 2>&1 &
#
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 激活conda环境
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate deepmimo

# GPU参数
GPU_ARG=""
if [ "$1" = "cpu" ]; then
    GPU_ARG="--no_gpu"
    echo "使用CPU模式"
elif [ -n "$1" ]; then
    GPU_ARG="--gpu $1"
    echo "使用GPU $1"
else
    GPU_ARG="--gpu 0"
    echo "使用GPU 0（默认）"
fi

# 输出目录
OUTPUT_DIR="../data/multiclass"

echo "=============================================="
echo "DeepMIMO 多场景数据生成"
echo "=============================================="
echo "输出目录: ${OUTPUT_DIR}"
echo "场景目录: ${SCRIPT_DIR}/Raytracing_scenarios"
echo ""

# 运行生成脚本
python generate_multiscene_data.py \
    --output_dir "${OUTPUT_DIR}" \
    --scenario_dir "${SCRIPT_DIR}/Raytracing_scenarios" \
    ${GPU_ARG}

echo ""
echo "✓ 数据生成完成!"
echo "输出目录: ${OUTPUT_DIR}"
