#!/bin/bash
#
# 深度学习基线模型评估脚本
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 默认参数
MODEL="ChannelNet"
CHECKPOINT=""
DATA_DIR="../data/multiclass"
OUTPUT_DIR=""
NUM_SAMPLES=""
BATCH_SIZE=64
GPU_ID=0

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --data_dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --num_samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --gpu_id)
            GPU_ID="$2"
            shift 2
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

# 检查checkpoint
if [ -z "$CHECKPOINT" ]; then
    echo -e "${RED}错误: 必须指定 --checkpoint 参数${NC}"
    echo "用法: ./run_dl_eval.sh --model ChannelNet --checkpoint path/to/model.pth"
    exit 1
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo -e "${RED}错误: 检查点文件不存在: $CHECKPOINT${NC}"
    exit 1
fi

echo ""
echo "========================================"
echo "  深度学习基线模型评估"
echo "========================================"
echo ""
echo "配置:"
echo "  模型:       $MODEL"
echo "  检查点:     $CHECKPOINT"
echo "  数据目录:   $DATA_DIR"
echo "  输出目录:   $OUTPUT_DIR"
echo "  GPU ID:     $GPU_ID"
echo ""

# 检查Python环境
echo "检查Python环境..."

if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    
    if conda env list | grep -q "otfs-diffusion"; then
        conda activate otfs-diffusion
        echo -e "  ${GREEN}✓${NC} 已激活 otfs-diffusion 环境"
    elif conda env list | grep -q "otfs-baseline"; then
        conda activate otfs-baseline
        echo -e "  ${GREEN}✓${NC} 已激活 otfs-baseline 环境"
    fi
fi

echo ""
echo "========================================"
echo "  开始评估 $MODEL"
echo "========================================"
echo ""

# 构建命令
CMD="python evaluate_dl_baselines.py \
    --model $MODEL \
    --checkpoint $CHECKPOINT \
    --data_dir $DATA_DIR \
    --batch_size $BATCH_SIZE \
    --gpu_id $GPU_ID"

if [ -n "$OUTPUT_DIR" ]; then
    CMD="$CMD --output_dir $OUTPUT_DIR"
fi

if [ -n "$NUM_SAMPLES" ]; then
    CMD="$CMD --num_samples $NUM_SAMPLES"
fi

# 执行评估
eval $CMD

echo ""
echo "========================================"
echo -e "  ${GREEN}✓${NC} 评估完成!"
echo "========================================"
