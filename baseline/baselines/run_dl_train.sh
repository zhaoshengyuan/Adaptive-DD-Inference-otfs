#!/bin/bash
#
# 深度学习基线模型训练脚本
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 默认参数
MODEL="ChannelNet"
DATA_DIR="../data/multiclass"
TEST_SPLIT="test_seen"
OUTPUT_DIR=""
EPOCHS=100
BATCH_SIZE=64
LR=1e-4
GPU_ID=0
NUM_WORKERS=4
N_RESBLOCKS=8
N_FEATS=64
DNCNN_DEPTH=17

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --data_dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --test_split)
            TEST_SPLIT="$2"
            shift 2
            ;;
        --num_workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        --gpu_id)
            GPU_ID="$2"
            shift 2
            ;;
        --n_resblocks)
            N_RESBLOCKS="$2"
            shift 2
            ;;
        --n_feats)
            N_FEATS="$2"
            shift 2
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

echo ""
echo "========================================"
echo "  深度学习基线模型训练"
echo "========================================"
echo ""
echo "配置:"
echo "  模型:       $MODEL"
echo "  数据目录:   $DATA_DIR"
echo "  测试集:     $TEST_SPLIT"
echo "  输出目录:   $OUTPUT_DIR"
echo "  Epochs:     $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  学习率:     $LR"
echo "  GPU ID:     $GPU_ID"
echo "  Num Workers: $NUM_WORKERS"
echo ""

# 检查数据文件
echo "检查数据文件..."
if [ ! -d "$DATA_DIR/train" ]; then
    echo -e "${RED}错误: 未找到训练数据目录 $DATA_DIR/train${NC}"
    exit 1
fi
if [ ! -f "$DATA_DIR/train/channels_clean.npy" ]; then
    echo -e "${RED}错误: 未找到 $DATA_DIR/train/channels_clean.npy${NC}"
    exit 1
fi
echo -e "  ${GREEN}✓${NC} 数据文件存在"

# 检查Python环境
echo ""
echo "检查Python环境..."

# 尝试激活conda环境
if command -v conda &> /dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    
    # 优先使用otfs-diffusion环境
    if conda env list | grep -q "otfs-diffusion"; then
        conda activate otfs-diffusion
        echo -e "  ${GREEN}✓${NC} 已激活 otfs-diffusion 环境"
    elif conda env list | grep -q "otfs-baseline"; then
        conda activate otfs-baseline
        echo -e "  ${GREEN}✓${NC} 已激活 otfs-baseline 环境"
    fi
fi

# 验证PyTorch
python -c "import torch; print(f'  PyTorch: {torch.__version__}')"
python -c "import torch; print(f'  CUDA可用: {torch.cuda.is_available()}')"

echo ""
echo "========================================"
echo "  开始训练 $MODEL"
echo "========================================"
echo ""

# 构建命令
CMD="python dl_models/train.py \
    --model $MODEL \
    --data_dir $DATA_DIR \
    --test_split $TEST_SPLIT \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --gpu_id $GPU_ID \
    --num_workers $NUM_WORKERS \
    --n_resblocks $N_RESBLOCKS \
    --n_feats $N_FEATS \
    --dncnn_depth $DNCNN_DEPTH"

if [ -n "$OUTPUT_DIR" ]; then
    CMD="$CMD --output_dir $OUTPUT_DIR"
fi

# 执行训练
eval $CMD

echo ""
echo "========================================"
echo -e "  ${GREEN}✓${NC} 训练完成!"
echo "========================================"
