#!/bin/bash
#
# OTFS基线模型评估运行脚本
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo ""
echo "========================================"
echo "  OTFS基线模型评估"
echo "========================================"
echo ""

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 默认参数
DATA_DIR="../data/multiclass"
OUTPUT_DIR="../data/results_baseline"
NUM_SAMPLES=3000
DEVICE="cuda"
GPU_ID=0
TEST_SPLIT="test_seen"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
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
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --gpu_id)
            GPU_ID="$2"
            shift 2
            ;;
        --test_split)
            TEST_SPLIT="$2"
            shift 2
            ;;
        -h|--help)
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --data_dir DIR      数据目录 (默认: ../data/multiclass)"
            echo "  --output_dir DIR    输出目录 (默认: ./results)"
            echo "  --num_samples N     评估样本数 (默认: 3000)"
            echo "  --device DEVICE     计算设备 cuda/cpu (默认: cuda)"
            echo "  --gpu_id ID         GPU编号 (默认: 0)"
            echo "  --test_split SPLIT  测试集类型: test_seen/test_unseen (默认: test_seen)"
            echo "  -h, --help          显示帮助"
            exit 0
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

echo "配置:"
echo "  数据目录:   $DATA_DIR"
echo "  输出目录:   $OUTPUT_DIR"
echo "  评估样本数: $NUM_SAMPLES"
echo "  设备:       $DEVICE"
echo "  GPU ID:     $GPU_ID"
echo "  测试集:     $TEST_SPLIT"
echo ""

# 检查数据文件（预划分目录结构）
echo "检查数据文件..."
if [ ! -f "$DATA_DIR/metadata.json" ]; then
    echo -e "${RED}错误: 找不到 $DATA_DIR/metadata.json${NC}"
    exit 1
fi
echo -e "${GREEN}  ✓ metadata.json${NC}"

if [ ! -d "$DATA_DIR/$TEST_SPLIT" ]; then
    echo -e "${RED}错误: 找不到测试集目录 $DATA_DIR/$TEST_SPLIT${NC}"
    exit 1
fi
echo -e "${GREEN}  ✓ $TEST_SPLIT/ 目录存在${NC}"

if [ -f "$DATA_DIR/$TEST_SPLIT/channels_clean.npy" ]; then
    echo -e "${GREEN}  ✓ $TEST_SPLIT/channels_clean.npy${NC}"
else
    echo -e "${RED}错误: 找不到 $DATA_DIR/$TEST_SPLIT/channels_clean.npy${NC}"
    exit 1
fi

# 检查Python环境
echo ""
echo "检查Python环境..."
if command -v conda &> /dev/null; then
    # 尝试激活conda环境
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if conda env list | grep -q "otfs-diffusion"; then
        conda activate otfs-diffusion
        echo -e "${GREEN}  ✓ 已激活 otfs-diffusion 环境${NC}"
    fi
fi

python -c "import torch; print(f'  PyTorch: {torch.__version__}')"
python -c "import torch; print(f'  CUDA可用: {torch.cuda.is_available()}')"
if [ "$DEVICE" = "cuda" ]; then
    python -c "import torch; print(f'  GPU: {torch.cuda.get_device_name($GPU_ID)}')" 2>/dev/null || true
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 运行评估
echo ""
echo "========================================"
echo "  开始评估"
echo "========================================"
echo ""

python evaluate_baselines.py \
    --data_dir "$DATA_DIR" \
    --test_split "$TEST_SPLIT" \
    --num_samples "$NUM_SAMPLES" \
    --output_dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --gpu_id "$GPU_ID"

echo ""
echo "========================================"
echo -e "${GREEN}  ✓ 评估完成！${NC}"
echo "========================================"
echo ""
echo "结果文件:"
echo "  - $OUTPUT_DIR/baseline_results.json (总体结果)"
echo "  - $OUTPUT_DIR/LS/results.json (LS模型结果)"
echo "  - $OUTPUT_DIR/MMSE/results.json (MMSE模型结果)"
echo "  - $OUTPUT_DIR/LS/*.png (LS可视化图表)"
echo "  - $OUTPUT_DIR/MMSE/*.png (MMSE可视化图表)"
echo ""
