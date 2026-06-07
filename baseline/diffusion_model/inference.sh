#!/bin/bash
# ============================================================================
# OTFS扩散模型推理脚本
# 使用GPU 1 (第二块GPU)
# ============================================================================

echo "========================================================================"
echo "OTFS扩散模型推理"
echo "========================================================================"

# 检查环境
ENV_NAME="otfs-diffusion"

# 激活conda环境
echo "激活环境: ${ENV_NAME}"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ${ENV_NAME}

if [ $? -ne 0 ]; then
    echo "❌ 环境激活失败"
    echo "请先运行: conda activate ${ENV_NAME}"
    exit 1
fi

echo "✓ 环境已激活"

# 检查PyTorch和CUDA
echo ""
echo "========================================================================"
echo "环境检查"
echo "========================================================================"
python -c "
import torch
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA版本: {torch.version.cuda}')
print(f'CUDA可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU数量: {torch.cuda.device_count()}')
    print(f'当前GPU: {torch.cuda.current_device()}')
    if torch.cuda.device_count() > 1:
        print(f'使用GPU 1: {torch.cuda.get_device_name(1)}')
"

if [ $? -ne 0 ]; then
    echo "❌ PyTorch环境检查失败"
    exit 1
fi

# 检查模型文件
MODEL_PATH="../data/models/best_model.pth"

# 如果指定了模型路径参数，使用参数
if [ ! -z "$1" ]; then
    MODEL_PATH=$1
fi

if [ ! -f "${MODEL_PATH}" ]; then
    echo ""
    echo "❌ 模型文件不存在: ${MODEL_PATH}"
    echo ""
    echo "用法:"
    echo "  ./inference.sh                    # 使用默认模型"
    echo "  ./inference.sh <model_path>       # 使用指定模型"
    echo ""
    echo "可用模型:"
    ls -lh ../data/models/*.pth 2>/dev/null
    exit 1
fi

echo ""
echo "✓ 使用模型: ${MODEL_PATH}"

# 检查数据目录
DATA_DIR="../data/multiclass"
if [ ! -d "${DATA_DIR}" ]; then
    echo ""
    echo "❌ 数据目录不存在: ${DATA_DIR}"
    exit 1
fi

echo "✓ 数据目录: ${DATA_DIR}"

# 获取测试集类型参数（默认test_seen）
# 可选: test_seen（已见场景）或 test_unseen（未见场景）
TEST_SPLIT=${TEST_SPLIT:-test_seen}
echo "✓ 测试集类型: ${TEST_SPLIT}"

# 检查测试集目录是否存在
if [ ! -d "${DATA_DIR}/${TEST_SPLIT}" ]; then
    echo ""
    echo "❌ 测试集目录不存在: ${DATA_DIR}/${TEST_SPLIT}"
    echo "可用测试集: test_seen, test_unseen"
    exit 1
fi

# 创建结果目录
RESULTS_DIR="../data/results"
mkdir -p ${RESULTS_DIR}

echo "✓ 结果目录: ${RESULTS_DIR}"

# 开始推理
echo ""
echo "========================================================================"
echo "开始推理（测试集: ${TEST_SPLIT}）"
echo "========================================================================"
echo ""

# 使用CUDA_VISIBLE_DEVICES设置可见GPU
export CUDA_VISIBLE_DEVICES=0,1

# 运行推理脚本
python inference.py --checkpoint ${MODEL_PATH} --test_split ${TEST_SPLIT}

# 检查推理是否成功
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "✓ 推理完成"
    echo "========================================================================"
    echo "结果保存在: ${RESULTS_DIR}"
    echo ""
    echo "查看结果:"
    echo "  ls ${RESULTS_DIR}/"
    echo ""
else
    echo ""
    echo "========================================================================"
    echo "❌ 推理失败"
    echo "========================================================================"
    exit 1
fi
