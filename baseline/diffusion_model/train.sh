#!/bin/bash
# ============================================================================
# OTFS扩散模型训练脚本
# 支持通过GPU_ID环境变量指定GPU
# 用法: GPU_ID=0 ./train.sh  或  GPU_ID=1 ./train.sh
# ============================================================================

# 获取GPU_ID，默认为1（第二块GPU）
GPU_ID=${GPU_ID:-1}

echo "========================================================================"
echo "OTFS扩散模型训练"
echo "========================================================================"
echo "使用GPU: ${GPU_ID}"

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
    print(f'GPU 0: {torch.cuda.get_device_name(0)}')
    if torch.cuda.device_count() > 1:
        print(f'GPU 1: {torch.cuda.get_device_name(1)}')
"

if [ $? -ne 0 ]; then
    echo "❌ PyTorch环境检查失败"
    exit 1
fi

# 检查数据目录
DATA_DIR="../data/multiclass"
if [ ! -d "${DATA_DIR}" ]; then
    echo ""
    echo "❌ 数据目录不存在: ${DATA_DIR}"
    echo "请先生成数据"
    exit 1
fi

echo ""
echo "✓ 数据目录存在: ${DATA_DIR}"

# 创建输出目录
OUTPUT_DIR="../data/models"
LOG_DIR="../data/logs"

mkdir -p ${OUTPUT_DIR}
mkdir -p ${LOG_DIR}

echo "✓ 输出目录: ${OUTPUT_DIR}"
echo "✓ 日志目录: ${LOG_DIR}"

# 开始训练
echo ""
echo "========================================================================"
echo "开始训练（使用GPU ${GPU_ID}）"
echo "========================================================================"
echo ""

# 使用CUDA_VISIBLE_DEVICES设置可见GPU
# 只让程序看到指定的GPU，这样cuda:0就是指定的GPU
export CUDA_VISIBLE_DEVICES=${GPU_ID}

# 运行训练脚本（传入GPU参数，但由于CUDA_VISIBLE_DEVICES=GPU_ID，代码中使用cuda:0即可）
python train.py --gpu 0

# 检查训练是否成功
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "✓ 训练完成"
    echo "========================================================================"
    echo "模型保存在: ${OUTPUT_DIR}"
    echo "日志保存在: ${LOG_DIR}"
    echo ""
    echo "查看训练日志:"
    echo "  tensorboard --logdir=${LOG_DIR}"
    echo ""
else
    echo ""
    echo "========================================================================"
    echo "❌ 训练失败"
    echo "========================================================================"
    exit 1
fi
