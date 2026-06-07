#!/bin/bash
# ============================================================================
# OTFS扩散模型环境自动配置脚本
# 环境名称: otfs-diffusion
# Python版本: 3.10
# CUDA版本: 13.0
# ============================================================================

echo "========================================================================"
echo "OTFS扩散模型环境配置"
echo "环境: otfs-diffusion | Python: 3.10 | CUDA: 13.0"
echo "========================================================================"

# 检查conda是否存在
if ! command -v conda &> /dev/null; then
    echo "❌ 错误: 未找到conda"
    echo "请先安装Anaconda或Miniconda"
    exit 1
fi

# 环境名称
ENV_NAME="otfs-diffusion"
PYTHON_VERSION="3.10"

# 检查环境是否已存在
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "⚠️  环境 ${ENV_NAME} 已存在"
    read -p "是否删除并重建？(y/n): " answer
    if [ "$answer" = "y" ] || [ "$answer" = "Y" ]; then
        echo "删除旧环境..."
        conda env remove -n ${ENV_NAME} -y
    else
        echo "使用现有环境"
        conda activate ${ENV_NAME}
        exit 0
    fi
fi

echo ""
echo "========================================================================"
echo "步骤1: 创建conda环境 (Python ${PYTHON_VERSION})"
echo "========================================================================"
conda create -n ${ENV_NAME} python=${PYTHON_VERSION} -y

if [ $? -ne 0 ]; then
    echo "❌ 创建环境失败"
    exit 1
fi

echo "✓ conda环境创建成功: ${ENV_NAME}"

echo ""
echo "========================================================================"
echo "步骤2: 激活环境"
echo "========================================================================"
source $(conda info --base)/etc/profile.d/conda.sh
conda activate ${ENV_NAME}

if [ $? -ne 0 ]; then
    echo "❌ 激活环境失败"
    exit 1
fi

echo "✓ 环境已激活: ${ENV_NAME}"

echo ""
echo "========================================================================"
echo "步骤3: 安装PyTorch (CUDA 13.0)"
echo "========================================================================"

# 检测CUDA版本
if command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1)
    echo "检测到CUDA版本: ${CUDA_VERSION}.x"
    
    # 为CUDA 13.0安装cu130版本
    if [ "$CUDA_VERSION" = "13" ]; then
        echo "安装PyTorch (CUDA 13.0 cu130版本)..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
    elif [ "$CUDA_VERSION" = "12" ]; then
        echo "安装PyTorch (CUDA 12.x)..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    elif [ "$CUDA_VERSION" = "11" ]; then
        echo "安装PyTorch (CUDA 11.8)..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    else
        echo "⚠️  未识别的CUDA版本，安装CUDA 13.0版本"
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
    fi
else
    echo "⚠️  未检测到CUDA，安装CPU版本"
    pip install torch torchvision torchaudio
fi

if [ $? -ne 0 ]; then
    echo "❌ PyTorch安装失败"
    exit 1
fi

echo "✓ PyTorch安装成功"

echo ""
echo "========================================================================"
echo "步骤4: 安装其他依赖"
echo "========================================================================"
pip install -r requirements.txt

if [ $? -ne 0 ]; then
    echo "❌ 依赖安装失败"
    exit 1
fi

echo "✓ 所有依赖安装成功"

echo ""
echo "========================================================================"
echo "步骤5: 验证安装"
echo "========================================================================"

# 验证PyTorch
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
python -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"
if [ $? -eq 0 ]; then
    echo "✓ PyTorch验证成功"
else
    echo "❌ PyTorch验证失败"
    exit 1
fi

# 验证其他关键库
python -c "import numpy; import matplotlib; import diffusers; import tensorboard" 
if [ $? -eq 0 ]; then
    echo "✓ 其他库验证成功"
else
    echo "❌ 库验证失败"
    exit 1
fi

echo ""
echo "========================================================================"
echo "✓✓✓ 环境配置完成！"
echo "========================================================================"
echo ""
echo "环境信息:"
echo "  环境名称: ${ENV_NAME}"
echo "  Python: $(python --version)"
echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "  CUDA可用: $(python -c 'import torch; print(torch.cuda.is_available())')"
if python -c 'import torch; torch.cuda.is_available()' 2>/dev/null; then
    echo "  GPU设备: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
fi
echo ""
echo "激活环境命令:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "下一步:"
echo "  1. 测试模块: python test_modules.py"
echo "  2. 开始训练: python train.py"
echo "  3. 启动监控: tensorboard --logdir ../data/logs"
echo ""
