#!/bin/bash
# DeepMIMO环境安装脚本
# ====================

echo "========================================"
echo "DeepMIMO 环境安装"
echo "========================================"

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# 检测CUDA版本
detect_cuda_version() {
    if command -v nvcc &> /dev/null; then
        CUDA_VERSION=$(nvcc --version | grep "release" | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
        echo "检测到CUDA版本: $CUDA_VERSION"
    elif [ -f /usr/local/cuda/version.txt ]; then
        CUDA_VERSION=$(cat /usr/local/cuda/version.txt | sed -n 's/.*CUDA Version \([0-9]*\.[0-9]*\).*/\1/p')
        echo "检测到CUDA版本: $CUDA_VERSION"
    else
        CUDA_VERSION=""
        echo "未检测到CUDA"
    fi
}

# 创建conda环境
create_conda_env() {
    ENV_NAME="deepmimo"
    
    if conda env list | grep -q "^${ENV_NAME} "; then
        echo "环境 $ENV_NAME 已存在，跳过创建"
    else
        echo "创建conda环境: $ENV_NAME"
        conda create -n $ENV_NAME python=3.10 -y
    fi
    
    echo "激活环境..."
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate $ENV_NAME
}

# 安装依赖
install_dependencies() {
    echo ""
    echo "========================================"
    echo "安装基础依赖..."
    echo "========================================"
    
    pip install --upgrade pip
    pip install numpy scipy h5py tqdm matplotlib seaborn
    
    echo ""
    echo "========================================"
    echo "安装DeepMIMO..."
    echo "========================================"
    pip install DeepMIMO
    
    echo ""
    echo "========================================"
    echo "安装PyTorch (GPU版本)..."
    echo "========================================"
    
    detect_cuda_version
    
    if [ -n "$CUDA_VERSION" ]; then
        CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d'.' -f1)
        
        if [ "$CUDA_MAJOR" -ge "13" ]; then
            echo "安装PyTorch for CUDA 13.x"
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
        elif [ "$CUDA_MAJOR" -ge "12" ]; then
            echo "安装PyTorch for CUDA 12.x"
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
        elif [ "$CUDA_MAJOR" -ge "11" ]; then
            echo "安装PyTorch for CUDA 11.x"
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        else
            echo "CUDA版本过低，安装CPU版本"
            pip install torch torchvision torchaudio
        fi
    else
        echo "安装CPU版本PyTorch"
        pip install torch torchvision torchaudio
    fi
    
    # 可选：安装CuPy (更快的GPU FFT)
    # echo ""
    # echo "安装CuPy (可选)..."
    # if [ -n "$CUDA_VERSION" ]; then
    #     CUDA_MAJOR=$(echo $CUDA_VERSION | cut -d'.' -f1)
    #     pip install cupy-cuda${CUDA_MAJOR}x
    # fi
}

# 验证安装
verify_installation() {
    echo ""
    echo "========================================"
    echo "验证安装..."
    echo "========================================"
    
    python3 << 'EOF'
import sys

print("检查依赖...")

# NumPy
try:
    import numpy as np
    print(f"  ✓ NumPy {np.__version__}")
except ImportError:
    print("  ✗ NumPy 未安装")
    sys.exit(1)

# PyTorch
try:
    import torch
    print(f"  ✓ PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"    CUDA: {torch.version.cuda}")
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("    (CPU模式)")
except ImportError:
    print("  ✗ PyTorch 未安装")

# DeepMIMO
try:
    import DeepMIMO
    print(f"  ✓ DeepMIMO 已安装")
except ImportError:
    print("  ✗ DeepMIMO 未安装 (可选)")

# SciPy
try:
    import scipy
    print(f"  ✓ SciPy {scipy.__version__}")
except ImportError:
    print("  ✗ SciPy 未安装")

print("\n安装验证完成!")
EOF
}

# 主流程
main() {
    echo "选择安装方式:"
    echo "  1. 使用conda创建新环境 (推荐)"
    echo "  2. 在当前环境安装依赖"
    echo "  3. 仅验证安装"
    echo ""
    read -p "请选择 [1/2/3]: " choice
    
    case $choice in
        1)
            create_conda_env
            install_dependencies
            verify_installation
            echo ""
            echo "========================================"
            echo "安装完成!"
            echo "使用方式: conda activate deepmimo"
            echo "========================================"
            ;;
        2)
            install_dependencies
            verify_installation
            ;;
        3)
            verify_installation
            ;;
        *)
            echo "无效选择"
            exit 1
            ;;
    esac
}

# 如果带参数运行
if [ "$1" == "--auto" ]; then
    install_dependencies
    verify_installation
else
    main
fi
