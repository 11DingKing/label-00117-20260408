#!/bin/bash
#
# 环境自动化安装脚本
# 一键安装所有依赖并准备运行环境
#
# 使用方法:
#   cd backend && ./scripts/setup.sh
#   或者从项目根目录: ./backend/scripts/setup.sh
#

set -e

# 获取脚本所在目录的绝对路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=============================================="
echo "  多模态大语言模型微调平台 - 环境安装脚本"
echo "=============================================="
echo ""
echo "Backend 根目录: $BACKEND_ROOT"
echo ""

# 切换到 backend 目录
cd "$BACKEND_ROOT"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_status() { echo -e "${GREEN}[✓]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[!]${NC} $1"; }
print_error() { echo -e "${RED}[✗]${NC} $1"; }
print_info() { echo -e "${BLUE}[i]${NC} $1"; }
print_step() { echo ""; echo -e "${GREEN}>>> $1${NC}"; echo "----------------------------------------------"; }

# 检测操作系统
detect_os() {
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        echo "linux"
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        echo "macos"
    else
        echo "unknown"
    fi
}

OS=$(detect_os)
print_info "检测到操作系统: $OS"

# 步骤 1: 检查 Python
print_step "步骤 1/5: 检查 Python 环境"

if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2)
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)
    
    if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 8 ]; then
        print_status "Python $PYTHON_VERSION 已安装"
    else
        print_error "Python 版本过低 ($PYTHON_VERSION)，需要 3.8+"
        exit 1
    fi
else
    print_error "未找到 Python3，请先安装 Python 3.8+"
    exit 1
fi

# 步骤 2: 创建虚拟环境
print_step "步骤 2/5: 创建虚拟环境"

VENV_DIR="$BACKEND_ROOT/venv"

if [ -d "$VENV_DIR" ]; then
    print_warning "虚拟环境已存在: $VENV_DIR"
    read -p "是否重新创建? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm -rf "$VENV_DIR"
        python3 -m venv "$VENV_DIR"
        print_status "虚拟环境已重新创建"
    else
        print_info "使用现有虚拟环境"
    fi
else
    python3 -m venv "$VENV_DIR"
    print_status "虚拟环境已创建: $VENV_DIR"
fi

# 激活虚拟环境
source "$VENV_DIR/bin/activate"
print_status "虚拟环境已激活"

# 步骤 3: 升级 pip 并安装依赖
print_step "步骤 3/5: 安装 Python 依赖"

print_info "升级 pip..."
pip install --upgrade pip -q

# 配置 pip 国内镜像源（阿里云）
print_info "配置 pip 国内镜像源..."
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ 2>/dev/null || true
pip config set global.trusted-host mirrors.aliyun.com 2>/dev/null || true

# 优先使用锁定版本以保证可复现性
REQUIREMENTS_FILE="$BACKEND_ROOT/requirements.lock"
if [ ! -f "$REQUIREMENTS_FILE" ]; then
    REQUIREMENTS_FILE="$BACKEND_ROOT/requirements.txt"
    print_warning "未找到 requirements.lock，使用 requirements.txt（版本可能不固定）"
else
    print_info "使用 requirements.lock（版本锁定，保证可复现性）"
fi

print_info "安装依赖包 (这可能需要几分钟)..."
if [ -f "$REQUIREMENTS_FILE" ]; then
    pip install -r "$REQUIREMENTS_FILE" 2>&1 | while read line; do
        if [[ $line == *"Successfully"* ]]; then
            echo -ne "\r${GREEN}[✓]${NC} $line"
            echo ""
        elif [[ $line == *"Requirement already"* ]]; then
            :  # 静默跳过已安装的包
        elif [[ $line == *"Installing"* ]] || [[ $line == *"Collecting"* ]]; then
            echo -ne "\r${BLUE}[i]${NC} $line                    "
        fi
    done
    echo ""
    print_status "依赖安装完成"
else
    print_error "依赖文件不存在"
    exit 1
fi

# 步骤 4: 检查 GPU 支持
print_step "步骤 4/5: 检查 GPU 支持"

GPU_AVAILABLE=false

python3 << 'EOF'
import sys
try:
    import torch
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"  ✓ CUDA 可用，检测到 {gpu_count} 个 GPU:")
        for i in range(gpu_count):
            name = torch.cuda.get_device_name(i)
            mem = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"    GPU {i}: {name} ({mem:.1f} GB)")
        sys.exit(0)  # GPU 可用
    else:
        print("  ! CUDA 不可用，将使用 CPU 模式")
        print("    注意: CPU 模式下训练会非常慢")
        sys.exit(1)  # GPU 不可用
except ImportError:
    print("  ✗ PyTorch 未安装")
    sys.exit(2)
EOF

GPU_EXIT_CODE=$?
if [ $GPU_EXIT_CODE -eq 0 ]; then
    GPU_AVAILABLE=true
fi

# 安装 GPU 特定依赖
if [ "$GPU_AVAILABLE" = true ] && [ "$OS" = "linux" ]; then
    print_info ""
    print_info "检测到 NVIDIA GPU，是否安装 GPU 加速依赖?"
    print_info "  - bitsandbytes: 4-bit/8-bit 量化支持"
    print_info "  - deepspeed: 分布式训练支持"
    echo ""
    read -p "安装 GPU 依赖? (Y/n): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        GPU_REQUIREMENTS="$BACKEND_ROOT/requirements-gpu.txt"
        if [ -f "$GPU_REQUIREMENTS" ]; then
            print_info "安装 GPU 特定依赖..."
            pip install -r "$GPU_REQUIREMENTS" 2>&1 | grep -E "(Successfully|ERROR)" || true
            print_status "GPU 依赖安装完成"
        else
            print_warning "未找到 requirements-gpu.txt"
        fi
    else
        print_info "跳过 GPU 依赖安装"
    fi
elif [ "$OS" = "macos" ]; then
    print_info ""
    print_info "macOS 环境不支持 CUDA 加速依赖 (bitsandbytes, deepspeed)"
    print_info "可以使用 MPS (Metal Performance Shaders) 进行加速"
fi

# 步骤 5: 创建必要目录
print_step "步骤 5/5: 初始化目录结构"

mkdir -p "$BACKEND_ROOT/logs"
mkdir -p "$BACKEND_ROOT/outputs"
mkdir -p "$BACKEND_ROOT/data/uploads"
mkdir -p "$BACKEND_ROOT/models"

print_status "目录结构已创建"

# 步骤 6: 询问是否下载推荐模型
print_step "步骤 6/6: 下载推荐模型"

echo ""
print_info "┌─────────────────────────────────────────────────────────────┐"
print_info "│  推荐模型: Qwen2-VL-2B-Instruct                             │"
print_info "│                                                             │"
print_info "│  推荐理由:                                                  │"
print_info "│  • 参数量适中 (2B)，适合入门学习和资源受限环境              │"
print_info "│  • 多模态能力出色，支持图像理解、视频理解                   │"
print_info "│  • LoRA 微调 (4-bit 量化) 仅需 8GB 显存                     │"
print_info "│  • 中文支持优秀，适合国内用户                               │"
print_info "│  • 社区活跃，文档完善                                       │"
print_info "└─────────────────────────────────────────────────────────────┘"
echo ""

read -p "是否现在下载推荐模型 Qwen2-VL-2B? (Y/n): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Nn]$ ]]; then
    print_info "开始下载模型 (使用国内镜像加速)..."
    print_info "模型大小约 4GB，下载时间取决于网络速度"
    echo ""
    
    python3 "$BACKEND_ROOT/scripts/download_model.py" qwen2-vl-2b --use-mirror 2>&1 || {
        print_warning "模型下载失败，可稍后手动下载:"
        print_warning "  python scripts/download_model.py qwen2-vl-2b"
    }
else
    print_info "跳过模型下载"
    print_info "可稍后手动下载: python scripts/download_model.py qwen2-vl-2b"
fi

# 完成
echo ""
echo "=============================================="
echo "  🎉 安装完成!"
echo "=============================================="
echo ""
echo "后续步骤:"
echo ""
echo "  1. 激活虚拟环境:"
echo "     source $VENV_DIR/bin/activate"
echo ""
echo "  2. 运行演示脚本验证环境:"
echo "     ./scripts/run_demo.sh"
echo ""
echo "  3. 启动 API 服务:"
echo "     uvicorn api.main:app --host 0.0.0.0 --port 8000"
echo ""
echo "  4. 访问 API 文档:"
echo "     http://localhost:8000/docs"
echo ""
echo "  5. 开始训练:"
echo "     python fine_tuning/lora_finetune.py --config configs/lora_config.yaml"
echo ""
print_info "提示: 如未下载模型，首次推理时会自动下载"
echo ""
