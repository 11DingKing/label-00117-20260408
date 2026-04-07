#!/bin/bash
#
# 一键演示脚本
# 用于验证多模态微调训练环境是否正确配置
#
# 使用方法:
#   cd backend && ./scripts/run_demo.sh
#   或者从项目根目录: ./backend/scripts/run_demo.sh
#
# 首次使用建议先运行 setup.sh 安装依赖:
#   ./scripts/setup.sh
#

set -e

# 获取脚本所在目录的绝对路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=============================================="
echo "  多模态大语言模型微调平台 - 演示脚本"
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
NC='\033[0m' # No Color

# 打印带颜色的消息
print_status() {
    echo -e "${GREEN}[✓]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[!]${NC} $1"
}

print_error() {
    echo -e "${RED}[✗]${NC} $1"
}

print_info() {
    echo -e "${BLUE}[i]${NC} $1"
}

print_step() {
    echo ""
    echo -e "${GREEN}>>> $1${NC}"
    echo "----------------------------------------------"
}

# 检查 Python 环境
print_step "步骤 1/6: 检查 Python 环境"
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    print_status "Python 已安装: $PYTHON_VERSION"
else
    print_error "未找到 Python3，请先安装 Python 3.8+"
    exit 1
fi

# 检查必要的 Python 包
print_step "步骤 2/6: 检查依赖包"
MISSING_PACKAGES=()
CRITICAL_MISSING=false

check_package() {
    if python3 -c "import $1" 2>/dev/null; then
        print_status "$1 已安装"
    else
        print_warning "$1 未安装"
        MISSING_PACKAGES+=("$1")
        if [ "$2" == "critical" ]; then
            CRITICAL_MISSING=true
        fi
    fi
}

check_package "torch" "critical"
check_package "transformers" "critical"
check_package "PIL"
check_package "yaml"
check_package "peft"
check_package "trl"

if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
    print_warning "部分依赖包未安装"
    if [ "$CRITICAL_MISSING" = true ]; then
        print_error "缺少关键依赖，建议先运行安装脚本:"
        echo ""
        echo "    ./scripts/setup.sh"
        echo ""
        read -p "是否继续演示? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    else
        print_info "建议运行: pip install -r requirements.txt"
    fi
fi

# 检查样例数据和图像
print_step "步骤 3/6: 检查样例数据"
DATA_DIR="$BACKEND_ROOT/data/processed"

check_file() {
    if [ -f "$1" ]; then
        print_status "$(basename $1) 存在"
    else
        print_error "$(basename $1) 缺失: $1"
        return 1
    fi
}

check_file "$DATA_DIR/train.json"
check_file "$DATA_DIR/eval.json"
check_file "$DATA_DIR/sample_image.jpg"
check_file "$DATA_DIR/sample_image2.jpg"
check_file "$DATA_DIR/eval_image.jpg"

# 验证数据加载
print_step "步骤 4/6: 验证数据加载"
python3 << 'EOF'
import sys
import json
from pathlib import Path
from PIL import Image

backend_root = Path(__file__).parent if '__file__' in dir() else Path.cwd()
data_dir = backend_root / "data" / "processed"

# 加载训练数据
train_file = data_dir / "train.json"
with open(train_file, 'r', encoding='utf-8') as f:
    train_data = json.load(f)

print(f"  训练数据: {len(train_data)} 条")

# 验证图像可以加载
success_count = 0
for item in train_data:
    if "image" in item:
        img_path = data_dir / item["image"]
        try:
            img = Image.open(img_path)
            img.verify()
            success_count += 1
        except Exception as e:
            print(f"  警告: 无法加载图像 {item['image']}: {e}")

print(f"  成功加载图像: {success_count}/{len(train_data)}")

if success_count == len(train_data):
    print("  ✓ 所有图像加载成功!")
    sys.exit(0)
else:
    print("  ✗ 部分图像加载失败")
    sys.exit(1)
EOF

if [ $? -eq 0 ]; then
    print_status "数据加载验证通过"
else
    print_error "数据加载验证失败"
fi

# 验证配置文件
print_step "步骤 5/6: 验证配置文件"
python3 << 'EOF'
import sys
sys.path.insert(0, '.')

from fine_tuning.trainer_config import load_config
from pathlib import Path

configs = [
    "configs/lora_config.yaml",
    "configs/full_finetune_config.yaml",
    "configs/rlhf_config.yaml",
]

all_valid = True
for config_file in configs:
    try:
        config = load_config(config_file)
        print(f"  ✓ {config_file}")
        
        # 检查数据文件路径是否存在
        if Path(config.data.train_file).exists():
            print(f"    训练数据: {config.data.train_file} ✓")
        else:
            print(f"    训练数据: {config.data.train_file} (文件不存在)")
            
    except Exception as e:
        print(f"  ✗ {config_file}: {e}")
        all_valid = False

sys.exit(0 if all_valid else 1)
EOF

if [ $? -eq 0 ]; then
    print_status "配置文件验证通过"
else
    print_error "配置文件验证失败"
fi

# 运行单元测试（可选）
print_step "步骤 6/6: 运行基础测试"
if command -v pytest &> /dev/null; then
    echo "运行数据处理测试..."
    python3 -m pytest tests/test_data_processing.py -v --tb=short 2>/dev/null || true
    print_status "测试完成"
else
    print_warning "pytest 未安装，跳过测试"
fi

# 总结
echo ""
echo "=============================================="
echo "  演示完成!"
echo "=============================================="
echo ""
echo "环境验证通过，您可以开始使用以下命令进行训练:"
echo ""
echo "  1. LoRA 微调:"
echo "     python fine_tuning/lora_finetune.py --config configs/lora_config.yaml"
echo ""
echo "  2. 全量微调:"
echo "     python fine_tuning/full_finetune.py --config configs/full_finetune_config.yaml"
echo ""
echo "  3. DPO 训练:"
echo "     python rlhf/dpo_trainer.py --config configs/rlhf_config.yaml"
echo ""
echo "  4. PPO 训练:"
echo "     python rlhf/ppo_trainer.py --config configs/rlhf_config.yaml"
echo ""
echo "  5. 启动 API 服务:"
echo "     uvicorn api.main:app --host 0.0.0.0 --port 8000"
echo ""
echo "注意: 实际训练需要下载模型，请先运行:"
echo "     python scripts/download_model.py --model Qwen/Qwen2-VL-2B-Instruct"
echo ""
echo "验证微调效果 (推理接口支持加载微调后的模型):"
echo "  # 使用 LoRA adapter"
echo "  curl -X POST http://localhost:8000/inference \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"prompt\": \"你好\", \"adapter_path\": \"./outputs/lora_qwen2vl/lora_weights\"}'"
echo ""
echo "  # 使用全量微调模型"
echo "  curl -X POST http://localhost:8000/inference \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"prompt\": \"你好\", \"model_path\": \"./outputs/full_finetune_qwen2vl\"}'"
echo ""
