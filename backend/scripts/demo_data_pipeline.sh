#!/bin/bash
#
# 数据处理端到端演示脚本
# 演示从原始数据到训练数据的完整流程
#
# 使用方法:
#   ./scripts/demo_data_pipeline.sh
#

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$BACKEND_ROOT"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_status() { echo -e "${GREEN}[✓]${NC} $1"; }
print_info() { echo -e "${BLUE}[i]${NC} $1"; }
print_step() { echo ""; echo -e "${GREEN}>>> $1${NC}"; echo "----------------------------------------------"; }

echo "=============================================="
echo "  数据处理端到端演示"
echo "=============================================="
echo ""
echo "本演示将展示从原始数据到训练数据的完整流程："
echo "  1. 创建模拟原始数据"
echo "  2. 格式转换（ShareGPT -> Qwen）"
echo "  3. 数据清洗"
echo "  4. 数据增强（可选）"
echo "  5. 训练/验证集划分"
echo ""

# 创建演示目录
DEMO_DIR="$BACKEND_ROOT/data/demo_pipeline"
mkdir -p "$DEMO_DIR"

# 步骤 1: 创建模拟原始数据
print_step "步骤 1/5: 创建模拟原始数据"

cat > "$DEMO_DIR/raw_data.json" << 'EOF'
[
  {
    "conversations": [
      {"from": "human", "value": "请描述这张图片中的内容。"},
      {"from": "gpt", "value": "这是一张美丽的自然风景照片。图片中可以看到蓝天白云，远处有连绵的山脉，近处是一片绿色的草地。整体画面给人一种宁静祥和的感觉。"}
    ],
    "image": "sample_image.jpg"
  },
  {
    "conversations": [
      {"from": "human", "value": "图片中有什么物体？"},
      {"from": "gpt", "value": "图片中主要包含以下物体：一棵大树、几朵白云、一条小溪和一些野花。这些元素共同构成了一幅田园风光的画面。"}
    ],
    "image": "sample_image2.jpg"
  },
  {
    "conversations": [
      {"from": "human", "value": "这是什么季节的景色？"},
      {"from": "gpt", "value": "从图片中的绿色植被和明亮的阳光来看，这应该是春季或夏季的景色。草地郁郁葱葱，树木枝繁叶茂，呈现出生机勃勃的景象。"}
    ],
    "image": "sample_image.jpg"
  },
  {
    "conversations": [
      {"from": "human", "value": ""},
      {"from": "gpt", "value": "这是一条需要被清洗的空内容记录。"}
    ],
    "image": "sample_image.jpg"
  },
  {
    "conversations": [
      {"from": "human", "value": "描述图片的色彩。"},
      {"from": "gpt", "value": "图片以绿色和蓝色为主色调。绿色来自草地和树木，蓝色来自天空。还有白色的云朵点缀其中，整体色彩清新自然。"}
    ],
    "image": "sample_image2.jpg"
  }
]
EOF

print_status "创建了模拟原始数据: $DEMO_DIR/raw_data.json"
print_info "原始数据格式: ShareGPT (conversations with from/value)"
print_info "原始数据量: 5 条（包含 1 条需要清洗的空内容）"

# 步骤 2: 格式转换
print_step "步骤 2/5: 格式转换 (ShareGPT -> Qwen)"

python3 << EOF
import json
import sys
sys.path.insert(0, '$BACKEND_ROOT')

from data_processing import FormatConverter

# 读取原始数据
with open('$DEMO_DIR/raw_data.json', 'r') as f:
    raw_data = json.load(f)

print(f"  原始数据量: {len(raw_data)} 条")

# 转换格式
converted_data = FormatConverter.convert(raw_data, source_format='sharegpt')

# 保存转换后的数据
with open('$DEMO_DIR/converted_data.json', 'w') as f:
    json.dump(converted_data, f, ensure_ascii=False, indent=2)

print(f"  转换后数据量: {len(converted_data)} 条")
print("  ✓ 格式转换完成")
EOF

print_status "格式转换完成: $DEMO_DIR/converted_data.json"

# 步骤 3: 数据清洗
print_step "步骤 3/5: 数据清洗"

python3 << EOF
import json
import sys
sys.path.insert(0, '$BACKEND_ROOT')

from data_processing import DataCleaner

# 读取转换后的数据
with open('$DEMO_DIR/converted_data.json', 'r') as f:
    data = json.load(f)

print(f"  清洗前数据量: {len(data)} 条")

# 清洗数据
cleaner = DataCleaner()
cleaned_data = cleaner.clean_dataset(data)

# 保存清洗后的数据
with open('$DEMO_DIR/cleaned_data.json', 'w') as f:
    json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

print(f"  清洗后数据量: {len(cleaned_data)} 条")
print(f"  移除了 {len(data) - len(cleaned_data)} 条无效数据")
print("  ✓ 数据清洗完成")
EOF

print_status "数据清洗完成: $DEMO_DIR/cleaned_data.json"

# 步骤 4: 数据增强（演示）
print_step "步骤 4/5: 数据增强（可选演示）"

python3 << EOF
import json
import sys
sys.path.insert(0, '$BACKEND_ROOT')

from data_processing import DataAugmentor

# 读取清洗后的数据
with open('$DEMO_DIR/cleaned_data.json', 'r') as f:
    data = json.load(f)

print(f"  增强前数据量: {len(data)} 条")

# 数据增强（仅文本增强，因为演示环境可能没有图像）
augmentor = DataAugmentor(image_augment=False, text_augment=True)
augmented_data = augmentor.augment_dataset(data, num_augmentations=1)

# 保存增强后的数据
with open('$DEMO_DIR/augmented_data.json', 'w') as f:
    json.dump(augmented_data, f, ensure_ascii=False, indent=2)

print(f"  增强后数据量: {len(augmented_data)} 条")
print("  ✓ 数据增强完成")
EOF

print_status "数据增强完成: $DEMO_DIR/augmented_data.json"

# 步骤 5: 训练/验证集划分
print_step "步骤 5/5: 训练/验证集划分"

python3 << EOF
import json

# 读取最终数据
with open('$DEMO_DIR/augmented_data.json', 'r') as f:
    data = json.load(f)

# 划分数据集 (80% 训练, 20% 验证)
split_idx = int(len(data) * 0.8)
train_data = data[:split_idx]
eval_data = data[split_idx:]

# 保存
with open('$DEMO_DIR/train.json', 'w') as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open('$DEMO_DIR/eval.json', 'w') as f:
    json.dump(eval_data, f, ensure_ascii=False, indent=2)

print(f"  训练集: {len(train_data)} 条 -> $DEMO_DIR/train.json")
print(f"  验证集: {len(eval_data)} 条 -> $DEMO_DIR/eval.json")
print("  ✓ 数据集划分完成")
EOF

print_status "数据集划分完成"

# 总结
echo ""
echo "=============================================="
echo "  数据处理流程完成!"
echo "=============================================="
echo ""
echo "生成的文件:"
echo "  $DEMO_DIR/"
ls -la "$DEMO_DIR/"
echo ""
echo "数据处理流程:"
echo "  raw_data.json (原始 ShareGPT 格式)"
echo "       ↓ FormatConverter"
echo "  converted_data.json (Qwen 格式)"
echo "       ↓ DataCleaner"
echo "  cleaned_data.json (清洗后)"
echo "       ↓ DataAugmentor"
echo "  augmented_data.json (增强后)"
echo "       ↓ 划分"
echo "  train.json + eval.json (最终训练数据)"
echo ""
echo "使用生成的数据进行训练:"
echo "  python fine_tuning/lora_finetune.py \\"
echo "    --config configs/lora_config.yaml"
echo ""
echo "或者使用 prepare_data.py 一键处理:"
echo "  python scripts/prepare_data.py \\"
echo "    --input data/demo_pipeline/raw_data.json \\"
echo "    --output data/processed \\"
echo "    --format sharegpt"
echo ""
