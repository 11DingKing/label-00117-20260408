#!/bin/bash
# 训练脚本
# 支持单机单卡、单机多卡（DeepSpeed/torchrun）、多机多卡训练

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 切换到 backend 目录
cd "$BACKEND_ROOT"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  多模态大语言模型训练脚本${NC}"
echo -e "${GREEN}========================================${NC}"

# 默认参数
TRAIN_TYPE=${1:-lora}
CONFIG_FILE=""
NUM_GPUS=""
LAUNCHER="auto"  # auto, deepspeed, torchrun, python

# 解析参数
shift || true
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --num-gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --launcher)
            LAUNCHER="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

# 根据训练类型选择配置和脚本
case $TRAIN_TYPE in
    lora)
        CONFIG_FILE=${CONFIG_FILE:-configs/lora_config.yaml}
        SCRIPT="fine_tuning/lora_finetune.py"
        echo -e "${YELLOW}训练类型: LoRA 微调${NC}"
        ;;
    full)
        CONFIG_FILE=${CONFIG_FILE:-configs/full_finetune_config.yaml}
        SCRIPT="fine_tuning/full_finetune.py"
        echo -e "${YELLOW}训练类型: 全量微调${NC}"
        ;;
    dpo)
        CONFIG_FILE=${CONFIG_FILE:-configs/rlhf_config.yaml}
        SCRIPT="rlhf/dpo_trainer.py"
        echo -e "${YELLOW}训练类型: DPO 训练${NC}"
        ;;
    ppo)
        CONFIG_FILE=${CONFIG_FILE:-configs/rlhf_config.yaml}
        SCRIPT="rlhf/ppo_trainer.py"
        echo -e "${YELLOW}训练类型: PPO 训练${NC}"
        ;;
    reward)
        CONFIG_FILE=${CONFIG_FILE:-configs/rlhf_config.yaml}
        SCRIPT="rlhf/reward_model.py"
        echo -e "${YELLOW}训练类型: 奖励模型训练${NC}"
        ;;
    *)
        echo -e "${RED}未知的训练类型: $TRAIN_TYPE${NC}"
        echo "支持的类型: lora, full, dpo, ppo, reward"
        echo ""
        echo "使用方法:"
        echo "  ./run_training.sh <type> [--config <path>] [--num-gpus <n>] [--launcher <launcher>]"
        echo ""
        echo "示例:"
        echo "  ./run_training.sh lora                           # 单卡 LoRA 训练"
        echo "  ./run_training.sh full --num-gpus 4              # 4卡全量微调"
        echo "  ./run_training.sh full --launcher deepspeed      # 使用 DeepSpeed 启动"
        exit 1
        ;;
esac

# 解析配置文件路径
CONFIG_FILE="$BACKEND_ROOT/$CONFIG_FILE"
echo -e "${YELLOW}配置文件: $CONFIG_FILE${NC}"

# 检查配置文件
if [ ! -f "$CONFIG_FILE" ]; then
    echo -e "${RED}配置文件不存在: $CONFIG_FILE${NC}"
    exit 1
fi

# 检测 GPU 数量
detect_gpu_count() {
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-gpu=name --format=csv,noheader | wc -l
    else
        echo "0"
    fi
}

GPU_COUNT=$(detect_gpu_count)
echo -e "${BLUE}检测到 GPU 数量: $GPU_COUNT${NC}"

# 如果未指定 GPU 数量，使用检测到的数量
if [ -z "$NUM_GPUS" ]; then
    NUM_GPUS=$GPU_COUNT
fi

# 显示 GPU 信息
if [ "$GPU_COUNT" -gt 0 ]; then
    echo -e "${GREEN}GPU 信息:${NC}"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv
fi

# 设置环境变量
export PYTHONPATH="${BACKEND_ROOT}:${PYTHONPATH}"
export WANDB_PROJECT="mllm-training"

# 选择启动方式
select_launcher() {
    if [ "$LAUNCHER" != "auto" ]; then
        echo "$LAUNCHER"
        return
    fi
    
    # 全量微调且多卡时，优先使用 DeepSpeed
    if [ "$TRAIN_TYPE" = "full" ] && [ "$NUM_GPUS" -gt 1 ]; then
        if command -v deepspeed &> /dev/null; then
            echo "deepspeed"
        elif command -v torchrun &> /dev/null; then
            echo "torchrun"
        else
            echo "python"
        fi
    # 多卡时使用 torchrun
    elif [ "$NUM_GPUS" -gt 1 ]; then
        if command -v torchrun &> /dev/null; then
            echo "torchrun"
        else
            echo "python"
        fi
    else
        echo "python"
    fi
}

SELECTED_LAUNCHER=$(select_launcher)
echo -e "${BLUE}启动方式: $SELECTED_LAUNCHER${NC}"

# 运行训练
echo -e "${GREEN}开始训练...${NC}"
echo "----------------------------------------------"

case $SELECTED_LAUNCHER in
    deepspeed)
        echo -e "${BLUE}使用 DeepSpeed 启动分布式训练${NC}"
        deepspeed --num_gpus=$NUM_GPUS \
            "$BACKEND_ROOT/$SCRIPT" \
            --config "$CONFIG_FILE"
        ;;
    torchrun)
        echo -e "${BLUE}使用 torchrun 启动分布式训练${NC}"
        torchrun --nproc_per_node=$NUM_GPUS \
            "$BACKEND_ROOT/$SCRIPT" \
            --config "$CONFIG_FILE"
        ;;
    python)
        if [ "$NUM_GPUS" -gt 1 ]; then
            echo -e "${YELLOW}警告: 多卡环境但使用 python 启动，可能无法利用分布式加速${NC}"
            echo -e "${YELLOW}建议安装 deepspeed 或使用 torchrun${NC}"
        fi
        python "$BACKEND_ROOT/$SCRIPT" --config "$CONFIG_FILE"
        ;;
esac

echo "----------------------------------------------"
echo -e "${GREEN}训练完成!${NC}"
