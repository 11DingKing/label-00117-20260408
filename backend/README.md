# MLLM Training Backend

多模态大语言模型训练 REST API 服务。

## 项目介绍

提供多模态大语言模型（MLLM）训练和推理的 REST API 接口，支持：

- 模型下载与管理
- LoRA / 全量微调训练
- RLHF (DPO/PPO) 强化学习训练
- 模型推理
- 数据处理

## 技术栈

- Python 3.8+
- FastAPI + Uvicorn
- PyTorch 2.x
- Transformers + PEFT + TRL
- DeepSpeed (分布式训练，仅 Linux + NVIDIA GPU)
- Gymnasium (强化学习环境)

## API 接口

| 方法 | 路径 | 说明 | 需要认证 |
|-----|------|------|---------|
| GET | `/health` | 健康检查 | 否 |
| GET | `/models` | 列出支持的模型 | 否 |
| POST | `/models/download` | 下载模型 | 是 |
| POST | `/training/start` | 启动训练 | 是 |
| GET | `/training/status/{task_id}` | 查询训练状态 | 否 |
| GET | `/training/tasks` | 列出所有任务 | 否 |
| POST | `/inference` | 模型推理 | 是 |
| POST | `/data/process` | 数据处理 | 是 |
| POST | `/data/upload` | 上传数据文件 | 是 |

### API 认证

敏感接口支持 API Key 认证。通过环境变量配置：

```bash
# 启用 API Key 认证
export MLLM_API_KEY_ENABLED=true
export MLLM_API_KEY=your-secret-api-key

# 启动服务
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

调用需要认证的接口时，在请求头中添加 `X-API-Key`：

```bash
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-secret-api-key' \
  -d '{"prompt": "描述这张图片"}'
```

> **注意**: 默认情况下认证未启用（向后兼容）。生产环境建议启用认证。

## API 完整流程验证 (curl 示例)

以下提供完整的 curl 命令，用于验证 API 核心流程。

### 前置条件

```bash
# 1. 启动 API 服务
cd backend
uvicorn api.main:app --host 0.0.0.0 --port 8000

# 2. (可选) 如果启用了认证，设置 API Key
export API_KEY="your-secret-api-key"
```

### 步骤 1: 健康检查

```bash
# 检查服务是否正常运行
curl -X GET http://localhost:8000/health

# 预期响应:
# {"status":"healthy","version":"1.0.0","gpu_available":true,"gpu_name":"NVIDIA GeForce RTX 3090"}
```

### 步骤 2: 查看支持的模型

```bash
# 列出所有支持的模型
curl -X GET http://localhost:8000/models

# 预期响应:
# {"models":[{"name":"qwen2-vl-2b","full_name":"Qwen/Qwen2-VL-2B-Instruct","params":"2B"},{"name":"qwen2-vl-7b","full_name":"Qwen/Qwen2-VL-7B-Instruct","params":"7B"},...]}
```

### 步骤 3: 下载模型

```bash
# 下载 Qwen2-VL-2B 模型 (后台任务)
curl -X POST http://localhost:8000/models/download \
  -H 'Content-Type: application/json' \
  -d '{"model_name": "qwen2-vl-2b", "use_mirror": true}'

# 预期响应:
# {"status":"started","message":"模型 qwen2-vl-2b 下载已开始，请稍后检查","model_path":null}
```

### 步骤 4: 上传训练数据

```bash
# 上传数据文件
curl -X POST http://localhost:8000/data/upload \
  -F 'file=@data/processed/train.json'

# 预期响应:
# {"status":"success","message":"文件上传成功","file_path":"backend/data/uploads/train.json"}
```

### 步骤 5: 处理数据

```bash
# 处理上传的数据 (格式转换、清洗、划分)
curl -X POST http://localhost:8000/data/process \
  -H 'Content-Type: application/json' \
  -d '{
    "input_file": "data/uploads/train.json",
    "output_dir": "data/processed",
    "source_format": "sharegpt",
    "train_ratio": 0.9
  }'

# 预期响应:
# {"status":"success","message":"数据处理完成","train_file":"data/processed/train.json","eval_file":"data/processed/eval.json"}
```

### 步骤 6: 启动训练任务

```bash
# 启动 LoRA 微调训练
curl -X POST http://localhost:8000/training/start \
  -H 'Content-Type: application/json' \
  -d '{
    "config_file": "configs/lora_config.yaml",
    "training_type": "lora"
  }'

# 预期响应:
# {"status":"started","message":"训练任务已启动","task_id":"train_1"}

# 启动 DPO 训练
curl -X POST http://localhost:8000/training/start \
  -H 'Content-Type: application/json' \
  -d '{
    "config_file": "configs/rlhf_config.yaml",
    "training_type": "dpo"
  }'

# 启动 PPO 训练 (需要指定提示文件和奖励模型)
curl -X POST http://localhost:8000/training/start \
  -H 'Content-Type: application/json' \
  -d '{
    "config_file": "configs/rlhf_config.yaml",
    "training_type": "ppo",
    "prompts_file": "data/prompts.txt",
    "reward_model": "outputs/reward_model"
  }'
```

### 步骤 7: 查询训练状态

```bash
# 查询特定任务状态
curl -X GET http://localhost:8000/training/status/train_1

# 预期响应:
# {"task_id":"train_1","status":"running","progress":0.5,"message":null}

# 列出所有任务
curl -X GET http://localhost:8000/training/tasks

# 预期响应:
# {"tasks":{"train_1":{"status":"completed","type":"lora","config":"configs/lora_config.yaml","progress":1.0}}}
```

### 步骤 8: 模型推理

```bash
# 使用基础模型推理
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "请描述一下人工智能的发展历程",
    "max_new_tokens": 256,
    "temperature": 0.7
  }'

# 预期响应:
# {"status":"success","response":"人工智能的发展历程可以追溯到...","error":null}

# 使用 LoRA 微调后的模型推理
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "描述这张图片的内容",
    "adapter_path": "./outputs/lora_qwen2vl/lora_weights",
    "max_new_tokens": 512
  }'

# 使用全量微调后的模型推理
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "这张图片展示了什么？",
    "model_path": "./outputs/full_finetune_qwen2vl",
    "max_new_tokens": 512
  }'
```

### 带认证的请求示例

如果启用了 API Key 认证，所有敏感接口需要添加 `X-API-Key` 请求头：

```bash
# 带认证的训练请求
curl -X POST http://localhost:8000/training/start \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-secret-api-key' \
  -d '{"config_file": "configs/lora_config.yaml", "training_type": "lora"}'

# 带认证的推理请求
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-secret-api-key' \
  -d '{"prompt": "你好，请介绍一下自己"}'
```

### 错误处理示例

```bash
# 无效的训练类型 (返回 400 错误)
curl -X POST http://localhost:8000/training/start \
  -H 'Content-Type: application/json' \
  -d '{"training_type": "invalid_type"}'

# 预期响应:
# {"detail":"不支持的训练类型: invalid_type。支持的类型: lora, full, dpo, ppo"}

# 缺少 API Key (启用认证时返回 401 错误)
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "test"}'

# 预期响应:
# {"detail":"缺少 API Key，请在请求头中添加 X-API-Key"}
```

## 本地开发

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate

# 安装基础依赖
pip install -r requirements.txt

# 或使用锁定版本（严格可复现）
pip install -r requirements.lock

# 启动服务
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 平台特定依赖

某些依赖需要特定硬件环境：

| 依赖 | 用途 | 要求 |
|-----|------|------|
| `bitsandbytes` | 4-bit/8-bit 量化 | Linux + NVIDIA GPU |
| `deepspeed` | 分布式训练 | Linux + NVIDIA GPU |
| `flash-attn` | Flash Attention 加速 | Ampere+ 架构 GPU |

在 Linux + NVIDIA GPU 环境下安装 GPU 加速依赖：

```bash
# 安装 GPU 特定依赖
pip install -r requirements-gpu.txt
```

> **macOS 用户**: 基础依赖可正常安装，但 `bitsandbytes` 和 `deepspeed` 不支持 macOS。可使用 MPS (Metal Performance Shaders) 进行加速。

> **依赖版本说明**: 
> - `requirements.txt`: 基础依赖，跨平台兼容
> - `requirements-gpu.txt`: GPU 加速依赖（仅 Linux + NVIDIA）
> - `requirements.lock`: 锁定具体版本，保证严格可复现性

## 快速开始

### 一键安装

首次使用，运行安装脚本自动配置环境：

```bash
# 从 backend 目录运行
./scripts/setup.sh

# 或从项目根目录运行
./backend/scripts/setup.sh
```

安装脚本会自动：
- 检查 Python 版本
- 创建虚拟环境
- 安装所有依赖包（优先使用 requirements.lock）
- 检查 GPU 支持
- 询问是否安装 GPU 加速依赖（Linux + NVIDIA GPU 环境）
- 初始化目录结构

### 数据处理演示

运行数据处理端到端演示，了解从原始数据到训练数据的完整流程：

```bash
./scripts/demo_data_pipeline.sh
```

演示流程：
1. 创建模拟原始数据（ShareGPT 格式）
2. 格式转换（ShareGPT → Qwen）
3. 数据清洗（移除空内容、重复数据）
4. 数据增强（可选）
5. 训练/验证集划分

#### 数据格式校验

数据处理模块内置 Pydantic Schema 校验，自动检测格式错误：

```python
from data_processing.format_converter import FormatConverter

# 校验数据格式
data = [
    {"conversations": [{"from": "human", "value": "Hello"}, {"from": "gpt", "value": "Hi!"}]},
    {"wrong_field": "invalid"},  # 格式错误
]

result = FormatConverter.validate_data(data, source_format="sharegpt")
print(f"有效数据: {result.valid_items}/{result.total_items}")
print(f"错误数量: {len(result.errors)}")

# 严格模式：任何错误都会导致失败
result = FormatConverter.validate_data(data, source_format="sharegpt", strict=True)

# 转换时自动校验
converted = FormatConverter.convert(data, source_format="sharegpt", validate=True)
```

支持的数据格式：
- `sharegpt`: ShareGPT 对话格式
- `alpaca`: Alpaca 指令格式
- `openai`: OpenAI 消息格式
- `llava`: LLaVA 多模态格式
- `qwen`: Qwen 对话格式（目标格式）

或使用命令行工具一键处理：

```bash
python scripts/prepare_data.py \
    --input data/raw/your_data.json \
    --output data/processed \
    --format sharegpt \
    --augment
```

### 一键演示

运行演示脚本验证环境配置是否正确：

```bash
# 从 backend 目录运行
./scripts/run_demo.sh

# 或从项目根目录运行
./backend/scripts/run_demo.sh
```

演示脚本会自动检查：
- Python 环境和依赖包
- 样例数据和图像文件
- 配置文件有效性
- 基础单元测试

### 训练示例

```bash
# LoRA 微调
python fine_tuning/lora_finetune.py --config configs/lora_config.yaml

# 全量微调
python fine_tuning/full_finetune.py --config configs/full_finetune_config.yaml

# DPO 训练
python rlhf/dpo_trainer.py --config configs/rlhf_config.yaml

# PPO 训练
python rlhf/ppo_trainer.py --config configs/rlhf_config.yaml
```

> **注意**: 脚本支持从任意目录运行，配置文件中的相对路径会自动解析为正确的绝对路径。

### LoRA 目标模块自动检测

LoRA 微调会根据模型架构自动选择正确的目标模块，支持的架构包括：

| 架构 | 模型示例 |
|-----|---------|
| Qwen/Qwen2 | Qwen2-VL, Qwen-VL, Qwen |
| LLaMA | LLaMA, LLaMA2, LLaMA3 |
| Mistral | Mistral, Mixtral |
| Phi | Phi-2, Phi-3 |
| InternLM | InternLM, InternLM2 |
| CLIP/ViT | 视觉编码器 |
| 更多... | GPT-2, BLOOM, Falcon, ChatGLM, Baichuan, Yi, DeepSeek |

也可以在配置文件中手动指定：

```yaml
lora:
  # 方式 1: 自动检测（默认）
  target_modules: null
  
  # 方式 2: 指定架构类型
  model_architecture: "llama"
  
  # 方式 3: 手动指定模块列表
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
```

### 分布式训练 (DeepSpeed)

全量微调大模型时，建议使用 DeepSpeed 进行分布式训练以节省显存：

```bash
# 单机多卡训练 (使用 torchrun)
torchrun --nproc_per_node=4 \
    fine_tuning/full_finetune.py \
    --config configs/full_finetune_config.yaml

# 单机多卡训练 (使用 deepspeed 启动器)
deepspeed --num_gpus=4 \
    fine_tuning/full_finetune.py \
    --config configs/full_finetune_config.yaml

# 多机多卡训练
deepspeed --hostfile=hostfile.txt \
    --num_gpus=8 \
    --num_nodes=2 \
    fine_tuning/full_finetune.py \
    --config configs/full_finetune_config.yaml
```

DeepSpeed 配置文件 (`configs/deepspeed_config.json`) 默认使用 ZeRO-2 优化，可根据需要修改：
- ZeRO-1: 优化器状态分片
- ZeRO-2: 优化器状态 + 梯度分片（推荐）
- ZeRO-3: 优化器状态 + 梯度 + 参数分片（最省显存）

多机训练的 hostfile 格式：
```
node1 slots=4
node2 slots=4
```

### RLHF 完整流程

RLHF 训练包含三个阶段：

```bash
# 阶段 1: 训练奖励模型
python rlhf/reward_model.py --config configs/rlhf_config.yaml

# 阶段 2: 使用奖励模型进行 PPO 训练
python rlhf/ppo_trainer.py \
    --config configs/rlhf_config.yaml \
    --reward-model ./outputs/rlhf_qwen2vl/reward_model

# 或者使用 DPO (无需奖励模型)
python rlhf/dpo_trainer.py --config configs/rlhf_config.yaml
```

### 自定义强化学习算法

项目提供了两种 RL 环境接口：

#### 1. Gymnasium 兼容环境（推荐）

`LLMGymEnvironment` 实现标准 Gymnasium 接口，可与 Stable Baselines3 等主流 RL 库集成：

```python
from rlhf.rl_environment import LLMGymEnvironment, HeuristicReward

# 创建 Gymnasium 兼容环境
prompts = ["描述这张图片", "总结这段文字", "回答这个问题"]
reward_fn = HeuristicReward()

env = LLMGymEnvironment(
    prompts=prompts,
    reward_function=reward_fn,
    mode="response",  # "response" 或 "token"
)

# 标准 Gymnasium 接口
print(f"观测空间: {env.observation_space}")  # Discrete(3)
print(f"动作空间: {env.action_space}")

# Gymnasium 风格交互
obs, info = env.reset(seed=42)
print(f"初始提示: {info['prompt']}")

# 执行动作（传入响应字符串）
obs, reward, terminated, truncated, info = env.step("这是一只可爱的猫咪。")
print(f"奖励: {reward:.3f}, 完成: {terminated}")

# 获取统计信息
stats = env.get_statistics()
print(f"平均奖励: {stats['mean_reward']:.4f}")
```

#### 2. 传统 Gym 风格环境

`LLMEnvironment` 提供简化的 Gym 风格接口：

```python
from rlhf.rl_environment import (
    LLMEnvironment, 
    HeuristicReward, 
    ModelBasedReward,
    create_rlhf_environment
)
from transformers import AutoProcessor

# 方式 1: 使用便捷函数创建环境
prompts = ["描述这张图片", "总结这段文字", "回答这个问题"]
env = create_rlhf_environment(prompts)  # 使用启发式奖励

# 方式 2: 使用训练好的奖励模型
processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct")
env = create_rlhf_environment(
    prompts=prompts,
    reward_model_path="./outputs/rlhf_qwen2vl/reward_model",
    processor=processor
)

# 方式 3: 自定义奖励函数
from rlhf.rl_environment import BaseRewardFunction

class MyReward(BaseRewardFunction):
    def compute(self, prompt: str, response: str) -> float:
        # 自定义奖励逻辑
        return len(response) / 100  # 示例

env = LLMEnvironment(prompts=prompts, reward_function=MyReward())

# 标准 Gym 风格交互循环
state = env.reset()
while not env.is_done():
    # 使用你的模型生成响应
    response = your_model.generate(state.prompt)
    
    # 环境返回奖励
    next_state, reward, done, info = env.step(response)
    
    # 存储经验用于训练
    replay_buffer.add(state, response, reward, next_state, done)
    
    state = next_state if not done else env.reset()

# 获取训练统计
stats = env.get_statistics()
print(f"平均奖励: {stats['mean_reward']:.4f}")
```

环境接口说明：
- `reset()`: 重置环境，返回初始状态 `RLState`
- `step(action)`: 执行动作，返回 `(next_state, reward, done, info)`
- `is_done()`: 检查当前 episode 是否完成
- `get_statistics()`: 获取训练统计信息
- `render()`: 可视化当前状态

### 验证微调效果

推理接口支持加载微调后的模型：

```bash
# 使用 LoRA adapter 进行推理
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "描述这张图片", "adapter_path": "./outputs/lora_qwen2vl/lora_weights"}'

# 使用全量微调模型进行推理
curl -X POST http://localhost:8000/inference \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "描述这张图片", "model_path": "./outputs/full_finetune_qwen2vl"}'
```

## 目录结构

```
backend/
├── api/                  # REST API
│   ├── __init__.py
│   └── main.py          # FastAPI 主应用（含 API Key 认证）
├── configs/             # 配置文件
├── data_processing/     # 数据处理模块
│   ├── data_collator.py # 多模态数据整理器
│   ├── format_converter.py # 格式转换（含 Schema 校验）
│   └── dataset_loader.py
├── fine_tuning/         # 微调训练模块
│   ├── trainer_config.py # 训练配置（含 LoRA 自动检测）
│   ├── lora_finetune.py
│   └── full_finetune.py
├── rlhf/                # 强化学习模块
│   ├── rl_environment.py # Gymnasium 兼容 RL 环境
│   ├── reward_model.py   # 奖励模型训练
│   ├── ppo_trainer.py    # PPO 训练
│   └── dpo_trainer.py    # DPO 训练
├── model/               # 模型管理模块
├── scripts/             # 工具脚本
├── utils/               # 工具模块
├── tests/               # 测试
├── data/                # 数据目录
├── Dockerfile
├── requirements.txt     # 基础依赖（跨平台）
├── requirements-gpu.txt # GPU 加速依赖（Linux + NVIDIA）
├── requirements.lock    # 依赖（锁定版本）
└── README.md
```
