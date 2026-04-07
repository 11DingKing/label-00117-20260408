# 多模态大语言模型训练环境

## How to Run

### Docker 运行（推荐）

```bash
# 构建并启动服务
docker-compose up --build -d

# 查看日志
docker-compose logs -f backend

# 停止服务
docker-compose down
```

> **网络说明**: Docker 镜像已配置阿里云镜像源加速，国内用户可正常构建。如遇网络问题，可配置 Docker 代理或使用本地运行方式。

### 本地运行

```bash
# 进入后端目录
cd backend

# 一键安装（推荐，自动配置国内镜像源）
./scripts/setup.sh

# 或手动安装
python3 -m venv venv
source venv/bin/activate

# 配置 pip 国内镜像源（加速下载）
pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/

pip install -r requirements.txt

# Linux + NVIDIA GPU 环境可额外安装 GPU 加速依赖
pip install -r requirements-gpu.txt

# 启动服务
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

## Services

| 服务 | 端口 | 说明 |
|-----|------|------|
| backend | 8088 | MLLM 训练 API 服务 |

### API 访问地址

- 健康检查: http://localhost:8088/health
- API 文档: http://localhost:8088/docs
- ReDoc 文档: http://localhost:8088/redoc

## 测试账号

本项目为本地训练环境，无需账号登录。

## 题目内容

帮我准备一个用于训练多模态大预言模型的基础环境，包括：
- 数据集合处理
- 微调（全量，LoRA）
- 强化学习的环境
- 推荐一个基础的模型，并试着帮我下载

---

## 项目介绍

本项目提供了一套完整的多模态大语言模型（MLLM）训练环境，通过 REST API 接口支持：

### 核心功能

1. **模型管理**
   - 模型下载（支持 Hugging Face 镜像加速）
   - 支持 Qwen2-VL、LLaVA 等多模态模型
   - LoRA 目标模块自动检测（支持 15+ 种模型架构）

2. **训练功能**
   - LoRA 参数高效微调（支持 4-bit/8-bit 量化）
   - 全量微调（支持 DeepSpeed 分布式训练）
   - RLHF 强化学习（DPO/PPO，支持多模态输入）
   - Gymnasium 兼容的 RL 环境接口

3. **数据处理**
   - 多格式支持（ShareGPT、Alpaca、OpenAI、LLaVA）
   - Pydantic Schema 数据校验
   - 数据清洗与增强
   - 偏好数据处理

4. **模型推理**
   - 文本生成
   - 图像理解（多模态）
   - 支持加载 LoRA adapter 或全量微调模型

5. **安全特性**
   - API Key 认证（可选）
   - 敏感接口保护

### 推荐模型

本项目推荐使用 **Qwen2-VL-2B-Instruct** 作为入门模型：

| 特性 | 说明 |
|-----|------|
| 模型名称 | Qwen/Qwen2-VL-2B-Instruct |
| 参数量 | 2B（20亿参数） |
| 模型大小 | 约 4GB |
| 最低显存 | 8GB（4-bit 量化） |
| 多模态能力 | 图像理解、视频理解、多轮对话 |

**为什么推荐这个模型？**

1. **资源友好** - 参数量适中，LoRA 微调（4-bit 量化）仅需 8GB 显存，适合消费级显卡
2. **多模态能力出色** - 支持图像理解、视频理解，是真正的多模态模型
3. **中文支持优秀** - 阿里通义千问系列，中文理解和生成能力强
4. **社区活跃** - HuggingFace 下载量高，文档完善，问题易于解决
5. **易于扩展** - 同系列有 7B、72B 版本，学会后可无缝升级

**一键下载：**

```bash
# 使用安装脚本（会询问是否下载）
./scripts/setup.sh

# 或手动下载
python scripts/download_model.py qwen2-vl-2b

# 通过 API 下载
curl -X POST http://localhost:8088/models/download \
  -H 'Content-Type: application/json' \
  -d '{"model_name": "qwen2-vl-2b", "use_mirror": true}'
```

## API 完整流程验证

以下提供完整的 curl 命令验证核心流程：

### 步骤 1: 健康检查

```bash
curl -X GET http://localhost:8088/health

# 预期响应:
# {"status":"healthy","version":"1.0.0","gpu_available":true,"gpu_name":"NVIDIA GeForce RTX 3090"}
```

### 步骤 2: 查看支持的模型

```bash
curl -X GET http://localhost:8088/models

# 预期响应:
# {"models":[{"name":"qwen2-vl-2b","full_name":"Qwen/Qwen2-VL-2B-Instruct","params":"2B"},...]}
```

### 步骤 3: 下载模型

```bash
curl -X POST http://localhost:8088/models/download \
  -H 'Content-Type: application/json' \
  -d '{"model_name": "qwen2-vl-2b", "use_mirror": true}'

# 预期响应:
# {"status":"started","message":"模型 qwen2-vl-2b 下载已开始，请稍后检查","model_path":null}
```

### 步骤 4: 上传训练数据

```bash
curl -X POST http://localhost:8088/data/upload \
  -F 'file=@data/processed/train.json'

# 预期响应:
# {"status":"success","message":"文件上传成功","file_path":"..."}
```

### 步骤 5: 处理数据

```bash
curl -X POST http://localhost:8088/data/process \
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

### 步骤 6: 启动训练

```bash
# LoRA 微调
curl -X POST http://localhost:8088/training/start \
  -H 'Content-Type: application/json' \
  -d '{"config_file": "configs/lora_config.yaml", "training_type": "lora"}'

# DPO 训练
curl -X POST http://localhost:8088/training/start \
  -H 'Content-Type: application/json' \
  -d '{"config_file": "configs/rlhf_config.yaml", "training_type": "dpo"}'

# PPO 训练
curl -X POST http://localhost:8088/training/start \
  -H 'Content-Type: application/json' \
  -d '{
    "config_file": "configs/rlhf_config.yaml",
    "training_type": "ppo",
    "prompts_file": "data/prompts.txt",
    "reward_model": "outputs/reward_model"
  }'

# 预期响应:
# {"status":"started","message":"训练任务已启动","task_id":"train_1"}
```

### 步骤 7: 查询训练状态

```bash
# 查询特定任务
curl -X GET http://localhost:8088/training/status/train_1

# 预期响应:
# {"task_id":"train_1","status":"running","progress":0.5,"message":null}

# 列出所有任务
curl -X GET http://localhost:8088/training/tasks
```

### 步骤 8: 模型推理

```bash
# 基础模型推理
curl -X POST http://localhost:8088/inference \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "请描述人工智能的发展历程", "max_new_tokens": 256}'

# 使用 LoRA 微调模型推理
curl -X POST http://localhost:8088/inference \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "描述这张图片",
    "adapter_path": "./outputs/lora_qwen2vl/lora_weights",
    "max_new_tokens": 512
  }'

# 使用全量微调模型推理
curl -X POST http://localhost:8088/inference \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "这张图片展示了什么？",
    "model_path": "./outputs/full_finetune_qwen2vl",
    "max_new_tokens": 512
  }'

# 预期响应:
# {"status":"success","response":"...生成的文本...","error":null}
```

### API 认证（可选）

启用认证后，敏感接口需要添加 `X-API-Key` 请求头：

```bash
# 设置环境变量启用认证
export MLLM_API_KEY_ENABLED=true
export MLLM_API_KEY=your-secret-api-key

# 带认证的请求
curl -X POST http://localhost:8088/inference \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-secret-api-key' \
  -d '{"prompt": "你好"}'
```

### 错误处理

```bash
# 无效训练类型 (返回 400)
curl -X POST http://localhost:8088/training/start \
  -H 'Content-Type: application/json' \
  -d '{"training_type": "invalid"}'

# 预期响应:
# {"detail":"不支持的训练类型: invalid。支持的类型: lora, full, dpo, ppo"}
```

## 项目结构

```
├── backend/                    # 后端服务
│   ├── api/                   # REST API（含认证）
│   ├── configs/               # 配置文件
│   ├── data_processing/       # 数据处理（含 Schema 校验）
│   ├── fine_tuning/           # 微调训练（含 LoRA 自动检测）
│   ├── rlhf/                  # 强化学习模块
│   │   ├── rl_environment.py  # Gymnasium 兼容 RL 环境
│   │   ├── ppo_trainer.py     # PPO 训练（支持多模态）
│   │   ├── dpo_trainer.py     # DPO 训练
│   │   └── reward_model.py    # 奖励模型
│   ├── model/                 # 模型管理模块
│   ├── scripts/               # 工具脚本
│   ├── utils/                 # 工具模块
│   ├── tests/                 # 测试
│   ├── Dockerfile             # Docker 镜像（含国内镜像加速）
│   ├── requirements.txt       # 基础依赖（跨平台）
│   ├── requirements-gpu.txt   # GPU 依赖（Linux + NVIDIA）
│   ├── requirements.lock      # 锁定版本
│   └── README.md
├── docker-compose.yml
├── .gitignore
└── README.md
```

## 平台兼容性

| 平台 | 基础功能 | GPU 加速 | 量化 | 分布式训练 |
|-----|---------|---------|------|-----------|
| Linux + NVIDIA GPU | ✅ | ✅ | ✅ | ✅ |
| Linux (CPU) | ✅ | ❌ | ❌ | ❌ |
| macOS (Apple Silicon) | ✅ | MPS | ❌ | ❌ |
| macOS (Intel) | ✅ | ❌ | ❌ | ❌ |

> **注意**: `bitsandbytes`（量化）和 `deepspeed`（分布式）仅支持 Linux + NVIDIA GPU 环境

## 硬件要求

| 训练方式 | 最低显存 | 推荐显存 | 说明 |
|---------|---------|---------|------|
| LoRA 微调 (4-bit 量化) | 8GB | 12GB | 需启用 `load_in_4bit=True` |
| LoRA 微调 (bf16) | 16GB | 24GB | 默认配置，无量化 |
| 全量微调 | 40GB | 80GB | 建议使用 DeepSpeed ZeRO-3 |
| RLHF 训练 | 48GB | 80GB | 需同时加载策略模型和参考模型 |

> **注意**: 
> - 上述显存需求基于 Qwen2-VL-2B 模型，更大模型需要更多显存
> - 默认配置使用 bf16 精度，未启用 4-bit 量化
> - 如需在 8GB 显存下运行 LoRA 微调，请使用 4-bit 量化配置：
>   ```bash
>   python fine_tuning/lora_finetune.py --config configs/lora_config_4bit.yaml
>   ```

## 运行测试

```bash
cd backend
./scripts/run_tests.sh all
```

## 强化学习环境使用指南

本项目提供了 Gymnasium 兼容的 RL 环境，可用于自定义强化学习算法开发。

### 独立使用 RL 环境

```python
from rlhf.rl_environment import LLMGymEnvironment, HeuristicReward

# 1. 创建环境
prompts = ["描述这张图片", "总结这段文字", "回答这个问题"]
reward_fn = HeuristicReward()

env = LLMGymEnvironment(
    prompts=prompts,
    reward_function=reward_fn,
    mode="response",  # "response" 或 "token"
)

# 2. 查看环境空间
print(f"观测空间: {env.observation_space}")  # Discrete(3)
print(f"动作空间: {env.action_space}")

# 3. 标准 Gymnasium 交互循环
obs, info = env.reset(seed=42)
print(f"当前提示: {info['prompt']}")

for episode in range(10):
    # 你的模型生成响应
    response = your_model.generate(info['prompt'])
    
    # 环境返回奖励
    obs, reward, terminated, truncated, info = env.step(response)
    print(f"奖励: {reward:.4f}")
    
    if terminated:
        obs, info = env.reset()

# 4. 获取统计信息
stats = env.get_statistics()
print(f"平均奖励: {stats['mean_reward']:.4f}")
```

### 自定义奖励函数

```python
from rlhf.rl_environment import BaseRewardFunction

class MyCustomReward(BaseRewardFunction):
    def compute(self, prompt: str, response: str) -> float:
        # 实现你的奖励逻辑
        reward = 0.0
        
        # 示例：奖励包含关键词的响应
        if "详细" in response or "具体" in response:
            reward += 0.3
        
        # 示例：惩罚过短的响应
        if len(response) < 50:
            reward -= 0.2
        
        return max(0.0, min(1.0, reward))

# 使用自定义奖励
env = LLMGymEnvironment(
    prompts=prompts,
    reward_function=MyCustomReward(),
)
```

### 与 Stable Baselines3 集成

```python
from stable_baselines3 import PPO
from rlhf.rl_environment import LLMGymEnvironment, HeuristicReward

# 创建环境
env = LLMGymEnvironment(
    prompts=["问题1", "问题2", "问题3"],
    reward_function=HeuristicReward(),
)

# 使用 SB3 训练（需要适配动作空间）
# 注意：LLM 的动作空间是文本，需要额外的适配层
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
```

### 多模态 PPO 训练

```python
from rlhf.ppo_trainer import PPOTrainerWrapper, MultiModalPrompt
from fine_tuning.trainer_config import load_config

# 加载配置
config = load_config("configs/rlhf_config.yaml")

# 创建多模态提示
prompts = [
    MultiModalPrompt(text="描述图片内容", image_path="data/image1.jpg"),
    MultiModalPrompt(text="这是什么场景？", image_path="data/image2.jpg"),
    MultiModalPrompt(text="解释这个概念"),  # 纯文本
]

# 训练
trainer = PPOTrainerWrapper(config)
trainer.load_model()
trainer.train(prompts)

# 或使用 Gymnasium 环境
env = trainer.create_gym_environment(prompts)
```
