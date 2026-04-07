"""
强化学习模块
支持 RLHF (PPO) 和 DPO 训练

完整的 RLHF 流程：
1. 准备偏好数据 (preference_train.json)
2. 训练奖励模型 (reward_model.py)
3. 使用奖励模型进行 PPO 训练 (ppo_trainer.py)

或者使用 DPO 直接从偏好数据训练（无需奖励模型）
"""

from .dpo_trainer import DPOTrainerWrapper
from .ppo_trainer import PPOTrainerWrapper
from .reward_model import RewardModelTrainer
from .rl_environment import (
    LLMEnvironment,
    RLState,
    RLTransition,
    BaseRewardFunction,
    ModelBasedReward,
    HeuristicReward,
    create_rlhf_environment,
)

__all__ = [
    "DPOTrainerWrapper",
    "PPOTrainerWrapper",
    "RewardModelTrainer",
    "LLMEnvironment",
    "RLState",
    "RLTransition",
    "BaseRewardFunction",
    "ModelBasedReward",
    "HeuristicReward",
    "create_rlhf_environment",
]
