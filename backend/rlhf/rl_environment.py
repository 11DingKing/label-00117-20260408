#!/usr/bin/env python3
"""
强化学习环境封装
提供 Gymnasium 兼容的接口用于 LLM 强化学习训练

这个模块封装了 RLHF 训练中的"环境"概念：
- State: 当前的提示 (prompt)
- Action: 模型生成的响应 (response)
- Reward: 奖励模型给出的分数
- Done: 单轮对话完成

支持与 Stable Baselines3 等主流 RL 库集成。
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Union
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

# Gymnasium 兼容性导入
try:
    import gymnasium as gym
    from gymnasium import spaces
    GYMNASIUM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        GYMNASIUM_AVAILABLE = True
    except ImportError:
        GYMNASIUM_AVAILABLE = False
        gym = None
        spaces = None

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.logger import setup_logger

BACKEND_ROOT = Path(__file__).parent.parent.resolve()
logger = setup_logger(name="rl_environment", log_dir=str(BACKEND_ROOT / "logs"))


@dataclass
class RLState:
    """强化学习状态"""
    prompt: str
    context: Optional[str] = None
    image_path: Optional[str] = None
    step_count: int = 0


@dataclass
class RLTransition:
    """强化学习转移"""
    state: RLState
    action: str
    reward: float
    next_state: Optional[RLState]
    done: bool
    info: Dict[str, Any] = field(default_factory=dict)



class BaseRewardFunction(ABC):
    """奖励函数基类"""
    
    @abstractmethod
    def compute(self, prompt: str, response: str) -> float:
        """计算奖励分数"""
        pass


class ModelBasedReward(BaseRewardFunction):
    """基于奖励模型的奖励函数"""
    
    def __init__(self, model_path: str, processor: AutoProcessor, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = processor
        
        logger.info(f"加载奖励模型: {model_path}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
    
    def compute(self, prompt: str, response: str) -> float:
        """使用奖励模型计算奖励"""
        text = f"{prompt}\n{response}"
        inputs = self.processor(text, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            reward = outputs.logits[:, -1, 0].item()
        
        return reward


class HeuristicReward(BaseRewardFunction):
    """启发式奖励函数（用于演示和调试）"""
    
    def compute(self, prompt: str, response: str) -> float:
        """基于规则的启发式奖励"""
        reward = 0.0
        length = len(response)
        
        if length < 10:
            reward += 0.1
        elif length < 50:
            reward += 0.3
        elif length <= 300:
            reward += 0.6
        else:
            reward += 0.4
        
        ending_chars = ['.', '!', '?']
        if any(response.rstrip().endswith(c) for c in ending_chars):
            reward += 0.2
        
        words = response.split()
        if len(words) > 5:
            unique_ratio = len(set(words)) / len(words)
            reward += unique_ratio * 0.2
        
        return min(max(reward, 0.0), 1.0)


# ==================== Gymnasium 兼容环境 ====================

class LLMGymEnvironment:
    """
    Gymnasium 兼容的 LLM 强化学习环境
    
    实现标准 Gymnasium Env 接口：
    - observation_space: 观测空间（离散，对应提示索引）
    - action_space: 动作空间（离散，对应 token ID 或响应索引）
    - reset(): 重置环境，返回 (observation, info)
    - step(action): 执行动作，返回 (observation, reward, terminated, truncated, info)
    - render(): 可视化当前状态
    
    注意：由于 LLM 的动作空间是文本生成，这里提供两种模式：
    1. token_mode: 动作是单个 token ID（适合 token-level RL）
    2. response_mode: 动作是完整响应字符串（适合 response-level RL）
    
    使用示例:
        >>> from backend.rlhf.rl_environment import LLMGymEnvironment, HeuristicReward
        >>> prompts = ["描述这张图片", "这是什么？"]
        >>> env = LLMGymEnvironment(prompts, HeuristicReward(), mode="response")
        >>> obs, info = env.reset()
        >>> obs, reward, terminated, truncated, info = env.step("这是一只猫")
    """
    
    # Gymnasium 元数据
    metadata = {"render_modes": ["human", "ansi"]}
    
    def __init__(
        self,
        prompts: List[str],
        reward_function: BaseRewardFunction,
        mode: str = "response",
        vocab_size: int = 151936,  # Qwen2 vocab size
        max_response_length: int = 512,
        max_steps_per_episode: int = 1,
        shuffle: bool = True,
        render_mode: Optional[str] = None,
    ):
        """
        初始化 Gymnasium 兼容环境
        
        Args:
            prompts: 提示列表
            reward_function: 奖励函数
            mode: "token" 或 "response"
            vocab_size: 词表大小（token 模式使用）
            max_response_length: 最大响应长度
            max_steps_per_episode: 每个 episode 的最大步数
            shuffle: 是否打乱提示顺序
            render_mode: 渲染模式
        """
        if not GYMNASIUM_AVAILABLE:
            raise ImportError(
                "需要安装 gymnasium 或 gym 库才能使用 LLMGymEnvironment。"
                "请运行: pip install gymnasium"
            )
        
        self.prompts = prompts.copy()
        self.reward_function = reward_function
        self.mode = mode
        self.vocab_size = vocab_size
        self.max_response_length = max_response_length
        self.max_steps_per_episode = max_steps_per_episode
        self.shuffle = shuffle
        self.render_mode = render_mode
        
        # 定义观测空间和动作空间
        # 观测空间：提示的索引（离散）
        self.observation_space = spaces.Discrete(len(prompts))
        
        # 动作空间取决于模式
        if mode == "token":
            # Token 模式：动作是 token ID
            self.action_space = spaces.Discrete(vocab_size)
        else:
            # Response 模式：动作是响应索引（需要外部映射）
            # 使用 Box 空间表示响应的嵌入或使用 Text 空间
            # 这里使用 Discrete 作为占位，实际使用时通过 step_with_response 传入字符串
            self.action_space = spaces.Discrete(1000)  # 占位
        
        # 内部状态
        self._current_idx = 0
        self._current_prompt: Optional[str] = None
        self._current_response: str = ""
        self._step_count = 0
        self._episode_count = 0
        self._total_steps = 0
        self._episode_rewards: List[float] = []
        
        logger.info(f"初始化 Gymnasium 兼容 LLM 环境: {len(prompts)} 个提示, 模式={mode}")
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[int, Dict[str, Any]]:
        """
        重置环境
        
        Args:
            seed: 随机种子
            options: 额外选项
            
        Returns:
            (observation, info) 元组
        """
        # 设置随机种子
        if seed is not None:
            np.random.seed(seed)
        
        # 打乱提示
        if self.shuffle and self._current_idx == 0:
            import random
            if seed is not None:
                random.seed(seed)
            random.shuffle(self.prompts)
        
        # 获取当前提示
        self._current_prompt = self.prompts[self._current_idx]
        self._current_response = ""
        self._step_count = 0
        self._episode_count += 1
        
        observation = self._current_idx
        info = {
            "prompt": self._current_prompt,
            "episode": self._episode_count,
        }
        
        return observation, info
    
    def step(
        self,
        action: Union[int, str]
    ) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """
        执行动作
        
        Args:
            action: 动作（token ID 或响应字符串）
            
        Returns:
            (observation, reward, terminated, truncated, info) 元组
        """
        if self._current_prompt is None:
            raise RuntimeError("请先调用 reset() 初始化环境")
        
        # 处理动作
        if isinstance(action, str):
            response = action
        else:
            # Token 模式：将 token ID 追加到响应
            # 实际使用时需要 tokenizer 解码
            response = self._current_response + f"[token_{action}]"
        
        self._current_response = response
        
        # 计算奖励
        reward = self.reward_function.compute(self._current_prompt, response)
        
        # 更新计数
        self._step_count += 1
        self._total_steps += 1
        self._episode_rewards.append(reward)
        
        # 检查终止条件
        terminated = self._step_count >= self.max_steps_per_episode
        truncated = False  # 可以添加截断逻辑
        
        # 构建 info
        info = {
            "prompt": self._current_prompt,
            "response": response,
            "reward": reward,
            "episode": self._episode_count,
            "total_steps": self._total_steps,
        }
        
        # 更新索引
        if terminated:
            self._current_idx = (self._current_idx + 1) % len(self.prompts)
        
        observation = self._current_idx
        
        return observation, reward, terminated, truncated, info
    
    def step_with_response(
        self,
        response: str
    ) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """
        使用完整响应字符串执行动作（response 模式的便捷方法）
        
        Args:
            response: 完整响应字符串
            
        Returns:
            (observation, reward, terminated, truncated, info) 元组
        """
        return self.step(response)
    
    def render(self) -> Optional[str]:
        """渲染当前状态"""
        output = f"Episode: {self._episode_count}, Step: {self._step_count}\n"
        output += f"Prompt: {self._current_prompt}\n"
        output += f"Response: {self._current_response}"
        
        if self.render_mode == "human":
            print(output)
            return None
        elif self.render_mode == "ansi":
            return output
        return output
    
    def close(self):
        """关闭环境"""
        pass
    
    def get_statistics(self) -> Dict[str, float]:
        """获取环境统计信息"""
        if not self._episode_rewards:
            return {}
        
        import statistics
        return {
            "total_episodes": self._episode_count,
            "total_steps": self._total_steps,
            "mean_reward": statistics.mean(self._episode_rewards),
            "min_reward": min(self._episode_rewards),
            "max_reward": max(self._episode_rewards),
        }


# 为了向后兼容，保留原有的 LLMEnvironment 类



class LLMEnvironment:
    """
    LLM 强化学习环境
    
    提供类似 Gym 的接口：
    - reset(): 重置环境，返回初始状态
    - step(action): 执行动作，返回 (state, reward, done, info)
    - render(): 可视化当前状态
    """
    
    def __init__(
        self,
        prompts: List[str],
        reward_function: BaseRewardFunction,
        max_steps_per_episode: int = 1,
        shuffle: bool = True,
    ):
        self.prompts = prompts.copy()
        self.reward_function = reward_function
        self.max_steps_per_episode = max_steps_per_episode
        self.shuffle = shuffle
        
        self._current_idx = 0
        self._current_state: Optional[RLState] = None
        self._episode_count = 0
        self._total_steps = 0
        self._episode_rewards: List[float] = []
        
        logger.info(f"初始化 LLM 环境: {len(prompts)} 个提示")
    
    def reset(self) -> RLState:
        """重置环境，返回初始状态"""
        if self.shuffle and self._current_idx == 0:
            import random
            random.shuffle(self.prompts)
        
        prompt = self.prompts[self._current_idx]
        self._current_state = RLState(prompt=prompt, step_count=0)
        self._episode_count += 1
        
        return self._current_state
    
    def step(self, action: str) -> Tuple[Optional[RLState], float, bool, Dict[str, Any]]:
        """执行动作，返回 (next_state, reward, done, info)"""
        if self._current_state is None:
            raise RuntimeError("请先调用 reset() 初始化环境")
        
        reward = self.reward_function.compute(self._current_state.prompt, action)
        
        self._current_state.step_count += 1
        self._total_steps += 1
        
        done = self._current_state.step_count >= self.max_steps_per_episode
        
        info = {
            "prompt": self._current_state.prompt,
            "response": action,
            "reward": reward,
            "episode": self._episode_count,
            "total_steps": self._total_steps,
        }
        
        self._episode_rewards.append(reward)
        
        if done:
            self._current_idx = (self._current_idx + 1) % len(self.prompts)
            next_state = None
        else:
            next_state = self._current_state
        
        return next_state, reward, done, info
    
    def is_done(self) -> bool:
        """检查当前 episode 是否完成"""
        if self._current_state is None:
            return True
        return self._current_state.step_count >= self.max_steps_per_episode
    
    def get_statistics(self) -> Dict[str, float]:
        """获取环境统计信息"""
        if not self._episode_rewards:
            return {}
        
        import statistics
        return {
            "total_episodes": self._episode_count,
            "total_steps": self._total_steps,
            "mean_reward": statistics.mean(self._episode_rewards),
            "min_reward": min(self._episode_rewards),
            "max_reward": max(self._episode_rewards),
        }
    
    def render(self) -> str:
        """渲染当前状态"""
        if self._current_state is None:
            return "环境未初始化"
        return f"Episode: {self._episode_count}, Step: {self._current_state.step_count}"


def create_rlhf_environment(
    prompts: List[str],
    reward_model_path: Optional[str] = None,
    processor: Optional[AutoProcessor] = None,
) -> LLMEnvironment:
    """创建 RLHF 环境的便捷函数"""
    if reward_model_path and processor:
        reward_fn = ModelBasedReward(reward_model_path, processor)
        logger.info("使用奖励模型计算奖励")
    else:
        reward_fn = HeuristicReward()
        logger.warning("使用启发式奖励函数（建议训练奖励模型）")
    
    return LLMEnvironment(prompts=prompts, reward_function=reward_fn)
