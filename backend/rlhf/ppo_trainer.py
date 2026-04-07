#!/usr/bin/env python3
"""
PPO (Proximal Policy Optimization) 训练脚本
基于人类反馈的强化学习 (RLHF)

支持多模态输入（图像+文本）的 PPO 训练
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from datasets import Dataset
from PIL import Image

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from fine_tuning.trainer_config import load_config, TrainerConfig
from utils.logger import setup_logger

# 获取项目根目录（基于当前文件位置）
BACKEND_ROOT = Path(__file__).parent.parent.resolve()

# 配置日志（使用基于项目根目录的路径）
logger = setup_logger(name="ppo_trainer", log_dir=str(BACKEND_ROOT / "logs"))


@dataclass
class MultiModalPrompt:
    """多模态提示数据结构"""
    text: str
    image_path: Optional[str] = None
    
    def has_image(self) -> bool:
        return self.image_path is not None and Path(self.image_path).exists()
    
    def load_image(self) -> Optional[Image.Image]:
        if self.has_image():
            return Image.open(self.image_path).convert("RGB")
        return None


class PPOTrainerWrapper:
    """
    PPO 训练器封装
    
    支持多模态输入（图像+文本）的 PPO 训练，
    并集成 rl_environment.py 中的奖励函数
    """
    
    def __init__(self, config: TrainerConfig):
        """
        初始化 PPO 训练器
        
        Args:
            config: 训练配置
        """
        self.config = config
        self.model = None
        self.ref_model = None
        self.reward_model = None
        self.processor = None
        self.reward_function = None  # 来自 rl_environment 的奖励函数
        
        # 设置随机种子
        set_seed(config.seed)
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
    
    def load_model(self, reward_model_path: Optional[str] = None):
        """
        加载模型
        
        Args:
            reward_model_path: 奖励模型路径
        """
        logger.info(f"加载模型: {self.config.model.name}")
        
        torch_dtype = getattr(torch, self.config.model.torch_dtype, torch.bfloat16)
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            self.config.model.name,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 加载策略模型 (带 Value Head)
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(
            self.config.model.name,
            torch_dtype=torch_dtype,
            device_map=self.config.model.device_map,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 配置 LoRA
        if self.config.lora:
            logger.info("配置 LoRA...")
            
            # 获取目标模块（支持自动检测）
            target_modules = self.config.lora.get_target_modules(self.config.model.name)
            logger.info(f"LoRA 目标模块: {target_modules}")
            
            lora_config = LoraConfig(
                r=self.config.lora.r,
                lora_alpha=self.config.lora.lora_alpha,
                lora_dropout=self.config.lora.lora_dropout,
                target_modules=target_modules,
                bias=self.config.lora.bias,
                task_type=TaskType.CAUSAL_LM,
            )
            
            self.model = get_peft_model(self.model, lora_config)
        
        # 加载奖励模型或使用 rl_environment 中的奖励函数
        if reward_model_path:
            logger.info(f"加载奖励模型: {reward_model_path}")
            self.reward_model = AutoModelForCausalLM.from_pretrained(
                reward_model_path,
                torch_dtype=torch_dtype,
                device_map=self.config.model.device_map,
                trust_remote_code=True,
            )
        else:
            # 使用 rl_environment 中的奖励函数
            logger.info("使用 rl_environment 中的启发式奖励函数")
            try:
                from rlhf.rl_environment import HeuristicReward
                self.reward_function = HeuristicReward()
                logger.info("已加载 HeuristicReward 奖励函数")
            except ImportError:
                logger.warning("无法导入 rl_environment，将使用内置启发式奖励")
        
        logger.info("模型加载完成")
    
    def _process_multimodal_input(
        self,
        prompt: Union[str, MultiModalPrompt, Dict[str, Any]]
    ) -> tuple:
        """
        处理多模态输入
        
        Args:
            prompt: 文本提示、MultiModalPrompt 对象或包含 text/image_path 的字典
            
        Returns:
            (processed_inputs, prompt_text, image) 元组
        """
        # 统一转换为 MultiModalPrompt
        if isinstance(prompt, str):
            mm_prompt = MultiModalPrompt(text=prompt)
        elif isinstance(prompt, dict):
            mm_prompt = MultiModalPrompt(
                text=prompt.get("text", prompt.get("prompt", "")),
                image_path=prompt.get("image_path", prompt.get("image"))
            )
        else:
            mm_prompt = prompt
        
        # 加载图像
        image = mm_prompt.load_image()
        
        # 根据是否有图像选择不同的处理方式
        if image is not None:
            # 多模态输入：图像 + 文本
            logger.debug(f"处理多模态输入: {mm_prompt.text[:50]}... + 图像")
            
            # 构建多模态消息格式（Qwen2-VL 格式）
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": mm_prompt.text}
                    ]
                }
            ]
            
            # 使用 processor 处理多模态输入
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=text,
                images=image,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.data.max_length // 2
            )
        else:
            # 纯文本输入
            logger.debug(f"处理纯文本输入: {mm_prompt.text[:50]}...")
            inputs = self.processor(
                mm_prompt.text,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.data.max_length // 2
            )
        
        return inputs, mm_prompt.text, image

    def compute_reward(
        self,
        prompts: List[Union[str, MultiModalPrompt]],
        responses: List[str],
        images: Optional[List[Image.Image]] = None
    ) -> List[float]:
        """
        计算奖励分数
        
        Args:
            prompts: 提示列表（支持多模态）
            responses: 响应列表
            images: 图像列表（可选）
            
        Returns:
            奖励分数列表
        """
        # 优先使用 rl_environment 中的奖励函数
        if self.reward_function is not None:
            rewards = []
            for prompt, response in zip(prompts, responses):
                prompt_text = prompt.text if isinstance(prompt, MultiModalPrompt) else prompt
                reward = self.reward_function.compute(prompt_text, response)
                rewards.append(reward)
            return rewards
        
        if self.reward_model is None:
            # 使用内置启发式奖励函数
            logger.warning("使用内置启发式奖励函数（建议训练专用奖励模型）")
            rewards = []
            for prompt, response in zip(prompts, responses):
                prompt_text = prompt.text if isinstance(prompt, MultiModalPrompt) else prompt
                reward = self._heuristic_reward(prompt_text, response)
                rewards.append(reward)
            return rewards
        
        # 使用奖励模型计算
        rewards = []
        for i, (prompt, response) in enumerate(zip(prompts, responses)):
            prompt_text = prompt.text if isinstance(prompt, MultiModalPrompt) else prompt
            text = f"{prompt_text}\n{response}"
            
            # 如果有图像，使用多模态输入
            if images and i < len(images) and images[i] is not None:
                inputs = self.processor(
                    text=text,
                    images=images[i],
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.config.data.max_length
                ).to(self.device)
            else:
                inputs = self.processor(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.config.data.max_length
                ).to(self.device)
            
            with torch.no_grad():
                outputs = self.reward_model(**inputs)
                reward = outputs.logits[:, -1, 0].item()
                rewards.append(reward)
        
        return rewards
    
    def _heuristic_reward(self, prompt: str, response: str) -> float:
        """
        启发式奖励函数（用于演示和调试）
        """
        reward = 0.0
        
        # 1. 长度奖励
        length = len(response)
        if length < 10:
            length_reward = 0.1
        elif length < 50:
            length_reward = 0.3 + (length - 10) / 40 * 0.3
        elif length <= 300:
            length_reward = 0.6 + (1 - abs(length - 150) / 150) * 0.4
        elif length <= 500:
            length_reward = 0.6 - (length - 300) / 200 * 0.2
        else:
            length_reward = 0.4 - min((length - 500) / 500, 0.3)
        reward += length_reward * 0.3
        
        # 2. 完整性奖励
        ending_chars = ['。', '！', '？', '.', '!', '?', '」', '"', '）', ')']
        if any(response.rstrip().endswith(c) for c in ending_chars):
            reward += 0.2
        
        # 3. 重复惩罚
        words = response.split()
        if len(words) > 5:
            unique_ratio = len(set(words)) / len(words)
            reward += unique_ratio * 0.2
        else:
            reward += 0.1
        
        # 4. 相关性奖励
        prompt_chars = set(prompt)
        response_chars = set(response)
        overlap = len(prompt_chars & response_chars) / max(len(prompt_chars), 1)
        reward += min(overlap, 0.3)
        
        return min(max(reward, 0.0), 1.0)
    
    def train(self, prompts: List[Union[str, MultiModalPrompt, Dict[str, Any]]]):
        """
        执行 PPO 训练
        
        Args:
            prompts: 训练提示列表，支持：
                - 纯文本字符串
                - MultiModalPrompt 对象
                - 包含 text/image_path 的字典
        """
        if self.model is None:
            self.load_model()
        
        # PPO 配置
        ppo_config = PPOConfig(
            model_name=self.config.model.name,
            learning_rate=self.config.training.learning_rate,
            batch_size=self.config.training.per_device_train_batch_size,
            mini_batch_size=1,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            ppo_epochs=4,
            max_grad_norm=1.0,
            target_kl=0.1,
            init_kl_coef=0.2,
            adap_kl_ctrl=True,
        )
        
        # 创建 PPO Trainer
        ppo_trainer = PPOTrainer(
            config=ppo_config,
            model=self.model,
            ref_model=None,
            tokenizer=self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor,
        )
        
        # 统计多模态数据
        multimodal_count = sum(
            1 for p in prompts 
            if (isinstance(p, MultiModalPrompt) and p.has_image()) or
               (isinstance(p, dict) and p.get("image_path") and Path(p.get("image_path", "")).exists())
        )
        logger.info(f"开始 PPO 训练: {len(prompts)} 个提示, 其中 {multimodal_count} 个包含图像")
        
        # 训练循环
        for epoch in range(self.config.training.num_train_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.config.training.num_train_epochs}")
            
            for i, prompt in enumerate(prompts):
                # 处理多模态输入
                inputs, prompt_text, image = self._process_multimodal_input(prompt)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # 生成响应
                with torch.no_grad():
                    response_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=256,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                    )
                
                response = self.processor.decode(
                    response_ids[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                
                # 计算奖励
                mm_prompt = MultiModalPrompt(text=prompt_text) if isinstance(prompt, str) else prompt
                reward = self.compute_reward(
                    [mm_prompt], 
                    [response], 
                    [image] if image else None
                )[0]
                
                # PPO 更新
                query_tensor = inputs['input_ids'][0]
                response_tensor = response_ids[0][inputs['input_ids'].shape[1]:]
                
                stats = ppo_trainer.step(
                    [query_tensor],
                    [response_tensor],
                    [torch.tensor(reward)]
                )
                
                if (i + 1) % self.config.training.logging_steps == 0:
                    has_image = "🖼️" if image else "📝"
                    logger.info(f"Step {i + 1} {has_image}, Reward: {reward:.4f}")
        
        # 保存模型
        logger.info(f"保存模型到: {self.config.training.output_dir}")
        self.model.save_pretrained(self.config.training.output_dir)
        
        logger.info("PPO 训练完成!")
    
    def create_gym_environment(self, prompts: List[Union[str, MultiModalPrompt]]):
        """
        创建 Gymnasium 兼容的 RL 环境
        
        集成 rl_environment.py 中的 LLMGymEnvironment
        """
        try:
            from rlhf.rl_environment import LLMGymEnvironment, HeuristicReward, ModelBasedReward
            
            # 选择奖励函数
            if self.reward_model is not None:
                reward_fn = ModelBasedReward(
                    model_path=self.config.model.name,
                    processor=self.processor,
                    device=str(self.device)
                )
            else:
                reward_fn = HeuristicReward()
            
            # 提取文本提示
            text_prompts = [
                p.text if isinstance(p, MultiModalPrompt) else p
                for p in prompts
            ]
            
            env = LLMGymEnvironment(
                prompts=text_prompts,
                reward_function=reward_fn,
                mode="response",
            )
            
            logger.info(f"创建 Gymnasium 环境: {len(text_prompts)} 个提示")
            return env
            
        except ImportError as e:
            logger.error(f"无法创建 Gymnasium 环境: {e}")
            return None


def load_multimodal_prompts(file_path: str) -> List[MultiModalPrompt]:
    """
    从文件加载多模态提示
    
    支持两种格式：
    1. 纯文本文件（每行一个提示）
    2. JSON 文件（包含 text 和 image_path 字段）
    """
    path = Path(file_path)
    
    if not path.exists():
        logger.warning(f"提示文件不存在: {file_path}")
        return []
    
    if path.suffix == ".json":
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        prompts = []
        for item in data:
            if isinstance(item, str):
                prompts.append(MultiModalPrompt(text=item))
            elif isinstance(item, dict):
                prompts.append(MultiModalPrompt(
                    text=item.get("text", item.get("prompt", "")),
                    image_path=item.get("image_path", item.get("image"))
                ))
        return prompts
    else:
        with open(path, 'r', encoding='utf-8') as f:
            return [MultiModalPrompt(text=line.strip()) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="PPO 训练（支持多模态）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(BACKEND_ROOT / "configs" / "rlhf_config.yaml"),
        help="配置文件路径"
    )
    parser.add_argument(
        "--reward-model",
        type=str,
        default=None,
        help="奖励模型路径"
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default=None,
        help="训练提示文件 (支持 .txt 或 .json 格式)"
    )
    parser.add_argument(
        "--use-gym-env",
        action="store_true",
        help="使用 Gymnasium 兼容环境进行训练"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 加载提示
    if args.prompts_file:
        prompts = load_multimodal_prompts(args.prompts_file)
    else:
        # 示例多模态提示
        prompts = [
            MultiModalPrompt(
                text="请描述这张图片中的内容。",
                image_path=str(BACKEND_ROOT / "data/processed/sample_image.jpg")
            ),
            MultiModalPrompt(
                text="这张图片展示了什么场景？",
                image_path=str(BACKEND_ROOT / "data/processed/sample_image2.jpg")
            ),
            MultiModalPrompt(text="图片中有哪些物体？"),
            MultiModalPrompt(text="请解释人工智能的基本概念。"),
        ]
        logger.warning("使用示例多模态提示进行训练")
    
    if not prompts:
        logger.error("没有可用的训练提示")
        return
    
    # 创建训练器
    trainer = PPOTrainerWrapper(config)
    trainer.load_model(reward_model_path=args.reward_model)
    
    # 选择训练方式
    if args.use_gym_env:
        env = trainer.create_gym_environment(prompts)
        if env:
            logger.info("使用 Gymnasium 环境进行训练...")
            obs, info = env.reset()
            for _ in range(10):
                response = "这是一个示例响应。"
                obs, reward, terminated, truncated, info = env.step(response)
                logger.info(f"Reward: {reward:.4f}")
                if terminated:
                    obs, info = env.reset()
            logger.info(f"环境统计: {env.get_statistics()}")
    else:
        trainer.train(prompts)


if __name__ == "__main__":
    main()
