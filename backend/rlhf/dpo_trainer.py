#!/usr/bin/env python3
"""
DPO (Direct Preference Optimization) 训练脚本
直接偏好优化，无需训练奖励模型

支持多模态输入（图像+文本）的 DPO 训练
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from dataclasses import dataclass, field

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import DPOTrainer, DPOConfig
from datasets import Dataset
from PIL import Image

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from fine_tuning.trainer_config import load_config, TrainerConfig
from data_processing.dataset_loader import PreferenceDataset
from utils.logger import setup_logger

# 获取项目根目录（基于当前文件位置）
BACKEND_ROOT = Path(__file__).parent.parent.resolve()

# 配置日志（使用基于项目根目录的路径）
logger = setup_logger(name="dpo_trainer", log_dir=str(BACKEND_ROOT / "logs"))


@dataclass
class DPOConfigWrapper:
    """
    DPO 配置封装
    从配置文件中读取 dpo 相关配置
    """
    beta: float = 0.1
    loss_type: str = "sigmoid"
    label_smoothing: float = 0.0
    max_prompt_length: int = 1024
    max_length: int = 2048
    max_target_length: int = 1024


class DPOTrainerWrapper:
    """
    DPO 训练器封装
    
    支持多模态输入（图像+文本）的 DPO 训练，
    直接从偏好数据学习，无需单独训练奖励模型。
    """
    
    def __init__(self, config: TrainerConfig, dpo_config: Optional[Dict[str, Any]] = None):
        """
        初始化 DPO 训练器
        
        Args:
            config: 训练配置
            dpo_config: DPO 特定配置（可选，覆盖配置文件中的设置）
        """
        self.config = config
        self.model = None
        self.ref_model = None
        self.processor = None
        self.train_dataset = None
        self.eval_dataset = None
        
        # 解析 DPO 配置
        self.dpo_config = self._parse_dpo_config(dpo_config)
        
        # 设置随机种子
        set_seed(config.seed)
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
        logger.info(f"DPO 配置: beta={self.dpo_config.beta}, loss_type={self.dpo_config.loss_type}")
    
    def _parse_dpo_config(self, override_config: Optional[Dict[str, Any]] = None) -> DPOConfigWrapper:
        """
        解析 DPO 配置
        
        优先级：
        1. 传入的 override_config
        2. 配置文件中的 dpo  section
        3. 默认值
        """
        config_dict = {}
        
        # 从 TrainerConfig 的原始字典中获取 dpo 配置
        if hasattr(self.config, 'to_dict'):
            full_config = self.config.to_dict()
            if 'dpo' in full_config:
                config_dict.update(full_config['dpo'])
        
        # 覆盖配置
        if override_config:
            config_dict.update(override_config)
        
        # 添加数据配置中的长度限制
        if hasattr(self.config, 'data'):
            if hasattr(self.config.data, 'max_length'):
                config_dict.setdefault('max_length', self.config.data.max_length)
            if hasattr(self.config.data, 'max_prompt_length'):
                config_dict.setdefault('max_prompt_length', self.config.data.max_prompt_length)
        
        return DPOConfigWrapper(**config_dict)
    
    def load_model(self, use_lora: bool = True):
        """
        加载模型
        
        Args:
            use_lora: 是否使用 LoRA
        """
        logger.info(f"加载模型: {self.config.model.name}")
        
        torch_dtype = getattr(torch, self.config.model.torch_dtype, torch.bfloat16)
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            self.config.model.name,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 加载策略模型
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model.name,
            torch_dtype=torch_dtype,
            device_map=self.config.model.device_map,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 加载参考模型 (用于计算 KL 散度)
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            self.config.model.name,
            torch_dtype=torch_dtype,
            device_map=self.config.model.device_map,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 冻结参考模型
        for param in self.ref_model.parameters():
            param.requires_grad = False
        
        # 配置 LoRA
        if use_lora and self.config.lora:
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
            self.model.print_trainable_parameters()
        
        logger.info("模型加载完成")
    
    def _format_multimodal_prompt(
        self, 
        prompt: str, 
        image_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        格式化多模态提示
        
        Args:
            prompt: 文本提示
            image_path: 图像路径（可选）
            
        Returns:
            包含格式化文本和图像的字典
        """
        if image_path is None:
            return {"text": prompt, "images": None}
        
        # 处理图像路径
        if not Path(image_path).is_absolute():
            # 假设图像在数据目录中
            image_path = str(BACKEND_ROOT / "data" / "processed" / image_path)
        
        if not Path(image_path).exists():
            logger.warning(f"图像不存在: {image_path}")
            return {"text": prompt, "images": None}
        
        try:
            image = Image.open(image_path).convert("RGB")
            logger.debug(f"加载图像: {image_path}")
            
            # 构建多模态消息格式（Qwen2-VL 格式）
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            # 使用 processor 处理多模态输入
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            
            return {"text": text, "images": [image]}
            
        except Exception as e:
            logger.warning(f"处理图像时出错 {image_path}: {e}")
            return {"text": prompt, "images": None}
    
    def _prepare_dpo_dataset(self, preference_data: PreferenceDataset) -> Dataset:
        """
        准备 DPO 训练数据集
        
        将 PreferenceDataset 转换为 TRL DPOTrainer 所需的格式：
        - prompt: 提示文本
        - chosen: 偏好的回答
        - rejected: 不偏好的回答
        
        支持多模态输入（图像）
        """
        processed_data = []
        multimodal_count = 0
        
        for i in range(len(preference_data)):
            item = preference_data[i]
            prompt = item["prompt"]
            chosen = item["chosen"]
            rejected = item["rejected"]
            image_path = item.get("image")
            
            # 处理多模态输入
            if image_path:
                formatted = self._format_multimodal_prompt(prompt, image_path)
                prompt_text = formatted["text"]
                multimodal_count += 1
            else:
                prompt_text = prompt
            
            # DPO 格式
            processed_data.append({
                "prompt": prompt_text,
                "chosen": chosen,
                "rejected": rejected,
            })
        
        logger.info(f"准备 DPO 数据集: {len(processed_data)} 条, 其中 {multimodal_count} 条包含图像")
        return Dataset.from_list(processed_data)
    
    def load_data(self):
        """加载偏好数据"""
        logger.info("加载偏好数据集...")
        
        # 加载训练数据
        train_path = self.config.data.train_file
        # 如果配置文件中已经是 preference_train.json，则直接使用
        if "preference" not in train_path:
            train_path = train_path.replace("train.json", "preference_train.json")
        
        if Path(train_path).exists():
            preference_data = PreferenceDataset(
                data_path=train_path,
                processor=self.processor,
                max_length=self.config.data.max_length,
                max_prompt_length=self.dpo_config.max_prompt_length,
            )
            
            # 转换为 DPO 格式
            self.train_dataset = self._prepare_dpo_dataset(preference_data)
            logger.info(f"训练数据: {len(self.train_dataset)} 条")
        else:
            logger.warning(f"偏好训练数据不存在: {train_path}")
        
        # 加载评估数据
        eval_path = self.config.data.eval_file
        if "preference" not in eval_path:
            eval_path = eval_path.replace("eval.json", "preference_eval.json")
        
        if Path(eval_path).exists():
            preference_data = PreferenceDataset(
                data_path=eval_path,
                processor=self.processor,
                max_length=self.config.data.max_length,
                max_prompt_length=self.dpo_config.max_prompt_length,
            )
            
            # 转换为 DPO 格式
            self.eval_dataset = self._prepare_dpo_dataset(preference_data)
            logger.info(f"评估数据: {len(self.eval_dataset)} 条")
    
    def train(self):
        """执行 DPO 训练"""
        if self.model is None:
            self.load_model()
        
        if self.train_dataset is None:
            self.load_data()
        
        if self.train_dataset is None:
            logger.error("没有训练数据，无法开始训练")
            return
        
        # DPO 配置
        dpo_config = DPOConfig(
            output_dir=self.config.training.output_dir,
            num_train_epochs=self.config.training.num_train_epochs,
            per_device_train_batch_size=self.config.training.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.training.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            learning_rate=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
            warmup_ratio=self.config.training.warmup_ratio,
            lr_scheduler_type=self.config.training.lr_scheduler_type,
            logging_steps=self.config.training.logging_steps,
            save_steps=self.config.training.save_steps,
            eval_steps=self.config.training.eval_steps if self.eval_dataset else None,
            evaluation_strategy="steps" if self.eval_dataset else "no",
            save_total_limit=self.config.training.save_total_limit,
            bf16=self.config.training.bf16,
            fp16=self.config.training.fp16,
            gradient_checkpointing=self.config.training.gradient_checkpointing,
            report_to=self.config.training.report_to,
            # DPO 特定参数
            beta=self.dpo_config.beta,
            loss_type=self.dpo_config.loss_type,
            label_smoothing=self.dpo_config.label_smoothing,
            max_prompt_length=self.dpo_config.max_prompt_length,
            max_length=self.dpo_config.max_length,
            max_target_length=self.dpo_config.max_target_length,
        )
        
        # 获取 tokenizer
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        
        # 创建 DPO Trainer
        trainer = DPOTrainer(
            model=self.model,
            ref_model=self.ref_model,
            args=dpo_config,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=tokenizer,
        )
        
        # 开始训练
        logger.info("开始 DPO 训练...")
        logger.info(f"训练参数: epochs={dpo_config.num_train_epochs}, batch_size={dpo_config.per_device_train_batch_size}")
        logger.info(f"DPO 参数: beta={dpo_config.beta}, loss_type={dpo_config.loss_type}")
        
        trainer.train()
        
        # 保存模型
        logger.info(f"保存模型到: {self.config.training.output_dir}")
        trainer.save_model()
        
        logger.info("DPO 训练完成!")
        
        # 打印后续步骤
        print("\n" + "=" * 60)
        print("DPO 训练完成！")
        print("=" * 60)
        print(f"\n模型已保存到: {self.config.training.output_dir}")
        print("\nDPO 训练优势：")
        print("  1. 无需单独训练奖励模型")
        print("  2. 直接从偏好数据学习")
        print("  3. 比 PPO 更稳定、更高效")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="DPO 训练（支持多模态）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(BACKEND_ROOT / "configs" / "rlhf_config.yaml"),
        help="配置文件路径"
    )
    parser.add_argument(
        "--no-lora",
        action="store_true",
        help="不使用 LoRA"
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="DPO beta 参数（覆盖配置文件）"
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        default=None,
        choices=["sigmoid", "hinge", "ipo", "kto_pair"],
        help="DPO 损失函数类型（覆盖配置文件）"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录（覆盖配置文件）"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 覆盖输出目录
    if args.output_dir:
        config.training.output_dir = args.output_dir
    
    # 准备 DPO 覆盖配置
    dpo_override = {}
    if args.beta is not None:
        dpo_override["beta"] = args.beta
    if args.loss_type is not None:
        dpo_override["loss_type"] = args.loss_type
    
    # 创建训练器并训练
    trainer = DPOTrainerWrapper(config, dpo_config=dpo_override if dpo_override else None)
    trainer.load_model(use_lora=not args.no_lora)
    trainer.train()


if __name__ == "__main__":
    main()
