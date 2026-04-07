#!/usr/bin/env python3
"""
DPO (Direct Preference Optimization) 训练脚本
直接偏好优化，无需训练奖励模型
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import DPOTrainer, DPOConfig
from datasets import Dataset

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from fine_tuning.trainer_config import load_config, TrainerConfig
from data_processing.dataset_loader import PreferenceDataset
from utils.logger import setup_logger

# 获取项目根目录（基于当前文件位置）
BACKEND_ROOT = Path(__file__).parent.parent.resolve()

# 配置日志（使用基于项目根目录的路径）
logger = setup_logger(name="dpo_trainer", log_dir=str(BACKEND_ROOT / "logs"))


class DPOTrainerWrapper:
    """
    DPO 训练器封装
    """
    
    def __init__(self, config: TrainerConfig):
        """
        初始化 DPO 训练器
        
        Args:
            config: 训练配置
        """
        self.config = config
        self.model = None
        self.ref_model = None
        self.processor = None
        self.train_dataset = None
        self.eval_dataset = None
        
        # 设置随机种子
        set_seed(config.seed)
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
    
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
            
            lora_config = LoraConfig(
                r=self.config.lora.r,
                lora_alpha=self.config.lora.lora_alpha,
                lora_dropout=self.config.lora.lora_dropout,
                target_modules=self.config.lora.target_modules,
                bias=self.config.lora.bias,
                task_type=TaskType.CAUSAL_LM,
            )
            
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
        
        logger.info("模型加载完成")
    
    def load_data(self):
        """加载偏好数据"""
        logger.info("加载偏好数据集...")
        
        # 加载训练数据
        train_path = self.config.data.train_file.replace("train.json", "preference_train.json")
        if Path(train_path).exists():
            preference_data = PreferenceDataset(
                data_path=train_path,
                processor=self.processor,
                max_length=self.config.data.max_length,
            )
            
            # 转换为 HuggingFace Dataset 格式
            self.train_dataset = Dataset.from_list([
                preference_data[i] for i in range(len(preference_data))
            ])
            logger.info(f"训练数据: {len(self.train_dataset)} 条")
        else:
            logger.warning(f"偏好训练数据不存在: {train_path}")
        
        # 加载评估数据
        eval_path = self.config.data.eval_file.replace("eval.json", "preference_eval.json")
        if Path(eval_path).exists():
            preference_data = PreferenceDataset(
                data_path=eval_path,
                processor=self.processor,
                max_length=self.config.data.max_length,
            )
            
            self.eval_dataset = Dataset.from_list([
                preference_data[i] for i in range(len(preference_data))
            ])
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
            gradient_checkpointing=self.config.training.gradient_checkpointing,
            report_to=self.config.training.report_to,
            beta=0.1,  # DPO temperature
            loss_type="sigmoid",
        )
        
        # 创建 DPO Trainer
        trainer = DPOTrainer(
            model=self.model,
            ref_model=self.ref_model,
            args=dpo_config,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            tokenizer=self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor,
        )
        
        # 开始训练
        logger.info("开始 DPO 训练...")
        trainer.train()
        
        # 保存模型
        logger.info(f"保存模型到: {self.config.training.output_dir}")
        trainer.save_model()
        
        logger.info("DPO 训练完成!")


def main():
    parser = argparse.ArgumentParser(description="DPO 训练")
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
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 创建训练器并训练
    trainer = DPOTrainerWrapper(config)
    trainer.load_model(use_lora=not args.no_lora)
    trainer.train()


if __name__ == "__main__":
    main()
