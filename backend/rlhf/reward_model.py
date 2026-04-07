#!/usr/bin/env python3
"""
奖励模型训练脚本
用于 RLHF 中的奖励建模

完整的 RLHF 流程：
1. 准备偏好数据 (preference_train.json)
2. 训练奖励模型 (本脚本)
3. 使用奖励模型进行 PPO 训练 (ppo_trainer.py)
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    set_seed,
    PreTrainedModel,
)
from datasets import Dataset

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from fine_tuning.trainer_config import load_config, TrainerConfig
from data_processing.dataset_loader import PreferenceDataset
from utils.logger import setup_logger

# 获取项目根目录
BACKEND_ROOT = Path(__file__).parent.parent.resolve()

# 配置日志
logger = setup_logger(name="reward_model", log_dir=str(BACKEND_ROOT / "logs"))


class RewardModelTrainer:
    """
    奖励模型训练器
    """
    
    def __init__(self, config: TrainerConfig):
        """
        初始化奖励模型训练器
        
        Args:
            config: 训练配置
        """
        self.config = config
        self.model = None
        self.processor = None
        self.train_dataset = None
        self.eval_dataset = None
        
        # 设置随机种子
        set_seed(config.seed)
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
    
    def load_model(self):
        """加载模型"""
        logger.info(f"加载奖励模型基座: {self.config.model.name}")
        
        torch_dtype = getattr(torch, self.config.model.torch_dtype, torch.bfloat16)
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            self.config.model.name,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 加载序列分类模型作为奖励模型
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.config.model.name,
            num_labels=1,  # 输出单个奖励分数
            torch_dtype=torch_dtype,
            device_map=self.config.model.device_map,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        logger.info("奖励模型加载完成")
    
    def prepare_data(self, data: PreferenceDataset) -> Dataset:
        """
        准备训练数据
        将偏好数据转换为奖励模型训练格式
        
        Args:
            data: 偏好数据集
            
        Returns:
            HuggingFace Dataset
        """
        processed_data = []
        
        for i in range(len(data)):
            item = data[i]
            prompt = item["prompt"]
            chosen = item["chosen"]
            rejected = item["rejected"]
            
            # 正样本 (chosen response)
            processed_data.append({
                "text": f"{prompt}\n{chosen}",
                "label": 1.0,
            })
            
            # 负样本 (rejected response)
            processed_data.append({
                "text": f"{prompt}\n{rejected}",
                "label": 0.0,
            })
        
        return Dataset.from_list(processed_data)
    
    def load_data(self):
        """加载偏好数据"""
        logger.info("加载偏好数据集...")
        
        # 训练数据
        train_path = self.config.data.train_file.replace("train.json", "preference_train.json")
        if Path(train_path).exists():
            preference_data = PreferenceDataset(
                data_path=train_path,
                processor=self.processor,
                max_length=self.config.data.max_length,
            )
            self.train_dataset = self.prepare_data(preference_data)
            logger.info(f"训练数据: {len(self.train_dataset)} 条")
        else:
            logger.warning(f"偏好训练数据不存在: {train_path}")
        
        # 评估数据
        eval_path = self.config.data.eval_file.replace("eval.json", "preference_eval.json")
        if Path(eval_path).exists():
            preference_data = PreferenceDataset(
                data_path=eval_path,
                processor=self.processor,
                max_length=self.config.data.max_length,
            )
            self.eval_dataset = self.prepare_data(preference_data)
            logger.info(f"评估数据: {len(self.eval_dataset)} 条")
    
    def tokenize_function(self, examples: Dict[str, Any]) -> Dict[str, Any]:
        """数据预处理函数"""
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=self.config.data.max_length,
            padding="max_length",
        )
    
    def train(self):
        """执行奖励模型训练"""
        if self.model is None:
            self.load_model()
        
        if self.train_dataset is None:
            self.load_data()
        
        if self.train_dataset is None:
            logger.error("没有训练数据，无法开始训练")
            return
        
        # 预处理数据
        tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
        
        tokenized_train = self.train_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=["text"],
        )
        
        tokenized_eval = None
        if self.eval_dataset:
            tokenized_eval = self.eval_dataset.map(
                self.tokenize_function,
                batched=True,
                remove_columns=["text"],
            )
        
        # 训练参数
        training_args = TrainingArguments(
            output_dir=f"{self.config.training.output_dir}/reward_model",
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
            eval_steps=self.config.training.eval_steps if tokenized_eval else None,
            evaluation_strategy="steps" if tokenized_eval else "no",
            save_total_limit=self.config.training.save_total_limit,
            bf16=self.config.training.bf16,
            report_to=self.config.training.report_to,
        )
        
        # 创建 Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
        )
        
        # 开始训练
        logger.info("开始奖励模型训练...")
        trainer.train()
        
        # 保存模型
        output_dir = f"{self.config.training.output_dir}/reward_model"
        logger.info(f"保存奖励模型到: {output_dir}")
        trainer.save_model()
        
        logger.info("奖励模型训练完成!")


def main():
    parser = argparse.ArgumentParser(description="奖励模型训练")
    parser.add_argument(
        "--config",
        type=str,
        default=str(BACKEND_ROOT / "configs" / "rlhf_config.yaml"),
        help="配置文件路径"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录（覆盖配置文件中的设置）"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 覆盖输出目录
    if args.output_dir:
        config.training.output_dir = args.output_dir
    
    # 创建训练器并训练
    trainer = RewardModelTrainer(config)
    trainer.train()
    
    # 打印后续步骤
    reward_model_path = f"{config.training.output_dir}/reward_model"
    print("\n" + "=" * 60)
    print("奖励模型训练完成！")
    print("=" * 60)
    print(f"\n奖励模型已保存到: {reward_model_path}")
    print("\n下一步：使用奖励模型进行 PPO 训练")
    print(f"  python rlhf/ppo_trainer.py --reward-model {reward_model_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
