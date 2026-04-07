#!/usr/bin/env python3
"""
全量微调训练脚本
支持 DeepSpeed 分布式训练
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    set_seed,
)

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from fine_tuning.trainer_config import load_config, TrainerConfig
from data_processing.dataset_loader import MultiModalDataset
from data_processing.data_collator import create_multimodal_collator
from utils.logger import setup_logger

# 获取项目根目录（基于当前文件位置）
BACKEND_ROOT = Path(__file__).parent.parent.resolve()

# 配置日志（使用基于项目根目录的路径）
logger = setup_logger(name="full_finetune", log_dir=str(BACKEND_ROOT / "logs"))


class FullFinetuneTrainer:
    """
    全量微调训练器
    """
    
    def __init__(self, config: TrainerConfig):
        """
        初始化训练器
        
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
        
        # 检查 GPU
        if not torch.cuda.is_available():
            logger.warning("未检测到 GPU，全量微调可能非常慢")
        else:
            gpu_count = torch.cuda.device_count()
            logger.info(f"检测到 {gpu_count} 个 GPU")
            for i in range(gpu_count):
                logger.info(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
                mem = torch.cuda.get_device_properties(i).total_memory / 1e9
                logger.info(f"    显存: {mem:.2f} GB")
    
    def load_model(self):
        """加载模型和处理器"""
        logger.info(f"加载模型: {self.config.model.name}")
        
        # 确定数据类型
        torch_dtype = getattr(torch, self.config.model.torch_dtype, torch.bfloat16)
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            self.config.model.name,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 加载模型 (全量微调不使用 device_map)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model.name,
            torch_dtype=torch_dtype,
            trust_remote_code=self.config.model.trust_remote_code,
        )
        
        # 启用梯度检查点以节省显存
        if self.config.training.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
        # 统计参数量
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"总参数量: {total_params / 1e9:.2f}B")
        logger.info(f"可训练参数量: {trainable_params / 1e9:.2f}B")
        
        logger.info("模型加载完成")
    
    def load_data(self):
        """加载训练和评估数据"""
        logger.info("加载数据集...")
        
        # 训练数据
        if Path(self.config.data.train_file).exists():
            self.train_dataset = MultiModalDataset(
                data_path=self.config.data.train_file,
                processor=self.processor,
                max_length=self.config.data.max_length,
                image_size=self.config.data.image_size,
            )
            logger.info(f"训练数据: {len(self.train_dataset)} 条")
        else:
            logger.warning(f"训练数据文件不存在: {self.config.data.train_file}")
        
        # 评估数据
        if Path(self.config.data.eval_file).exists():
            self.eval_dataset = MultiModalDataset(
                data_path=self.config.data.eval_file,
                processor=self.processor,
                max_length=self.config.data.max_length,
                image_size=self.config.data.image_size,
            )
            logger.info(f"评估数据: {len(self.eval_dataset)} 条")
    
    def train(self):
        """执行训练"""
        if self.model is None:
            self.load_model()
        
        if self.train_dataset is None:
            self.load_data()
        
        if self.train_dataset is None:
            logger.error("没有训练数据，无法开始训练")
            return
        
        # 配置训练参数
        training_args = TrainingArguments(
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
            fp16=self.config.training.fp16,
            bf16=self.config.training.bf16,
            gradient_checkpointing=self.config.training.gradient_checkpointing,
            dataloader_num_workers=self.config.training.dataloader_num_workers,
            remove_unused_columns=self.config.training.remove_unused_columns,
            report_to=self.config.training.report_to,
            seed=self.config.seed,
            deepspeed=self.config.training.deepspeed,  # DeepSpeed 配置
        )
        
        # 创建多模态数据整理器
        data_collator = create_multimodal_collator(
            processor=self.processor,
            max_length=self.config.data.max_length,
        )
        logger.info("使用多模态数据整理器处理变长图像和文本")
        
        # 创建 Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator,
        )
        
        # 开始训练
        logger.info("开始全量微调训练...")
        logger.info("注意: 全量微调需要大量显存，建议使用 DeepSpeed ZeRO-2/3")
        trainer.train()
        
        # 保存模型
        logger.info(f"保存模型到: {self.config.training.output_dir}")
        trainer.save_model()
        self.processor.save_pretrained(self.config.training.output_dir)
        
        logger.info("训练完成!")


def main():
    parser = argparse.ArgumentParser(description="全量微调训练")
    parser.add_argument(
        "--config",
        type=str,
        default=str(BACKEND_ROOT / "configs" / "full_finetune_config.yaml"),
        help="配置文件路径"
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="分布式训练的本地 rank"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 创建训练器并训练
    trainer = FullFinetuneTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
