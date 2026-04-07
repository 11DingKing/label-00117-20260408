#!/usr/bin/env python3
"""
LoRA 微调训练脚本
支持 Qwen2-VL 等多模态大语言模型的参数高效微调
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
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from fine_tuning.trainer_config import load_config, TrainerConfig
from data_processing.dataset_loader import MultiModalDataset
from data_processing.data_collator import create_multimodal_collator
from utils.logger import setup_logger, TrainingLogger

# 获取项目根目录（基于当前文件位置）
BACKEND_ROOT = Path(__file__).parent.parent.resolve()

# 配置日志（使用基于项目根目录的路径）
logger = setup_logger(name="lora_finetune", log_dir=str(BACKEND_ROOT / "logs"))


class LoRATrainer:
    """
    LoRA 微调训练器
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
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
        
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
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
        
        # 构建模型加载参数
        model_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": self.config.model.device_map,
            "trust_remote_code": self.config.model.trust_remote_code,
        }
        
        # 检查是否启用量化
        use_quantization = self.config.model.load_in_4bit or self.config.model.load_in_8bit
        
        if self.config.model.load_in_4bit:
            logger.info("启用 4-bit 量化加载...")
            try:
                from transformers import BitsAndBytesConfig
                
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=getattr(torch, self.config.model.bnb_4bit_compute_dtype, torch.bfloat16),
                    bnb_4bit_quant_type=self.config.model.bnb_4bit_quant_type,
                    bnb_4bit_use_double_quant=self.config.model.bnb_4bit_use_double_quant,
                )
                model_kwargs["quantization_config"] = bnb_config
            except ImportError:
                logger.error("4-bit 量化需要安装 bitsandbytes: pip install bitsandbytes")
                raise
        elif self.config.model.load_in_8bit:
            logger.info("启用 8-bit 量化加载...")
            model_kwargs["load_in_8bit"] = True
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model.name,
            **model_kwargs
        )
        
        # 如果使用量化，需要准备模型进行 k-bit 训练
        if use_quantization:
            logger.info("准备量化模型进行训练...")
            self.model = prepare_model_for_kbit_training(self.model)
        
        # 启用梯度检查点
        if self.config.training.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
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
            self.model.print_trainable_parameters()
        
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
            logger.warning("请先准备训练数据")
        
        # 评估数据
        if Path(self.config.data.eval_file).exists():
            self.eval_dataset = MultiModalDataset(
                data_path=self.config.data.eval_file,
                processor=self.processor,
                max_length=self.config.data.max_length,
                image_size=self.config.data.image_size,
            )
            logger.info(f"评估数据: {len(self.eval_dataset)} 条")
        else:
            logger.warning(f"评估数据文件不存在: {self.config.data.eval_file}")
    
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
        logger.info("开始 LoRA 微调训练...")
        trainer.train()
        
        # 保存模型
        logger.info(f"保存模型到: {self.config.training.output_dir}")
        trainer.save_model()
        self.processor.save_pretrained(self.config.training.output_dir)
        
        logger.info("训练完成!")
    
    def save_lora_weights(self, output_dir: Optional[str] = None):
        """单独保存 LoRA 权重"""
        if output_dir is None:
            output_dir = self.config.training.output_dir
        
        output_path = Path(output_dir) / "lora_weights"
        output_path.mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(str(output_path))
        logger.info(f"LoRA 权重已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="LoRA 微调训练")
    parser.add_argument(
        "--config",
        type=str,
        default=str(BACKEND_ROOT / "configs" / "lora_config.yaml"),
        help="配置文件路径"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="从检查点恢复训练"
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 创建训练器并训练
    trainer = LoRATrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
