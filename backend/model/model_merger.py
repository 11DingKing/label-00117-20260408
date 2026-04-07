#!/usr/bin/env python3
"""
LoRA 权重合并工具
将 LoRA 权重合并到基础模型中
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import PeftModel

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LoRAMerger:
    """
    LoRA 权重合并器
    """
    
    def __init__(
        self,
        base_model_path: str,
        lora_path: str,
        output_path: str,
        torch_dtype: str = "bfloat16",
    ):
        """
        初始化合并器
        
        Args:
            base_model_path: 基础模型路径
            lora_path: LoRA 权重路径
            output_path: 输出路径
            torch_dtype: 数据类型
        """
        self.base_model_path = base_model_path
        self.lora_path = lora_path
        self.output_path = Path(output_path)
        self.torch_dtype = getattr(torch, torch_dtype, torch.bfloat16)
    
    def merge(self):
        """执行合并"""
        logger.info(f"加载基础模型: {self.base_model_path}")
        
        # 加载基础模型
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            torch_dtype=self.torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        
        # 加载处理器
        processor = AutoProcessor.from_pretrained(
            self.base_model_path,
            trust_remote_code=True,
        )
        
        logger.info(f"加载 LoRA 权重: {self.lora_path}")
        
        # 加载 LoRA 权重
        model = PeftModel.from_pretrained(
            base_model,
            self.lora_path,
            torch_dtype=self.torch_dtype,
        )
        
        logger.info("合并 LoRA 权重到基础模型...")
        
        # 合并权重
        merged_model = model.merge_and_unload()
        
        # 创建输出目录
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"保存合并后的模型到: {self.output_path}")
        
        # 保存模型
        merged_model.save_pretrained(
            str(self.output_path),
            safe_serialization=True,
        )
        
        # 保存处理器
        processor.save_pretrained(str(self.output_path))
        
        logger.info("合并完成!")
        
        return str(self.output_path)


def main():
    parser = argparse.ArgumentParser(description="LoRA 权重合并工具")
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="基础模型路径或 Hugging Face 模型 ID"
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        required=True,
        help="LoRA 权重路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="输出路径"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="数据类型"
    )
    
    args = parser.parse_args()
    
    merger = LoRAMerger(
        base_model_path=args.base_model,
        lora_path=args.lora_path,
        output_path=args.output,
        torch_dtype=args.dtype,
    )
    
    merger.merge()


if __name__ == "__main__":
    main()
