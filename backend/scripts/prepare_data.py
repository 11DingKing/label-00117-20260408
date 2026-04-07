#!/usr/bin/env python3
"""
数据准备脚本
将原始数据转换为训练格式
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_processing import DataCleaner, FormatConverter, DataAugmentor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def prepare_data(
    input_file: str,
    output_dir: str,
    source_format: str = "sharegpt",
    train_ratio: float = 0.9,
    clean: bool = True,
    augment: bool = False,
    augment_times: int = 1,
):
    """
    准备训练数据
    
    Args:
        input_file: 输入文件路径
        output_dir: 输出目录
        source_format: 源数据格式
        train_ratio: 训练集比例
        clean: 是否清洗数据
        augment: 是否增强数据
        augment_times: 增强次数
    """
    input_path = Path(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 读取数据
    logger.info(f"读取数据: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"原始数据量: {len(data)} 条")
    
    # 格式转换
    if source_format != "qwen":
        logger.info(f"转换格式: {source_format} -> qwen")
        data = FormatConverter.convert(data, source_format)
    
    # 数据清洗
    if clean:
        logger.info("清洗数据...")
        cleaner = DataCleaner()
        data = cleaner.clean_dataset(data)
    
    # 数据增强
    if augment:
        logger.info(f"增强数据 (x{augment_times})...")
        augmentor = DataAugmentor(image_augment=True, text_augment=False)
        data = augmentor.augment_dataset(data, num_augmentations=augment_times)
    
    # 划分训练集和验证集
    split_idx = int(len(data) * train_ratio)
    train_data = data[:split_idx]
    eval_data = data[split_idx:]
    
    # 保存数据
    train_file = output_path / "train.json"
    eval_file = output_path / "eval.json"
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    
    with open(eval_file, 'w', encoding='utf-8') as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"训练数据: {len(train_data)} 条 -> {train_file}")
    logger.info(f"验证数据: {len(eval_data)} 条 -> {eval_file}")
    logger.info("数据准备完成!")


def main():
    parser = argparse.ArgumentParser(description="数据准备工具")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="输入数据文件"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./data/processed",
        help="输出目录"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="sharegpt",
        choices=["sharegpt", "alpaca", "openai", "llava", "qwen"],
        help="源数据格式"
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="训练集比例"
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="不清洗数据"
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="启用数据增强"
    )
    parser.add_argument(
        "--augment-times",
        type=int,
        default=1,
        help="增强次数"
    )
    
    args = parser.parse_args()
    
    prepare_data(
        input_file=args.input,
        output_dir=args.output,
        source_format=args.format,
        train_ratio=args.train_ratio,
        clean=not args.no_clean,
        augment=args.augment,
        augment_times=args.augment_times,
    )


if __name__ == "__main__":
    main()
