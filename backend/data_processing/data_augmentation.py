"""
数据增强模块
提供图像和文本的增强策略
"""

import random
import logging
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter
import numpy as np

logger = logging.getLogger(__name__)


class DataAugmentor:
    """
    数据增强器
    支持图像增强和文本增强
    """
    
    def __init__(
        self,
        image_augment: bool = True,
        text_augment: bool = False,
        augment_prob: float = 0.5,
    ):
        """
        初始化增强器
        
        Args:
            image_augment: 是否启用图像增强
            text_augment: 是否启用文本增强
            augment_prob: 增强概率
        """
        self.image_augment = image_augment
        self.text_augment = text_augment
        self.augment_prob = augment_prob
    
    def augment_image(
        self,
        image: Image.Image,
        operations: Optional[List[str]] = None
    ) -> Image.Image:
        """
        图像增强
        
        Args:
            image: PIL 图像
            operations: 指定的增强操作列表
            
        Returns:
            增强后的图像
        """
        if not self.image_augment:
            return image
        
        if operations is None:
            operations = [
                'brightness', 'contrast', 'saturation',
                'rotation', 'flip', 'blur'
            ]
        
        augmented = image.copy()
        
        for op in operations:
            if random.random() > self.augment_prob:
                continue
            
            if op == 'brightness':
                factor = random.uniform(0.8, 1.2)
                enhancer = ImageEnhance.Brightness(augmented)
                augmented = enhancer.enhance(factor)
            
            elif op == 'contrast':
                factor = random.uniform(0.8, 1.2)
                enhancer = ImageEnhance.Contrast(augmented)
                augmented = enhancer.enhance(factor)
            
            elif op == 'saturation':
                factor = random.uniform(0.8, 1.2)
                enhancer = ImageEnhance.Color(augmented)
                augmented = enhancer.enhance(factor)
            
            elif op == 'rotation':
                angle = random.uniform(-15, 15)
                augmented = augmented.rotate(angle, expand=False, fillcolor=(255, 255, 255))
            
            elif op == 'flip':
                if random.random() > 0.5:
                    augmented = augmented.transpose(Image.FLIP_LEFT_RIGHT)
            
            elif op == 'blur':
                if random.random() > 0.7:  # 较低概率应用模糊
                    augmented = augmented.filter(ImageFilter.GaussianBlur(radius=1))
        
        return augmented
    
    def augment_text(self, text: str) -> str:
        """
        文本增强 (简单实现)
        
        Args:
            text: 原始文本
            
        Returns:
            增强后的文本
        """
        if not self.text_augment:
            return text
        
        # 这里可以添加更复杂的文本增强策略
        # 如同义词替换、随机删除、随机交换等
        return text
    
    def augment_sample(
        self,
        sample: Dict[str, Any],
        image_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        增强单个样本
        
        Args:
            sample: 数据样本
            image_dir: 图像目录
            
        Returns:
            增强后的样本
        """
        augmented = sample.copy()
        
        # 图像增强
        if "image" in sample and self.image_augment:
            image_path = sample["image"]
            if image_dir:
                image_path = str(Path(image_dir) / image_path)
            
            try:
                image = Image.open(image_path).convert('RGB')
                augmented_image = self.augment_image(image)
                # 注意：这里只返回增强后的图像对象，实际使用时需要保存
                augmented["_augmented_image"] = augmented_image
            except Exception as e:
                logger.warning(f"图像增强失败: {e}")
        
        # 文本增强
        if "conversations" in sample and self.text_augment:
            augmented_convs = []
            for conv in sample["conversations"]:
                augmented_conv = conv.copy()
                if conv.get("role") == "assistant":
                    augmented_conv["content"] = self.augment_text(conv["content"])
                augmented_convs.append(augmented_conv)
            augmented["conversations"] = augmented_convs
        
        return augmented
    
    def augment_dataset(
        self,
        data: List[Dict],
        num_augmentations: int = 1,
        image_dir: Optional[str] = None
    ) -> List[Dict]:
        """
        增强整个数据集
        
        Args:
            data: 原始数据列表
            num_augmentations: 每个样本的增强次数
            image_dir: 图像目录
            
        Returns:
            增强后的数据列表 (包含原始数据)
        """
        augmented_data = list(data)  # 保留原始数据
        
        for _ in range(num_augmentations):
            for sample in data:
                augmented = self.augment_sample(sample, image_dir)
                augmented_data.append(augmented)
        
        logger.info(f"数据增强完成: {len(data)} -> {len(augmented_data)} 条")
        return augmented_data
