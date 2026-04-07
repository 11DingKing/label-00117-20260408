"""
多模态数据整理器 (Data Collator)
用于处理变长的多模态数据批次，确保图像和文本张量正确对齐
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Union

import torch
from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


@dataclass
class MultiModalDataCollator:
    """
    多模态数据整理器
    
    处理包含图像和文本的变长数据批次：
    - 对文本序列进行动态 padding
    - 对图像张量进行 padding 或堆叠
    - 处理 attention mask 和 labels
    
    支持的模型：Qwen2-VL、LLaVA、InternVL 等
    """
    
    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"
    label_pad_token_id: int = -100
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        整理一个批次的数据
        
        Args:
            features: 数据样本列表，每个样本是一个字典
            
        Returns:
            整理后的批次数据字典
        """
        if not features:
            return {}
        
        # 分离不同类型的特征
        batch = {}
        
        # 获取所有键
        first_feature = features[0]
        all_keys = set(first_feature.keys())
        
        # 文本相关的键（需要 padding）
        text_keys = {'input_ids', 'attention_mask', 'labels', 'token_type_ids'}
        # 图像相关的键（需要特殊处理）
        image_keys = {'pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw'}
        
        # 处理文本特征
        text_features = []
        for feature in features:
            text_feature = {k: v for k, v in feature.items() if k in text_keys and v is not None}
            text_features.append(text_feature)
        
        if text_features and text_features[0]:
            # 使用 tokenizer 的 pad 方法处理文本
            padded_text = self._pad_text_features(text_features)
            batch.update(padded_text)
        
        # 处理图像特征
        for key in image_keys:
            if key in all_keys:
                image_tensors = [f[key] for f in features if key in f and f[key] is not None]
                if image_tensors:
                    batch[key] = self._collate_image_features(image_tensors, key)
        
        # 处理其他特征（直接堆叠或保留）
        other_keys = all_keys - text_keys - image_keys
        for key in other_keys:
            values = [f[key] for f in features if key in f and f[key] is not None]
            if values:
                batch[key] = self._collate_other_features(values, key)
        
        return batch
    
    def _pad_text_features(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        对文本特征进行 padding
        
        Args:
            features: 文本特征列表
            
        Returns:
            padding 后的文本特征字典
        """
        # 检查是否有 labels
        has_labels = 'labels' in features[0] and features[0]['labels'] is not None
        
        # 分离 labels（需要单独处理 padding）
        labels = None
        if has_labels:
            labels = [f.pop('labels') for f in features]
        
        # 使用 tokenizer 的 pad 方法
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )
        
        # 处理 labels（使用 label_pad_token_id 进行 padding）
        if has_labels and labels is not None:
            max_label_length = max(len(l) for l in labels)
            if self.pad_to_multiple_of is not None:
                max_label_length = (
                    (max_label_length + self.pad_to_multiple_of - 1)
                    // self.pad_to_multiple_of
                    * self.pad_to_multiple_of
                )
            
            padded_labels = []
            for label in labels:
                # 转换为 tensor
                if isinstance(label, torch.Tensor):
                    label = label.tolist()
                
                # Padding
                padding_length = max_label_length - len(label)
                padded_label = label + [self.label_pad_token_id] * padding_length
                padded_labels.append(padded_label)
            
            batch['labels'] = torch.tensor(padded_labels, dtype=torch.long)
        
        return batch
    
    def _collate_image_features(
        self, 
        tensors: List[torch.Tensor], 
        key: str
    ) -> torch.Tensor:
        """
        整理图像特征张量
        
        处理变长的图像张量（如不同分辨率的图像）
        
        Args:
            tensors: 图像张量列表
            key: 特征键名
            
        Returns:
            整理后的图像张量
        """
        if not tensors:
            return None
        
        # 检查张量维度
        first_tensor = tensors[0]
        
        # 如果所有张量形状相同，直接堆叠
        shapes = [t.shape for t in tensors]
        if all(s == shapes[0] for s in shapes):
            return torch.stack(tensors, dim=0)
        
        # 处理变长图像张量（如 Qwen2-VL 的动态分辨率）
        if key == 'pixel_values':
            return self._pad_pixel_values(tensors)
        elif key == 'image_grid_thw':
            # image_grid_thw 通常是 (num_images, 3) 的张量
            return self._pad_grid_thw(tensors)
        else:
            # 其他情况尝试拼接
            try:
                return torch.cat(tensors, dim=0)
            except RuntimeError:
                logger.warning(f"无法拼接 {key} 张量，返回列表")
                return tensors
    
    def _pad_pixel_values(self, tensors: List[torch.Tensor]) -> torch.Tensor:
        """
        对 pixel_values 进行 padding
        
        Args:
            tensors: pixel_values 张量列表
            
        Returns:
            padding 后的张量
        """
        # 获取最大尺寸
        max_dims = []
        ndim = tensors[0].ndim
        
        for dim in range(ndim):
            max_size = max(t.shape[dim] for t in tensors)
            max_dims.append(max_size)
        
        # Padding 每个张量
        padded_tensors = []
        for tensor in tensors:
            padding = []
            for dim in range(ndim - 1, -1, -1):
                pad_size = max_dims[dim] - tensor.shape[dim]
                padding.extend([0, pad_size])
            
            if any(p > 0 for p in padding):
                padded = torch.nn.functional.pad(tensor, padding, mode='constant', value=0)
            else:
                padded = tensor
            padded_tensors.append(padded)
        
        return torch.stack(padded_tensors, dim=0)
    
    def _pad_grid_thw(self, tensors: List[torch.Tensor]) -> torch.Tensor:
        """
        对 image_grid_thw 进行 padding
        
        Args:
            tensors: grid_thw 张量列表
            
        Returns:
            padding 后的张量
        """
        # 获取最大图像数量
        max_num_images = max(t.shape[0] for t in tensors)
        
        padded_tensors = []
        for tensor in tensors:
            if tensor.shape[0] < max_num_images:
                padding = torch.zeros(
                    max_num_images - tensor.shape[0], 
                    tensor.shape[1],
                    dtype=tensor.dtype,
                    device=tensor.device
                )
                tensor = torch.cat([tensor, padding], dim=0)
            padded_tensors.append(tensor)
        
        return torch.stack(padded_tensors, dim=0)
    
    def _collate_other_features(
        self, 
        values: List[Any], 
        key: str
    ) -> Any:
        """
        整理其他类型的特征
        
        Args:
            values: 特征值列表
            key: 特征键名
            
        Returns:
            整理后的特征
        """
        first_value = values[0]
        
        # 如果是张量，尝试堆叠
        if isinstance(first_value, torch.Tensor):
            try:
                return torch.stack(values, dim=0)
            except RuntimeError:
                return values
        
        # 如果是数值，转换为张量
        if isinstance(first_value, (int, float)):
            return torch.tensor(values)
        
        # 其他情况返回列表
        return values


def create_multimodal_collator(
    processor,
    max_length: int = 2048,
    padding: Union[bool, str] = True,
    label_pad_token_id: int = -100,
) -> MultiModalDataCollator:
    """
    创建多模态数据整理器的便捷函数
    
    Args:
        processor: 模型处理器（包含 tokenizer）
        max_length: 最大序列长度
        padding: padding 策略
        label_pad_token_id: labels 的 padding token id
        
    Returns:
        MultiModalDataCollator 实例
    """
    # 获取 tokenizer
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    
    return MultiModalDataCollator(
        tokenizer=tokenizer,
        padding=padding,
        max_length=max_length,
        label_pad_token_id=label_pad_token_id,
    )
