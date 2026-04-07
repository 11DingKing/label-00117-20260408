"""
多模态数据集加载器
支持图文对、视频文本等多种数据格式
支持多种模型的图像标记格式（Qwen2-VL、LLaVA 等）
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import AutoProcessor

logger = logging.getLogger(__name__)


# 不同模型的图像标记格式配置
IMAGE_TOKEN_FORMATS = {
    # Qwen2-VL 系列：使用 processor 自动处理，不需要手动添加标记
    "qwen2-vl": {
        "token": None,  # Qwen2-VL 的 processor 会自动处理图像
        "format": "auto",  # 自动模式，依赖 processor
    },
    "qwen-vl": {
        "token": None,
        "format": "auto",
    },
    # LLaVA 系列
    "llava": {
        "token": "<image>",
        "format": "{token}\n{content}",
    },
    # InternVL 系列
    "internvl": {
        "token": "<image>",
        "format": "{token}\n{content}",
    },
    # 默认格式（兼容大多数模型）
    "default": {
        "token": "<image>",
        "format": "{token}\n{content}",
    },
}


def detect_model_type(processor: AutoProcessor) -> str:
    """
    根据 processor 检测模型类型
    
    Args:
        processor: 模型处理器
        
    Returns:
        模型类型标识
    """
    # 尝试从 processor 的类名或配置中检测模型类型
    processor_class = processor.__class__.__name__.lower()
    
    if "qwen2vl" in processor_class or "qwen2_vl" in processor_class:
        return "qwen2-vl"
    elif "qwen" in processor_class:
        return "qwen-vl"
    elif "llava" in processor_class:
        return "llava"
    elif "internvl" in processor_class:
        return "internvl"
    
    # 尝试从 tokenizer 的特殊 token 检测
    if hasattr(processor, 'tokenizer'):
        tokenizer = processor.tokenizer
        if hasattr(tokenizer, 'added_tokens_encoder'):
            tokens = tokenizer.added_tokens_encoder
            if '<|vision_start|>' in tokens or '<|image_pad|>' in tokens:
                return "qwen2-vl"
    
    return "default"


class MultiModalDataset(Dataset):
    """
    多模态数据集类
    支持图像-文本对话数据
    自动适配不同模型的图像标记格式
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        processor: AutoProcessor,
        max_length: int = 2048,
        image_size: int = 448,
        image_dir: Optional[str] = None,
        model_type: Optional[str] = None,
    ):
        """
        初始化数据集
        
        Args:
            data_path: 数据文件路径 (JSON 格式)
            processor: 模型处理器
            max_length: 最大序列长度
            image_size: 图像尺寸
            image_dir: 图像目录 (如果数据中使用相对路径)
            model_type: 模型类型 (可选，自动检测: qwen2-vl, llava, internvl, default)
        """
        self.data_path = Path(data_path)
        self.processor = processor
        self.max_length = max_length
        self.image_size = image_size
        self.image_dir = Path(image_dir) if image_dir else self.data_path.parent
        
        # 检测或设置模型类型
        self.model_type = model_type or detect_model_type(processor)
        self.image_config = IMAGE_TOKEN_FORMATS.get(self.model_type, IMAGE_TOKEN_FORMATS["default"])
        
        logger.info(f"检测到模型类型: {self.model_type}")
        logger.info(f"图像标记配置: {self.image_config}")
        
        # 加载数据
        self.data = self._load_data()
        logger.info(f"加载了 {len(self.data)} 条数据")
    
    def _load_data(self) -> List[Dict]:
        """加载 JSON 数据"""
        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    
    def _load_image(self, image_path: str) -> Optional[Image.Image]:
        """加载图像"""
        try:
            # 处理相对路径和绝对路径
            if not Path(image_path).is_absolute():
                image_path = self.image_dir / image_path
            
            image = Image.open(image_path).convert('RGB')
            return image
        except Exception as e:
            logger.warning(f"无法加载图像 {image_path}: {e}")
            return None
    
    def _format_conversation(self, item: Dict) -> Dict[str, Any]:
        """
        格式化对话数据为模型输入格式
        根据模型类型自动适配图像标记格式
        
        支持的数据格式:
        {
            "image": "path/to/image.jpg",
            "conversations": [
                {"role": "user", "content": "描述这张图片"},
                {"role": "assistant", "content": "这是一张..."}
            ]
        }
        """
        messages = []
        images = []
        
        # 处理图像
        if "image" in item:
            image = self._load_image(item["image"])
            if image:
                images.append(image)
        
        # 处理对话
        for conv in item.get("conversations", []):
            role = conv.get("role", "user")
            content = conv.get("content", "")
            
            # 如果是用户消息且有图像，根据模型类型添加图像标记
            if role == "user" and images:
                content = self._add_image_token(content, images)
            
            messages.append({
                "role": role,
                "content": content
            })
        
        return {
            "messages": messages,
            "images": images if images else None
        }
    
    def _add_image_token(self, content: str, images: List[Image.Image]) -> str:
        """
        根据模型类型添加图像标记
        
        Args:
            content: 原始文本内容
            images: 图像列表
            
        Returns:
            添加图像标记后的内容
        """
        # Qwen2-VL 使用自动模式，processor 会自动处理图像
        if self.image_config["format"] == "auto":
            # Qwen2-VL 不需要手动添加图像标记
            # processor 在处理时会自动插入视觉 token
            return content
        
        # 其他模型需要手动添加图像标记
        token = self.image_config["token"]
        if token and token not in content:
            format_str = self.image_config["format"]
            content = format_str.format(token=token, content=content)
        
        return content
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取单条数据"""
        item = self.data[idx]
        formatted = self._format_conversation(item)
        
        # 使用 processor 处理
        try:
            # 构建文本
            text = self.processor.apply_chat_template(
                formatted["messages"],
                tokenize=False,
                add_generation_prompt=False
            )
            
            # 处理输入
            if formatted["images"]:
                inputs = self.processor(
                    text=text,
                    images=formatted["images"],
                    return_tensors="pt",
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length"
                )
            else:
                inputs = self.processor(
                    text=text,
                    return_tensors="pt",
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length"
                )
            
            # 移除 batch 维度
            return {k: v.squeeze(0) for k, v in inputs.items()}
            
        except Exception as e:
            logger.error(f"处理数据 {idx} 时出错: {e}")
            raise


def load_dataset_from_json(
    json_path: str,
    processor: AutoProcessor,
    **kwargs
) -> MultiModalDataset:
    """
    从 JSON 文件加载数据集的便捷函数
    
    Args:
        json_path: JSON 文件路径
        processor: 模型处理器
        **kwargs: 传递给 MultiModalDataset 的其他参数
    
    Returns:
        MultiModalDataset 实例
    """
    return MultiModalDataset(
        data_path=json_path,
        processor=processor,
        **kwargs
    )


class PreferenceDataset(Dataset):
    """
    偏好数据集类 (用于 RLHF/DPO 训练)
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        processor: AutoProcessor,
        max_length: int = 2048,
        max_prompt_length: int = 1024,
    ):
        """
        初始化偏好数据集
        
        数据格式:
        {
            "prompt": "用户问题",
            "chosen": "好的回答",
            "rejected": "差的回答",
            "image": "可选的图像路径"
        }
        """
        self.data_path = Path(data_path)
        self.processor = processor
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        logger.info(f"加载了 {len(self.data)} 条偏好数据")
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """获取单条偏好数据"""
        item = self.data[idx]
        
        return {
            "prompt": item["prompt"],
            "chosen": item["chosen"],
            "rejected": item["rejected"],
            "image": item.get("image"),
        }
