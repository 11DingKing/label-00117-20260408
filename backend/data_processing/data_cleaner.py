"""
数据清洗模块
提供文本和图像数据的清洗功能
"""

import re
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


class DataCleaner:
    """
    数据清洗器
    处理文本清洗、图像验证等任务
    """
    
    def __init__(
        self,
        min_text_length: int = 10,
        max_text_length: int = 10000,
        min_image_size: int = 64,
        max_image_size: int = 4096,
        remove_urls: bool = True,
        remove_html: bool = True,
        normalize_whitespace: bool = True,
    ):
        """
        初始化清洗器
        
        Args:
            min_text_length: 最小文本长度
            max_text_length: 最大文本长度
            min_image_size: 最小图像尺寸
            max_image_size: 最大图像尺寸
            remove_urls: 是否移除 URL
            remove_html: 是否移除 HTML 标签
            normalize_whitespace: 是否规范化空白字符
        """
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.min_image_size = min_image_size
        self.max_image_size = max_image_size
        self.remove_urls = remove_urls
        self.remove_html = remove_html
        self.normalize_whitespace = normalize_whitespace
        
        # 编译正则表达式
        self.url_pattern = re.compile(
            r'https?://\S+|www\.\S+'
        )
        self.html_pattern = re.compile(r'<[^>]+>')
        self.whitespace_pattern = re.compile(r'\s+')
    
    def clean_text(self, text: str) -> str:
        """
        清洗文本
        
        Args:
            text: 原始文本
            
        Returns:
            清洗后的文本
        """
        if not text:
            return ""
        
        # 移除 URL
        if self.remove_urls:
            text = self.url_pattern.sub('', text)
        
        # 移除 HTML 标签
        if self.remove_html:
            text = self.html_pattern.sub('', text)
        
        # 规范化空白字符
        if self.normalize_whitespace:
            text = self.whitespace_pattern.sub(' ', text)
            text = text.strip()
        
        return text
    
    def validate_text(self, text: str) -> bool:
        """
        验证文本是否有效
        
        Args:
            text: 待验证文本
            
        Returns:
            是否有效
        """
        if not text:
            return False
        
        length = len(text)
        return self.min_text_length <= length <= self.max_text_length
    
    def validate_image(self, image_path: str) -> bool:
        """
        验证图像是否有效
        
        Args:
            image_path: 图像路径
            
        Returns:
            是否有效
        """
        try:
            path = Path(image_path)
            if not path.exists():
                return False
            
            with Image.open(path) as img:
                width, height = img.size
                
                # 检查尺寸
                if width < self.min_image_size or height < self.min_image_size:
                    return False
                if width > self.max_image_size or height > self.max_image_size:
                    return False
                
                # 检查格式
                if img.format not in ['JPEG', 'PNG', 'WEBP', 'GIF']:
                    return False
                
                return True
                
        except Exception as e:
            logger.warning(f"图像验证失败 {image_path}: {e}")
            return False
    
    def clean_conversation(self, conversation: List[Dict]) -> List[Dict]:
        """
        清洗对话数据
        
        Args:
            conversation: 对话列表
            
        Returns:
            清洗后的对话列表
        """
        cleaned = []
        
        for turn in conversation:
            content = turn.get("content", "")
            cleaned_content = self.clean_text(content)
            
            if cleaned_content:
                cleaned.append({
                    "role": turn.get("role", "user"),
                    "content": cleaned_content
                })
        
        return cleaned
    
    def clean_dataset(
        self,
        data: List[Dict],
        image_dir: Optional[str] = None
    ) -> List[Dict]:
        """
        清洗整个数据集
        
        Args:
            data: 原始数据列表
            image_dir: 图像目录
            
        Returns:
            清洗后的数据列表
        """
        cleaned_data = []
        removed_count = 0
        
        for item in data:
            # 清洗对话
            if "conversations" in item:
                item["conversations"] = self.clean_conversation(
                    item["conversations"]
                )
                
                # 验证对话有效性
                if not item["conversations"]:
                    removed_count += 1
                    continue
            
            # 验证图像
            if "image" in item:
                image_path = item["image"]
                if image_dir:
                    image_path = str(Path(image_dir) / image_path)
                
                if not self.validate_image(image_path):
                    logger.warning(f"移除无效图像数据: {item.get('image')}")
                    removed_count += 1
                    continue
            
            cleaned_data.append(item)
        
        logger.info(f"数据清洗完成: 保留 {len(cleaned_data)} 条, 移除 {removed_count} 条")
        return cleaned_data
