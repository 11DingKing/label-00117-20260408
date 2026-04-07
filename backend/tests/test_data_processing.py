"""
数据处理模块测试
"""

import json
import pytest
from pathlib import Path

# 延迟导入以支持部分测试
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from data_processing.data_cleaner import DataCleaner
    from data_processing.data_augmentation import DataAugmentor
    from data_processing.format_converter import FormatConverter
    HAS_DATA_PROCESSING = True
except ImportError:
    HAS_DATA_PROCESSING = False


pytestmark = pytest.mark.skipif(
    not HAS_DATA_PROCESSING,
    reason="数据处理模块依赖未安装"
)


class TestDataCleaner:
    """数据清洗器测试"""
    
    def test_init_default(self):
        """测试默认初始化"""
        cleaner = DataCleaner()
        assert cleaner.min_text_length == 10
        assert cleaner.max_text_length == 10000
        assert cleaner.remove_urls is True
        assert cleaner.remove_html is True
    
    def test_init_custom(self):
        """测试自定义初始化"""
        cleaner = DataCleaner(
            min_text_length=5,
            max_text_length=1000,
            remove_urls=False
        )
        assert cleaner.min_text_length == 5
        assert cleaner.max_text_length == 1000
        assert cleaner.remove_urls is False
    
    def test_clean_text_remove_url(self):
        """测试移除 URL"""
        cleaner = DataCleaner(remove_urls=True)
        text = "访问 https://example.com 获取更多信息"
        cleaned = cleaner.clean_text(text)
        assert "https://example.com" not in cleaned
        assert "访问" in cleaned
    
    def test_clean_text_keep_url(self):
        """测试保留 URL"""
        cleaner = DataCleaner(remove_urls=False)
        text = "访问 https://example.com 获取更多信息"
        cleaned = cleaner.clean_text(text)
        assert "https://example.com" in cleaned
    
    def test_clean_text_remove_html(self):
        """测试移除 HTML 标签"""
        cleaner = DataCleaner(remove_html=True)
        text = "这是<b>加粗</b>文本和<a href='#'>链接</a>"
        cleaned = cleaner.clean_text(text)
        assert "<b>" not in cleaned
        assert "</b>" not in cleaned
        assert "<a" not in cleaned
        assert "加粗" in cleaned
    
    def test_clean_text_normalize_whitespace(self):
        """测试规范化空白字符"""
        cleaner = DataCleaner(normalize_whitespace=True)
        text = "这是   多个    空格的   文本"
        cleaned = cleaner.clean_text(text)
        assert "   " not in cleaned
    
    def test_clean_text_empty(self):
        """测试空文本"""
        cleaner = DataCleaner()
        assert cleaner.clean_text("") == ""
        assert cleaner.clean_text(None) == ""
    
    def test_validate_text_valid(self):
        """测试有效文本验证"""
        cleaner = DataCleaner(min_text_length=5, max_text_length=100)
        assert cleaner.validate_text("这是一段有效的文本") is True
    
    def test_validate_text_too_short(self):
        """测试过短文本"""
        cleaner = DataCleaner(min_text_length=10)
        assert cleaner.validate_text("短") is False
    
    def test_validate_text_too_long(self):
        """测试过长文本"""
        cleaner = DataCleaner(max_text_length=10)
        assert cleaner.validate_text("这是一段超过十个字符的文本") is False
    
    def test_clean_conversation(self, sample_conversation_data):
        """测试清洗对话数据"""
        cleaner = DataCleaner(min_text_length=1)
        conversations = sample_conversation_data[0]["conversations"]
        cleaned = cleaner.clean_conversation(conversations)
        assert len(cleaned) == 2
        assert cleaned[0]["role"] == "user"
        assert cleaned[1]["role"] == "assistant"
    
    def test_clean_dataset(self, sample_conversation_data):
        """测试清洗数据集"""
        cleaner = DataCleaner(min_text_length=1)
        cleaned = cleaner.clean_dataset(sample_conversation_data)
        assert len(cleaned) == 2


class TestDataAugmentor:
    """数据增强器测试"""
    
    def test_init_default(self):
        """测试默认初始化"""
        augmentor = DataAugmentor()
        assert augmentor.image_augment is True
        assert augmentor.text_augment is False
        assert augmentor.augment_prob == 0.5
    
    def test_init_custom(self):
        """测试自定义初始化"""
        augmentor = DataAugmentor(
            image_augment=False,
            text_augment=True,
            augment_prob=0.8
        )
        assert augmentor.image_augment is False
        assert augmentor.text_augment is True
        assert augmentor.augment_prob == 0.8
    
    def test_augment_image(self, temp_dir):
        """测试图像增强"""
        augmentor = DataAugmentor(image_augment=True, augment_prob=1.0)
        
        # 创建测试图像
        image = Image.new('RGB', (100, 100), color='red')
        
        # 增强图像
        augmented = augmentor.augment_image(image, operations=['brightness'])
        
        assert augmented is not None
        assert augmented.size == image.size
    
    def test_augment_image_disabled(self):
        """测试禁用图像增强"""
        augmentor = DataAugmentor(image_augment=False)
        image = Image.new('RGB', (100, 100), color='red')
        
        augmented = augmentor.augment_image(image)
        # 应该返回原图
        assert augmented == image
    
    def test_augment_text(self):
        """测试文本增强"""
        augmentor = DataAugmentor(text_augment=True)
        text = "这是一段测试文本"
        
        augmented = augmentor.augment_text(text)
        assert augmented is not None
    
    def test_augment_text_disabled(self):
        """测试禁用文本增强"""
        augmentor = DataAugmentor(text_augment=False)
        text = "这是一段测试文本"
        
        augmented = augmentor.augment_text(text)
        assert augmented == text
    
    def test_augment_dataset(self, sample_conversation_data):
        """测试数据集增强"""
        augmentor = DataAugmentor(image_augment=False, text_augment=False)
        
        augmented = augmentor.augment_dataset(
            sample_conversation_data,
            num_augmentations=1
        )
        
        # 原始数据 + 增强数据
        assert len(augmented) == len(sample_conversation_data) * 2


class TestFormatConverter:
    """格式转换器测试"""
    
    def test_from_sharegpt(self, sample_sharegpt_data):
        """测试 ShareGPT 格式转换"""
        converted = FormatConverter.from_sharegpt(sample_sharegpt_data)
        
        assert len(converted) == 1
        assert "conversations" in converted[0]
        assert converted[0]["conversations"][0]["role"] == "user"
        assert converted[0]["conversations"][1]["role"] == "assistant"
    
    def test_from_alpaca(self, sample_alpaca_data):
        """测试 Alpaca 格式转换"""
        converted = FormatConverter.from_alpaca(sample_alpaca_data)
        
        assert len(converted) == 1
        assert "conversations" in converted[0]
        assert len(converted[0]["conversations"]) == 2
        assert "翻译以下句子" in converted[0]["conversations"][0]["content"]
        assert "Hello, world!" in converted[0]["conversations"][0]["content"]
    
    def test_from_openai(self):
        """测试 OpenAI 格式转换"""
        openai_data = [
            {
                "messages": [
                    {"role": "system", "content": "你是一个助手"},
                    {"role": "user", "content": "你好"},
                    {"role": "assistant", "content": "你好！"}
                ]
            }
        ]
        
        converted = FormatConverter.from_openai(openai_data)
        
        assert len(converted) == 1
        # system 消息应该被过滤
        assert len(converted[0]["conversations"]) == 2
    
    def test_convert_sharegpt_to_qwen(self, sample_sharegpt_data):
        """测试 ShareGPT 到 Qwen 格式转换"""
        converted = FormatConverter.convert(
            sample_sharegpt_data,
            source_format="sharegpt",
            target_format="qwen"
        )
        
        assert len(converted) == 1
        assert "conversations" in converted[0]
    
    def test_convert_alpaca_to_qwen(self, sample_alpaca_data):
        """测试 Alpaca 到 Qwen 格式转换"""
        converted = FormatConverter.convert(
            sample_alpaca_data,
            source_format="alpaca",
            target_format="qwen"
        )
        
        assert len(converted) == 1
    
    def test_convert_unsupported_format(self):
        """测试不支持的格式"""
        with pytest.raises(ValueError, match="不支持的源格式"):
            FormatConverter.convert([], source_format="unknown")
    
    def test_convert_file(self, temp_dir, sample_sharegpt_data):
        """测试文件格式转换"""
        input_file = temp_dir / "input.json"
        output_file = temp_dir / "output.json"
        
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(sample_sharegpt_data, f)
        
        FormatConverter.convert_file(
            input_file,
            output_file,
            source_format="sharegpt"
        )
        
        assert output_file.exists()
        
        with open(output_file, "r", encoding="utf-8") as f:
            converted = json.load(f)
        
        assert len(converted) == 1
    
    def test_to_preference_format(self, sample_preference_data):
        """测试转换为偏好格式"""
        converted = FormatConverter.to_preference_format(sample_preference_data)
        
        assert len(converted) == 2
        assert "prompt" in converted[0]
        assert "chosen" in converted[0]
        assert "rejected" in converted[0]
    
    def test_preserve_image_info(self):
        """测试保留图像信息"""
        data = [
            {
                "image": "test.jpg",
                "conversations": [
                    {"from": "human", "value": "描述图片"},
                    {"from": "gpt", "value": "这是一张图片"}
                ]
            }
        ]
        
        converted = FormatConverter.from_sharegpt(data)
        
        assert "image" in converted[0]
        assert converted[0]["image"] == "test.jpg"
