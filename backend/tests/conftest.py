"""
Pytest 配置和共享 fixtures
"""

import os
import sys
import json
import tempfile
import shutil
from pathlib import Path
from typing import Generator, Dict, Any

import pytest

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """项目根目录"""
    return Path(__file__).parent.parent


@pytest.fixture(scope="function")
def temp_dir() -> Generator[Path, None, None]:
    """临时目录 fixture"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture(scope="function")
def sample_conversation_data() -> list:
    """示例对话数据"""
    return [
        {
            "image": "test_image.jpg",
            "conversations": [
                {"role": "user", "content": "描述这张图片"},
                {"role": "assistant", "content": "这是一张测试图片，展示了美丽的风景。"}
            ]
        },
        {
            "conversations": [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
            ]
        }
    ]


@pytest.fixture(scope="function")
def sample_preference_data() -> list:
    """示例偏好数据"""
    return [
        {
            "prompt": "请描述这张图片",
            "chosen": "这是一张精美的风景照片，展示了蓝天白云和绿色的草地。",
            "rejected": "图片。",
            "image": "test_image.jpg"
        },
        {
            "prompt": "什么是机器学习？",
            "chosen": "机器学习是人工智能的一个分支，它使计算机能够从数据中学习并做出预测或决策，而无需明确编程。",
            "rejected": "不知道。"
        }
    ]


@pytest.fixture(scope="function")
def sample_sharegpt_data() -> list:
    """ShareGPT 格式数据"""
    return [
        {
            "conversations": [
                {"from": "human", "value": "你好"},
                {"from": "gpt", "value": "你好！"}
            ]
        }
    ]


@pytest.fixture(scope="function")
def sample_alpaca_data() -> list:
    """Alpaca 格式数据"""
    return [
        {
            "instruction": "翻译以下句子",
            "input": "Hello, world!",
            "output": "你好，世界！"
        }
    ]


@pytest.fixture(scope="function")
def sample_train_file(temp_dir: Path, sample_conversation_data: list) -> Path:
    """创建示例训练文件"""
    train_file = temp_dir / "train.json"
    with open(train_file, "w", encoding="utf-8") as f:
        json.dump(sample_conversation_data, f, ensure_ascii=False)
    return train_file


@pytest.fixture(scope="function")
def sample_preference_file(temp_dir: Path, sample_preference_data: list) -> Path:
    """创建示例偏好数据文件"""
    pref_file = temp_dir / "preference.json"
    with open(pref_file, "w", encoding="utf-8") as f:
        json.dump(sample_preference_data, f, ensure_ascii=False)
    return pref_file


@pytest.fixture(scope="function")
def sample_config_dict() -> Dict[str, Any]:
    """示例配置字典"""
    return {
        "model": {
            "name": "Qwen/Qwen2-VL-2B-Instruct",
            "trust_remote_code": True,
            "torch_dtype": "bfloat16",
            "device_map": "auto"
        },
        "lora": {
            "r": 64,
            "lora_alpha": 128,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj"],
            "bias": "none",
            "task_type": "CAUSAL_LM"
        },
        "training": {
            "output_dir": "./outputs/test",
            "num_train_epochs": 1,
            "per_device_train_batch_size": 2,
            "learning_rate": 2e-4
        },
        "data": {
            "train_file": "./data/train.json",
            "eval_file": "./data/eval.json",
            "max_length": 512
        },
        "seed": 42
    }


@pytest.fixture(scope="function")
def sample_config_file(temp_dir: Path, sample_config_dict: Dict[str, Any]) -> Path:
    """创建示例配置文件"""
    import yaml
    config_file = temp_dir / "config.yaml"
    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(sample_config_dict, f, default_flow_style=False)
    return config_file
