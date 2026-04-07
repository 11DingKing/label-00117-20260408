"""
训练配置模块测试
"""

import pytest
from pathlib import Path

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    from fine_tuning.trainer_config import (
        ModelConfig,
        LoRAConfig,
        TrainingConfig,
        DataConfig,
        TrainerConfig,
        load_config,
        save_config,
    )
    HAS_CONFIG = True
except ImportError:
    HAS_CONFIG = False


pytestmark = pytest.mark.skipif(
    not HAS_CONFIG or not HAS_YAML,
    reason="配置模块依赖未安装"
)


class TestModelConfig:
    """模型配置测试"""
    
    def test_default_values(self):
        """测试默认值"""
        config = ModelConfig()
        assert config.name == "Qwen/Qwen2-VL-2B-Instruct"
        assert config.trust_remote_code is True
        assert config.torch_dtype == "bfloat16"
        assert config.device_map == "auto"
    
    def test_custom_values(self):
        """测试自定义值"""
        config = ModelConfig(
            name="custom/model",
            torch_dtype="float16",
            device_map="cuda:0"
        )
        assert config.name == "custom/model"
        assert config.torch_dtype == "float16"
        assert config.device_map == "cuda:0"


class TestLoRAConfig:
    """LoRA 配置测试"""
    
    def test_default_values(self):
        """测试默认值"""
        config = LoRAConfig()
        assert config.r == 64
        assert config.lora_alpha == 128
        assert config.lora_dropout == 0.05
        assert "q_proj" in config.target_modules
        assert config.bias == "none"
        assert config.task_type == "CAUSAL_LM"
    
    def test_custom_values(self):
        """测试自定义值"""
        config = LoRAConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "v_proj"]
        )
        assert config.r == 32
        assert config.lora_alpha == 64
        assert len(config.target_modules) == 2


class TestTrainingConfig:
    """训练配置测试"""
    
    def test_default_values(self):
        """测试默认值"""
        config = TrainingConfig()
        assert config.output_dir == "./outputs"
        assert config.num_train_epochs == 3
        assert config.per_device_train_batch_size == 2
        assert config.learning_rate == 2e-4
        assert config.bf16 is True
        assert config.gradient_checkpointing is True
    
    def test_custom_values(self):
        """测试自定义值"""
        config = TrainingConfig(
            output_dir="./custom_output",
            num_train_epochs=5,
            learning_rate=1e-4
        )
        assert config.output_dir == "./custom_output"
        assert config.num_train_epochs == 5
        assert config.learning_rate == 1e-4


class TestDataConfig:
    """数据配置测试"""
    
    def test_default_values(self):
        """测试默认值"""
        config = DataConfig()
        assert config.train_file == "./data/processed/train.json"
        assert config.eval_file == "./data/processed/eval.json"
        assert config.max_length == 2048
        assert config.image_size == 448
    
    def test_custom_values(self):
        """测试自定义值"""
        config = DataConfig(
            train_file="./custom/train.json",
            max_length=1024
        )
        assert config.train_file == "./custom/train.json"
        assert config.max_length == 1024


class TestTrainerConfig:
    """完整训练配置测试"""
    
    def test_default_init(self):
        """测试默认初始化"""
        config = TrainerConfig()
        assert config.model is not None
        assert config.lora is not None
        assert config.training is not None
        assert config.data is not None
        assert config.seed == 42
    
    def test_from_dict(self, sample_config_dict):
        """测试从字典创建"""
        config = TrainerConfig.from_dict(sample_config_dict)
        
        assert config.model.name == "Qwen/Qwen2-VL-2B-Instruct"
        assert config.lora.r == 64
        assert config.training.output_dir == "./outputs/test"
        assert config.data.max_length == 512
        assert config.seed == 42
    
    def test_from_dict_without_lora(self, sample_config_dict):
        """测试不包含 LoRA 配置"""
        del sample_config_dict["lora"]
        config = TrainerConfig.from_dict(sample_config_dict)
        
        assert config.lora is None
    
    def test_to_dict(self):
        """测试转换为字典"""
        config = TrainerConfig()
        config_dict = config.to_dict()
        
        assert "model" in config_dict
        assert "training" in config_dict
        assert "data" in config_dict
        assert "lora" in config_dict
        assert "seed" in config_dict
    
    def test_to_dict_roundtrip(self, sample_config_dict):
        """测试字典往返转换"""
        config = TrainerConfig.from_dict(sample_config_dict)
        config_dict = config.to_dict()
        config2 = TrainerConfig.from_dict(config_dict)
        
        assert config.model.name == config2.model.name
        assert config.lora.r == config2.lora.r
        assert config.training.learning_rate == config2.training.learning_rate


class TestLoadSaveConfig:
    """配置加载保存测试"""
    
    def test_load_config(self, sample_config_file):
        """测试加载配置"""
        config = load_config(sample_config_file)
        
        assert config.model.name == "Qwen/Qwen2-VL-2B-Instruct"
        assert config.lora.r == 64
    
    def test_load_config_not_found(self, temp_dir):
        """测试加载不存在的配置"""
        with pytest.raises(FileNotFoundError):
            load_config(temp_dir / "nonexistent.yaml")
    
    def test_save_config(self, temp_dir):
        """测试保存配置"""
        config = TrainerConfig()
        config_file = temp_dir / "saved_config.yaml"
        
        save_config(config, config_file)
        
        assert config_file.exists()
        
        # 验证保存的内容
        with open(config_file, "r", encoding="utf-8") as f:
            saved_dict = yaml.safe_load(f)
        
        assert "model" in saved_dict
        assert "training" in saved_dict
    
    def test_save_load_roundtrip(self, temp_dir):
        """测试保存加载往返"""
        config = TrainerConfig()
        config.training.output_dir = "./test_output"
        config.training.num_train_epochs = 5
        
        config_file = temp_dir / "roundtrip.yaml"
        save_config(config, config_file)
        
        loaded_config = load_config(config_file)
        
        assert loaded_config.training.output_dir == "./test_output"
        assert loaded_config.training.num_train_epochs == 5
