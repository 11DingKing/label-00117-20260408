"""
集成测试
测试各模块之间的协作
"""

import json
import pytest
from pathlib import Path

try:
    from data_processing import DataCleaner, FormatConverter, DataAugmentor
    from fine_tuning.trainer_config import TrainerConfig, load_config, save_config
    from utils.logger import setup_logger, TrainingLogger
    HAS_ALL_MODULES = True
except ImportError:
    HAS_ALL_MODULES = False


pytestmark = pytest.mark.skipif(
    not HAS_ALL_MODULES,
    reason="集成测试依赖未安装"
)


class TestDataPipelineIntegration:
    """数据处理管道集成测试"""
    
    def test_full_data_pipeline(self, temp_dir, sample_sharegpt_data):
        """测试完整数据处理流程"""
        # 1. 保存原始数据
        raw_file = temp_dir / "raw.json"
        with open(raw_file, "w", encoding="utf-8") as f:
            json.dump(sample_sharegpt_data, f)
        
        # 2. 格式转换
        converted = FormatConverter.from_sharegpt(sample_sharegpt_data)
        
        # 3. 数据清洗
        cleaner = DataCleaner(min_text_length=1)
        cleaned = cleaner.clean_dataset(converted)
        
        # 4. 数据增强
        augmentor = DataAugmentor(image_augment=False, text_augment=False)
        augmented = augmentor.augment_dataset(cleaned, num_augmentations=1)
        
        # 5. 保存处理后的数据
        processed_file = temp_dir / "processed.json"
        with open(processed_file, "w", encoding="utf-8") as f:
            json.dump(augmented, f, ensure_ascii=False)
        
        # 验证
        assert processed_file.exists()
        with open(processed_file, "r", encoding="utf-8") as f:
            final_data = json.load(f)
        
        assert len(final_data) == len(sample_sharegpt_data) * 2  # 原始 + 增强
    
    def test_format_conversion_chain(self, sample_alpaca_data):
        """测试格式转换链"""
        # Alpaca -> Qwen
        qwen_data = FormatConverter.from_alpaca(sample_alpaca_data)
        
        # 验证转换结果
        assert len(qwen_data) == len(sample_alpaca_data)
        assert "conversations" in qwen_data[0]
        
        # 清洗转换后的数据
        cleaner = DataCleaner(min_text_length=1)
        cleaned = cleaner.clean_dataset(qwen_data)
        
        assert len(cleaned) == len(qwen_data)


class TestConfigIntegration:
    """配置集成测试"""
    
    def test_config_save_load_cycle(self, temp_dir):
        """测试配置保存加载循环"""
        # 创建配置
        config = TrainerConfig()
        config.model.name = "test/model"
        config.training.num_train_epochs = 10
        config.training.learning_rate = 5e-5
        
        # 保存
        config_file = temp_dir / "test_config.yaml"
        save_config(config, config_file)
        
        # 加载
        loaded = load_config(config_file)
        
        # 验证
        assert loaded.model.name == "test/model"
        assert loaded.training.num_train_epochs == 10
        assert loaded.training.learning_rate == 5e-5
    
    def test_config_with_data_paths(self, temp_dir, sample_conversation_data):
        """测试配置与数据路径"""
        # 创建数据文件
        train_file = temp_dir / "train.json"
        eval_file = temp_dir / "eval.json"
        
        with open(train_file, "w", encoding="utf-8") as f:
            json.dump(sample_conversation_data, f)
        
        with open(eval_file, "w", encoding="utf-8") as f:
            json.dump(sample_conversation_data[:1], f)
        
        # 创建配置
        config = TrainerConfig()
        config.data.train_file = str(train_file)
        config.data.eval_file = str(eval_file)
        
        # 验证文件存在
        assert Path(config.data.train_file).exists()
        assert Path(config.data.eval_file).exists()


class TestLoggerIntegration:
    """日志集成测试"""
    
    def test_logger_with_training_simulation(self, temp_dir):
        """测试训练模拟中的日志"""
        # 设置日志
        training_logger = TrainingLogger(
            name="integration_test",
            log_dir=str(temp_dir)
        )
        
        # 模拟训练循环
        for epoch in range(2):
            for step in range(5):
                loss = 1.0 - (epoch * 5 + step) * 0.05
                training_logger.log_step({
                    "loss": loss,
                    "learning_rate": 1e-4
                })
            
            training_logger.log_epoch(epoch + 1, {"avg_loss": loss})
        
        # 模拟评估
        training_logger.log_eval({"accuracy": 0.95})
        
        # 模拟保存
        training_logger.log_model_saved(str(temp_dir / "model"))
        
        # 验证
        assert training_logger.step == 10
        assert training_logger.epoch == 2
        
        # 验证 metrics 文件
        metrics_file = temp_dir / "integration_test_metrics.jsonl"
        assert metrics_file.exists()
        
        with open(metrics_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        assert len(lines) == 10
    
    def test_multiple_loggers(self, temp_dir):
        """测试多个日志记录器"""
        logger1 = setup_logger(
            name="logger1",
            log_dir=str(temp_dir),
            file_output=True
        )
        
        logger2 = setup_logger(
            name="logger2",
            log_dir=str(temp_dir),
            file_output=True
        )
        
        logger1.info("Message from logger1")
        logger2.info("Message from logger2")
        
        # 验证各自的日志文件
        assert (temp_dir / "logger1.log").exists()
        assert (temp_dir / "logger2.log").exists()


class TestEndToEndWorkflow:
    """端到端工作流测试"""
    
    def test_complete_workflow(self, temp_dir, sample_sharegpt_data):
        """测试完整工作流程"""
        # 1. 设置日志
        logger = setup_logger(
            name="e2e_test",
            log_dir=str(temp_dir),
            file_output=True
        )
        logger.info("开始端到端测试")
        
        # 2. 准备数据
        raw_file = temp_dir / "raw_data.json"
        with open(raw_file, "w", encoding="utf-8") as f:
            json.dump(sample_sharegpt_data, f)
        logger.info(f"保存原始数据: {raw_file}")
        
        # 3. 格式转换
        converted = FormatConverter.from_sharegpt(sample_sharegpt_data)
        logger.info(f"格式转换完成: {len(converted)} 条")
        
        # 4. 数据清洗
        cleaner = DataCleaner(min_text_length=1)
        cleaned = cleaner.clean_dataset(converted)
        logger.info(f"数据清洗完成: {len(cleaned)} 条")
        
        # 5. 保存处理后的数据
        processed_dir = temp_dir / "processed"
        processed_dir.mkdir()
        
        train_file = processed_dir / "train.json"
        with open(train_file, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, ensure_ascii=False)
        logger.info(f"保存训练数据: {train_file}")
        
        # 6. 创建配置
        config = TrainerConfig()
        config.data.train_file = str(train_file)
        config.training.output_dir = str(temp_dir / "outputs")
        
        config_file = temp_dir / "config.yaml"
        save_config(config, config_file)
        logger.info(f"保存配置: {config_file}")
        
        # 7. 验证配置可以加载
        loaded_config = load_config(config_file)
        assert loaded_config.data.train_file == str(train_file)
        logger.info("配置验证通过")
        
        # 8. 验证日志文件
        log_file = temp_dir / "e2e_test.log"
        assert log_file.exists()
        
        with open(log_file, "r", encoding="utf-8") as f:
            log_content = f.read()
        
        assert "开始端到端测试" in log_content
        assert "格式转换完成" in log_content
        assert "数据清洗完成" in log_content
