"""
日志系统测试
"""

import json
import logging
import pytest
from pathlib import Path

from utils.logger import (
    LoggerConfig,
    LoggerManager,
    setup_logger,
    get_logger,
    TrainingLogger,
    JsonFormatter,
    ColoredFormatter,
)


class TestLoggerConfig:
    """日志配置测试"""
    
    def test_default_values(self):
        """测试默认值"""
        config = LoggerConfig()
        assert config.name == "mllm"
        assert config.level == "INFO"
        assert config.log_dir == "./logs"
        assert config.console_output is True
        assert config.file_output is True
        assert config.json_format is False
    
    def test_custom_values(self):
        """测试自定义值"""
        config = LoggerConfig(
            name="custom",
            level="DEBUG",
            log_dir="./custom_logs",
            json_format=True
        )
        assert config.name == "custom"
        assert config.level == "DEBUG"
        assert config.log_dir == "./custom_logs"
        assert config.json_format is True


class TestJsonFormatter:
    """JSON 格式化器测试"""
    
    def test_format_basic(self):
        """测试基本格式化"""
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=10,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        output = formatter.format(record)
        data = json.loads(output)
        
        assert data["level"] == "INFO"
        assert data["message"] == "Test message"
        assert data["logger"] == "test"
        assert "timestamp" in data
    
    def test_format_with_exception(self):
        """测试包含异常的格式化"""
        formatter = JsonFormatter()
        
        try:
            raise ValueError("Test error")
        except ValueError:
            import sys
            exc_info = sys.exc_info()
        
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=10,
            msg="Error occurred",
            args=(),
            exc_info=exc_info
        )
        
        output = formatter.format(record)
        data = json.loads(output)
        
        assert "exception" in data
        assert "ValueError" in data["exception"]


class TestColoredFormatter:
    """彩色格式化器测试"""
    
    def test_format_info(self):
        """测试 INFO 级别格式化"""
        formatter = ColoredFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=10,
            msg="Test message",
            args=(),
            exc_info=None
        )
        
        output = formatter.format(record)
        # 应该包含颜色代码
        assert "\033[32m" in output  # Green for INFO
    
    def test_format_error(self):
        """测试 ERROR 级别格式化"""
        formatter = ColoredFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=10,
            msg="Error message",
            args=(),
            exc_info=None
        )
        
        output = formatter.format(record)
        assert "\033[31m" in output  # Red for ERROR


class TestLoggerManager:
    """日志管理器测试"""
    
    def test_singleton(self):
        """测试单例模式"""
        manager1 = LoggerManager()
        manager2 = LoggerManager()
        assert manager1 is manager2
    
    def test_setup(self, temp_dir):
        """测试初始化"""
        config = LoggerConfig(log_dir=str(temp_dir))
        LoggerManager.setup(config)
        
        assert LoggerManager._config is not None
        assert temp_dir.exists()
    
    def test_get_logger(self, temp_dir):
        """测试获取日志记录器"""
        config = LoggerConfig(
            name="test_logger",
            log_dir=str(temp_dir),
            file_output=False  # 禁用文件输出以简化测试
        )
        LoggerManager.setup(config)
        
        logger = LoggerManager.get_logger("test_logger")
        
        assert logger is not None
        assert logger.name == "test_logger"
    
    def test_get_logger_cached(self, temp_dir):
        """测试日志记录器缓存"""
        config = LoggerConfig(
            name="cached_logger",
            log_dir=str(temp_dir),
            file_output=False
        )
        LoggerManager.setup(config)
        
        logger1 = LoggerManager.get_logger("cached_logger")
        logger2 = LoggerManager.get_logger("cached_logger")
        
        assert logger1 is logger2


class TestSetupLogger:
    """setup_logger 函数测试"""
    
    def test_basic_setup(self, temp_dir):
        """测试基本设置"""
        logger = setup_logger(
            name="basic_test",
            log_dir=str(temp_dir),
            file_output=False
        )
        
        assert logger is not None
        assert logger.name == "basic_test"
    
    def test_setup_with_file_output(self, temp_dir):
        """测试文件输出"""
        logger = setup_logger(
            name="file_test",
            log_dir=str(temp_dir),
            file_output=True
        )
        
        logger.info("Test message")
        
        log_file = temp_dir / "file_test.log"
        assert log_file.exists()
    
    def test_setup_with_json_format(self, temp_dir):
        """测试 JSON 格式"""
        logger = setup_logger(
            name="json_test",
            log_dir=str(temp_dir),
            json_format=True,
            file_output=True
        )
        
        logger.info("JSON test message")
        
        log_file = temp_dir / "json_test.log"
        assert log_file.exists()
        
        with open(log_file, "r", encoding="utf-8") as f:
            content = f.read()
        
        # 验证是 JSON 格式
        data = json.loads(content.strip())
        assert data["message"] == "JSON test message"


class TestGetLogger:
    """get_logger 函数测试"""
    
    def test_get_default_logger(self, temp_dir):
        """测试获取默认日志记录器"""
        setup_logger(log_dir=str(temp_dir), file_output=False)
        logger = get_logger()
        
        assert logger is not None
    
    def test_get_named_logger(self, temp_dir):
        """测试获取命名日志记录器"""
        setup_logger(name="named", log_dir=str(temp_dir), file_output=False)
        logger = get_logger("named")
        
        assert logger.name == "named"


class TestTrainingLogger:
    """训练日志记录器测试"""
    
    def test_init(self, temp_dir):
        """测试初始化"""
        training_logger = TrainingLogger(
            name="training_test",
            log_dir=str(temp_dir)
        )
        
        assert training_logger.step == 0
        assert training_logger.epoch == 0
    
    def test_log_step(self, temp_dir):
        """测试记录训练步骤"""
        training_logger = TrainingLogger(
            name="step_test",
            log_dir=str(temp_dir)
        )
        
        training_logger.log_step({"loss": 0.5, "learning_rate": 1e-4})
        training_logger.log_step({"loss": 0.4, "learning_rate": 1e-4})
        
        assert training_logger.step == 2
        
        # 验证 metrics 文件
        metrics_file = temp_dir / "step_test_metrics.jsonl"
        assert metrics_file.exists()
        
        with open(metrics_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        assert len(lines) == 2
        
        first_metric = json.loads(lines[0])
        assert first_metric["step"] == 1
        assert first_metric["loss"] == 0.5
    
    def test_log_epoch(self, temp_dir):
        """测试记录 epoch"""
        training_logger = TrainingLogger(
            name="epoch_test",
            log_dir=str(temp_dir)
        )
        
        training_logger.log_epoch(1, {"avg_loss": 0.3})
        
        assert training_logger.epoch == 1
    
    def test_log_eval(self, temp_dir):
        """测试记录评估"""
        training_logger = TrainingLogger(
            name="eval_test",
            log_dir=str(temp_dir)
        )
        
        # 应该不抛出异常
        training_logger.log_eval({"accuracy": 0.95, "f1": 0.92})
    
    def test_log_model_saved(self, temp_dir):
        """测试记录模型保存"""
        training_logger = TrainingLogger(
            name="save_test",
            log_dir=str(temp_dir)
        )
        
        # 应该不抛出异常
        training_logger.log_model_saved("/path/to/model")
