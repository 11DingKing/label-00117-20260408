"""
日志系统模块
提供统一的日志配置和管理
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
import json


@dataclass
class LoggerConfig:
    """日志配置"""
    name: str = "mllm"
    level: str = "INFO"
    log_dir: str = "./logs"
    console_output: bool = True
    file_output: bool = True
    json_format: bool = False
    max_bytes: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5
    rotation: str = "size"  # size, time, none


class JsonFormatter(logging.Formatter):
    """JSON 格式化器"""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # 添加异常信息
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        # 添加额外字段
        if hasattr(record, "extra_data"):
            log_data["extra"] = record.extra_data
        
        return json.dumps(log_data, ensure_ascii=False)


class ColoredFormatter(logging.Formatter):
    """彩色控制台格式化器"""
    
    COLORS = {
        "DEBUG": "\033[36m",     # Cyan
        "INFO": "\033[32m",      # Green
        "WARNING": "\033[33m",   # Yellow
        "ERROR": "\033[31m",     # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"
    
    def format(self, record: logging.LogRecord) -> str:
        # 添加颜色
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        return super().format(record)


class LoggerManager:
    """日志管理器（单例模式）"""
    
    _instance = None
    _loggers: Dict[str, logging.Logger] = {}
    _config: Optional[LoggerConfig] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def setup(cls, config: Optional[LoggerConfig] = None) -> None:
        """初始化日志系统"""
        cls._config = config or LoggerConfig()
        
        # 创建日志目录
        log_dir = Path(cls._config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_logger(cls, name: Optional[str] = None) -> logging.Logger:
        """获取日志记录器"""
        if cls._config is None:
            cls.setup()
        
        logger_name = name or cls._config.name
        
        if logger_name in cls._loggers:
            return cls._loggers[logger_name]
        
        logger = logging.getLogger(logger_name)
        logger.setLevel(getattr(logging, cls._config.level.upper()))
        logger.handlers.clear()
        
        # 控制台处理器
        if cls._config.console_output:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.DEBUG)
            
            if cls._config.json_format:
                console_handler.setFormatter(JsonFormatter())
            else:
                formatter = ColoredFormatter(
                    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S"
                )
                console_handler.setFormatter(formatter)
            
            logger.addHandler(console_handler)
        
        # 文件处理器
        if cls._config.file_output:
            log_file = Path(cls._config.log_dir) / f"{logger_name}.log"
            
            if cls._config.rotation == "size":
                file_handler = RotatingFileHandler(
                    log_file,
                    maxBytes=cls._config.max_bytes,
                    backupCount=cls._config.backup_count,
                    encoding="utf-8"
                )
            elif cls._config.rotation == "time":
                file_handler = TimedRotatingFileHandler(
                    log_file,
                    when="midnight",
                    interval=1,
                    backupCount=cls._config.backup_count,
                    encoding="utf-8"
                )
            else:
                file_handler = logging.FileHandler(log_file, encoding="utf-8")
            
            file_handler.setLevel(logging.DEBUG)
            
            if cls._config.json_format:
                file_handler.setFormatter(JsonFormatter())
            else:
                file_formatter = logging.Formatter(
                    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S"
                )
                file_handler.setFormatter(file_formatter)
            
            logger.addHandler(file_handler)
        
        # 错误日志单独文件
        if cls._config.file_output:
            error_file = Path(cls._config.log_dir) / f"{logger_name}_error.log"
            error_handler = RotatingFileHandler(
                error_file,
                maxBytes=cls._config.max_bytes,
                backupCount=cls._config.backup_count,
                encoding="utf-8"
            )
            error_handler.setLevel(logging.ERROR)
            error_handler.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s\n%(exc_info)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            ))
            logger.addHandler(error_handler)
        
        cls._loggers[logger_name] = logger
        return logger


def setup_logger(
    name: str = "mllm",
    level: str = "INFO",
    log_dir: str = "./logs",
    console_output: bool = True,
    file_output: bool = True,
    json_format: bool = False,
) -> logging.Logger:
    """
    设置日志系统的便捷函数
    
    Args:
        name: 日志名称
        level: 日志级别
        log_dir: 日志目录
        console_output: 是否输出到控制台
        file_output: 是否输出到文件
        json_format: 是否使用 JSON 格式
        
    Returns:
        配置好的 Logger 实例
    """
    config = LoggerConfig(
        name=name,
        level=level,
        log_dir=log_dir,
        console_output=console_output,
        file_output=file_output,
        json_format=json_format,
    )
    LoggerManager.setup(config)
    return LoggerManager.get_logger(name)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    获取日志记录器
    
    Args:
        name: 日志名称，为 None 时使用默认名称
        
    Returns:
        Logger 实例
    """
    return LoggerManager.get_logger(name)


class TrainingLogger:
    """训练专用日志记录器"""
    
    def __init__(self, name: str = "training", log_dir: str = "./logs"):
        self.logger = setup_logger(name=name, log_dir=log_dir)
        self.metrics_file = Path(log_dir) / f"{name}_metrics.jsonl"
        self.step = 0
        self.epoch = 0
    
    def log_step(self, metrics: Dict[str, Any]) -> None:
        """记录训练步骤"""
        self.step += 1
        metrics["step"] = self.step
        metrics["epoch"] = self.epoch
        metrics["timestamp"] = datetime.now().isoformat()
        
        # 写入 metrics 文件
        with open(self.metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        
        # 日志输出
        loss = metrics.get("loss", "N/A")
        lr = metrics.get("learning_rate", "N/A")
        self.logger.info(f"Step {self.step} | Loss: {loss:.4f} | LR: {lr:.2e}")
    
    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """记录 epoch 结束"""
        self.epoch = epoch
        self.logger.info(f"Epoch {epoch} completed | Metrics: {metrics}")
    
    def log_eval(self, metrics: Dict[str, Any]) -> None:
        """记录评估结果"""
        self.logger.info(f"Evaluation | Metrics: {metrics}")
    
    def log_model_saved(self, path: str) -> None:
        """记录模型保存"""
        self.logger.info(f"Model saved to: {path}")
