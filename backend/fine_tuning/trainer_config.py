"""
训练配置管理模块
"""

import yaml
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union

logger = logging.getLogger(__name__)

# 获取 backend 根目录（基于当前文件位置）
_BACKEND_ROOT = Path(__file__).parent.parent.resolve()


def _get_default_path(relative_path: str) -> str:
    """获取基于 backend 根目录的默认路径"""
    return str(_BACKEND_ROOT / relative_path)


# ==================== 模型架构 LoRA 目标模块映射 ====================
# 不同模型架构的线性层命名不同，这里提供常见架构的映射

LORA_TARGET_MODULES_MAP: Dict[str, List[str]] = {
    # Qwen / Qwen2 系列 (包括 Qwen2-VL)
    "qwen": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    
    # LLaMA / LLaMA2 / LLaMA3 系列
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    
    # Mistral / Mixtral 系列
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    
    # Phi 系列
    "phi": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
    
    # GPT-2 / GPT-Neo / GPT-J
    "gpt2": ["c_attn", "c_proj", "c_fc"],
    "gpt_neo": ["q_proj", "k_proj", "v_proj", "out_proj", "c_fc", "c_proj"],
    "gptj": ["q_proj", "k_proj", "v_proj", "out_proj", "fc_in", "fc_out"],
    
    # BLOOM
    "bloom": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    
    # Falcon
    "falcon": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    
    # InternLM 系列
    "internlm": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    
    # ChatGLM 系列
    "chatglm": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    
    # Baichuan 系列
    "baichuan": ["W_pack", "o_proj", "gate_proj", "up_proj", "down_proj"],
    
    # Yi 系列
    "yi": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    
    # DeepSeek 系列
    "deepseek": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    
    # CLIP (视觉编码器)
    "clip": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    
    # ViT (Vision Transformer)
    "vit": ["query", "key", "value", "dense"],
    
    # SigLIP
    "siglip": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    
    # 默认 (通用 Transformer)
    "default": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def detect_model_architecture(model_name: str) -> str:
    """
    根据模型名称检测模型架构
    
    Args:
        model_name: 模型名称或路径
        
    Returns:
        架构类型字符串
    """
    model_name_lower = model_name.lower()
    
    # 按优先级匹配
    architecture_patterns = [
        ("qwen2-vl", "qwen2"),
        ("qwen2", "qwen2"),
        ("qwen-vl", "qwen"),
        ("qwen", "qwen"),
        ("llama-3", "llama"),
        ("llama3", "llama"),
        ("llama-2", "llama"),
        ("llama2", "llama"),
        ("llama", "llama"),
        ("mistral", "mistral"),
        ("mixtral", "mistral"),
        ("phi-3", "phi"),
        ("phi-2", "phi"),
        ("phi", "phi"),
        ("gpt-j", "gptj"),
        ("gptj", "gptj"),
        ("gpt-neo", "gpt_neo"),
        ("gpt2", "gpt2"),
        ("bloom", "bloom"),
        ("falcon", "falcon"),
        ("internlm", "internlm"),
        ("chatglm", "chatglm"),
        ("baichuan", "baichuan"),
        ("yi-", "yi"),
        ("deepseek", "deepseek"),
        ("clip", "clip"),
        ("vit", "vit"),
        ("siglip", "siglip"),
    ]
    
    for pattern, arch in architecture_patterns:
        if pattern in model_name_lower:
            logger.info(f"检测到模型架构: {arch} (模型: {model_name})")
            return arch
    
    logger.warning(f"未能识别模型架构，使用默认配置 (模型: {model_name})")
    return "default"


def get_lora_target_modules(
    model_name: str,
    architecture: Optional[str] = None,
    custom_modules: Optional[List[str]] = None
) -> List[str]:
    """
    获取 LoRA 目标模块列表
    
    Args:
        model_name: 模型名称或路径
        architecture: 手动指定架构类型（可选）
        custom_modules: 自定义模块列表（优先级最高）
        
    Returns:
        目标模块列表
    """
    # 自定义模块优先
    if custom_modules:
        logger.info(f"使用自定义 LoRA 目标模块: {custom_modules}")
        return custom_modules
    
    # 检测或使用指定架构
    arch = architecture or detect_model_architecture(model_name)
    
    # 获取对应架构的目标模块
    modules = LORA_TARGET_MODULES_MAP.get(arch, LORA_TARGET_MODULES_MAP["default"])
    logger.info(f"LoRA 目标模块 ({arch}): {modules}")
    
    return modules


@dataclass
class ModelConfig:
    """模型配置"""
    name: str = "Qwen/Qwen2-VL-2B-Instruct"
    trust_remote_code: bool = True
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"
    # 量化配置
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class LoRAConfig:
    """LoRA 配置"""
    r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    # target_modules 可以为 None，表示自动检测
    # 也可以指定 "auto" 字符串或具体模块列表
    target_modules: Optional[Union[List[str], str]] = None
    # 手动指定模型架构（可选，用于覆盖自动检测）
    model_architecture: Optional[str] = None
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    
    def get_target_modules(self, model_name: str) -> List[str]:
        """
        获取实际的目标模块列表
        
        Args:
            model_name: 模型名称，用于自动检测架构
            
        Returns:
            目标模块列表
        """
        if isinstance(self.target_modules, list) and self.target_modules:
            # 已指定具体模块列表
            return self.target_modules
        
        # 自动检测或使用指定架构
        return get_lora_target_modules(
            model_name=model_name,
            architecture=self.model_architecture,
            custom_modules=None
        )


@dataclass
class TrainingConfig:
    """训练配置"""
    output_dir: str = field(default_factory=lambda: _get_default_path("outputs"))
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    dataloader_num_workers: int = 4
    remove_unused_columns: bool = False
    report_to: str = "wandb"
    deepspeed: Optional[str] = None


@dataclass
class DataConfig:
    """数据配置"""
    train_file: str = field(default_factory=lambda: _get_default_path("data/processed/train.json"))
    eval_file: str = field(default_factory=lambda: _get_default_path("data/processed/eval.json"))
    max_length: int = 2048
    image_size: int = 448


@dataclass
class TrainerConfig:
    """完整训练配置"""
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: Optional[LoRAConfig] = field(default_factory=LoRAConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    seed: int = 42
    use_flash_attention: bool = False
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainerConfig":
        """从字典创建配置"""
        model_config = ModelConfig(**config_dict.get("model", {}))
        
        lora_config = None
        if "lora" in config_dict:
            lora_config = LoRAConfig(**config_dict["lora"])
        
        training_config = TrainingConfig(**config_dict.get("training", {}))
        data_config = DataConfig(**config_dict.get("data", {}))
        
        return cls(
            model=model_config,
            lora=lora_config,
            training=training_config,
            data=data_config,
            seed=config_dict.get("seed", 42),
            use_flash_attention=config_dict.get("use_flash_attention", False)
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            "model": {
                "name": self.model.name,
                "trust_remote_code": self.model.trust_remote_code,
                "torch_dtype": self.model.torch_dtype,
                "device_map": self.model.device_map,
                "load_in_4bit": self.model.load_in_4bit,
                "load_in_8bit": self.model.load_in_8bit,
                "bnb_4bit_compute_dtype": self.model.bnb_4bit_compute_dtype,
                "bnb_4bit_quant_type": self.model.bnb_4bit_quant_type,
                "bnb_4bit_use_double_quant": self.model.bnb_4bit_use_double_quant,
            },
            "training": {
                "output_dir": self.training.output_dir,
                "num_train_epochs": self.training.num_train_epochs,
                "per_device_train_batch_size": self.training.per_device_train_batch_size,
                "per_device_eval_batch_size": self.training.per_device_eval_batch_size,
                "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
                "learning_rate": self.training.learning_rate,
                "weight_decay": self.training.weight_decay,
                "warmup_ratio": self.training.warmup_ratio,
                "lr_scheduler_type": self.training.lr_scheduler_type,
                "logging_steps": self.training.logging_steps,
                "save_steps": self.training.save_steps,
                "eval_steps": self.training.eval_steps,
                "save_total_limit": self.training.save_total_limit,
                "fp16": self.training.fp16,
                "bf16": self.training.bf16,
                "gradient_checkpointing": self.training.gradient_checkpointing,
                "dataloader_num_workers": self.training.dataloader_num_workers,
                "remove_unused_columns": self.training.remove_unused_columns,
                "report_to": self.training.report_to,
            },
            "data": {
                "train_file": self.data.train_file,
                "eval_file": self.data.eval_file,
                "max_length": self.data.max_length,
                "image_size": self.data.image_size,
            },
            "seed": self.seed,
            "use_flash_attention": self.use_flash_attention,
        }
        
        if self.lora:
            result["lora"] = {
                "r": self.lora.r,
                "lora_alpha": self.lora.lora_alpha,
                "lora_dropout": self.lora.lora_dropout,
                "target_modules": self.lora.target_modules,
                "model_architecture": self.lora.model_architecture,
                "bias": self.lora.bias,
                "task_type": self.lora.task_type,
            }
        
        if self.training.deepspeed:
            result["training"]["deepspeed"] = self.training.deepspeed
        
        return result


def _resolve_path(path: str, base_dir: Path) -> str:
    """
    解析相对路径为绝对路径
    
    Args:
        path: 原始路径（可能是相对路径）
        base_dir: 基准目录（配置文件所在目录的父目录，即 backend 根目录）
        
    Returns:
        解析后的绝对路径字符串
    """
    if path.startswith("./") or not Path(path).is_absolute():
        # 相对路径，基于 backend 根目录解析
        resolved = (base_dir / path).resolve()
        return str(resolved)
    return path


def load_config(config_path: Union[str, Path]) -> TrainerConfig:
    """
    从 YAML 文件加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        TrainerConfig 实例
        
    Note:
        配置文件中的相对路径会自动解析为基于 backend 根目录的绝对路径，
        这样无论从哪个目录运行脚本都能正确找到文件。
    """
    config_path = Path(config_path).resolve()
    
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    # 获取 backend 根目录（配置文件所在目录的父目录）
    backend_root = config_path.parent.parent
    
    # 解析数据配置中的相对路径
    if "data" in config_dict:
        if "train_file" in config_dict["data"]:
            config_dict["data"]["train_file"] = _resolve_path(
                config_dict["data"]["train_file"], backend_root
            )
        if "eval_file" in config_dict["data"]:
            config_dict["data"]["eval_file"] = _resolve_path(
                config_dict["data"]["eval_file"], backend_root
            )
    
    # 解析训练配置中的相对路径
    if "training" in config_dict:
        if "output_dir" in config_dict["training"]:
            config_dict["training"]["output_dir"] = _resolve_path(
                config_dict["training"]["output_dir"], backend_root
            )
        if "deepspeed" in config_dict["training"] and config_dict["training"]["deepspeed"]:
            config_dict["training"]["deepspeed"] = _resolve_path(
                config_dict["training"]["deepspeed"], backend_root
            )
    
    logger.info(f"加载配置文件: {config_path}")
    return TrainerConfig.from_dict(config_dict)


def save_config(config: TrainerConfig, config_path: Union[str, Path]) -> None:
    """
    保存配置到 YAML 文件
    
    Args:
        config: TrainerConfig 实例
        config_path: 配置文件路径
    """
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, allow_unicode=True)
    
    logger.info(f"保存配置文件: {config_path}")
