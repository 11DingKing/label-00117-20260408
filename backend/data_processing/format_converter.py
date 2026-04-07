"""
数据格式转换模块
支持多种数据格式之间的转换，包含严格的 Schema 校验
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Union

from pydantic import BaseModel, Field, field_validator, model_validator, ValidationError

logger = logging.getLogger(__name__)


# ==================== Pydantic Schema 定义 ====================

class ConversationTurn(BaseModel):
    """对话轮次 Schema"""
    role: str = Field(..., description="角色: user 或 assistant")
    content: str = Field(..., description="对话内容")
    
    @field_validator('role')
    @classmethod
    def validate_role(cls, v: str) -> str:
        valid_roles = ['user', 'assistant', 'system']
        if v not in valid_roles:
            raise ValueError(f"无效的角色 '{v}'，必须是: {', '.join(valid_roles)}")
        return v


class QwenDataItem(BaseModel):
    """Qwen 格式数据项 Schema（目标格式）"""
    conversations: List[ConversationTurn] = Field(..., min_length=1, description="对话列表")
    image: Optional[str] = Field(default=None, description="图像路径")
    
    @field_validator('conversations')
    @classmethod
    def validate_conversations(cls, v: List[ConversationTurn]) -> List[ConversationTurn]:
        if not v:
            raise ValueError("对话列表不能为空")
        return v


class ShareGPTConversation(BaseModel):
    """ShareGPT 对话轮次"""
    from_: str = Field(..., alias='from', description="发送者: human 或 gpt")
    value: str = Field(..., description="对话内容")


class ShareGPTDataItem(BaseModel):
    """ShareGPT 格式数据项 Schema"""
    conversations: List[ShareGPTConversation] = Field(..., min_length=1)
    image: Optional[str] = None
    
    model_config = {"populate_by_name": True}


class AlpacaDataItem(BaseModel):
    """Alpaca 格式数据项 Schema"""
    instruction: str = Field(..., description="指令")
    input: str = Field(default="", description="输入")
    output: str = Field(..., description="输出")
    image: Optional[str] = None


class OpenAIMessage(BaseModel):
    """OpenAI 消息格式"""
    role: str = Field(..., description="角色")
    content: str = Field(..., description="内容")


class OpenAIDataItem(BaseModel):
    """OpenAI 格式数据项 Schema"""
    messages: List[OpenAIMessage] = Field(..., min_length=1)
    image: Optional[str] = None


class PreferenceDataItem(BaseModel):
    """偏好学习数据项 Schema"""
    prompt: str = Field(..., description="提示")
    chosen: str = Field(..., description="优选回答")
    rejected: str = Field(..., description="劣选回答")
    image: Optional[str] = None


class DataValidationResult(BaseModel):
    """数据校验结果"""
    valid: bool = Field(..., description="是否有效")
    total_items: int = Field(..., description="总数据条数")
    valid_items: int = Field(..., description="有效数据条数")
    errors: List[Dict[str, Any]] = Field(default_factory=list, description="错误详情")


class FormatConverter:
    """
    数据格式转换器
    支持多种常见格式之间的转换，包含严格的 Schema 校验
    """
    
    # 支持的格式
    SUPPORTED_FORMATS = [
        'sharegpt',      # ShareGPT 格式
        'alpaca',        # Alpaca 格式
        'openai',        # OpenAI 对话格式
        'llava',         # LLaVA 格式
        'qwen',          # Qwen 格式
    ]
    
    @staticmethod
    def validate_data(
        data: List[Dict],
        source_format: str,
        strict: bool = False
    ) -> DataValidationResult:
        """
        校验数据格式
        
        Args:
            data: 待校验的数据列表
            source_format: 数据格式
            strict: 是否严格模式（严格模式下任何错误都会导致失败）
            
        Returns:
            DataValidationResult 校验结果
        """
        schema_map = {
            'sharegpt': ShareGPTDataItem,
            'alpaca': AlpacaDataItem,
            'openai': OpenAIDataItem,
            'qwen': QwenDataItem,
            'llava': ShareGPTDataItem,  # LLaVA 与 ShareGPT 格式相似
        }
        
        if source_format not in schema_map:
            return DataValidationResult(
                valid=False,
                total_items=len(data),
                valid_items=0,
                errors=[{"index": -1, "error": f"不支持的格式: {source_format}"}]
            )
        
        schema_class = schema_map[source_format]
        errors = []
        valid_count = 0
        
        for idx, item in enumerate(data):
            try:
                schema_class.model_validate(item)
                valid_count += 1
            except ValidationError as e:
                error_detail = {
                    "index": idx,
                    "error": str(e),
                    "item_preview": str(item)[:200] + "..." if len(str(item)) > 200 else str(item)
                }
                errors.append(error_detail)
                
                if strict:
                    logger.error(f"数据校验失败 (索引 {idx}): {e}")
        
        is_valid = len(errors) == 0 if strict else valid_count > 0
        
        if errors:
            logger.warning(f"数据校验: {valid_count}/{len(data)} 条有效, {len(errors)} 条错误")
        else:
            logger.info(f"数据校验通过: {valid_count} 条数据")
        
        return DataValidationResult(
            valid=is_valid,
            total_items=len(data),
            valid_items=valid_count,
            errors=errors
        )
    
    @staticmethod
    def from_sharegpt(data: List[Dict], validate: bool = True) -> List[Dict]:
        """
        从 ShareGPT 格式转换
        
        ShareGPT 格式:
        {
            "conversations": [
                {"from": "human", "value": "..."},
                {"from": "gpt", "value": "..."}
            ]
        }
        
        Args:
            data: 原始数据
            validate: 是否进行 Schema 校验
        """
        if validate:
            result = FormatConverter.validate_data(data, 'sharegpt')
            if not result.valid:
                logger.warning(f"ShareGPT 数据校验警告: {len(result.errors)} 条数据格式异常")
        
        converted = []
        
        for idx, item in enumerate(data):
            try:
                conversations = []
                for conv in item.get("conversations", []):
                    from_field = conv.get("from", "")
                    role = "user" if from_field == "human" else "assistant"
                    value = conv.get("value", "")
                    
                    if not value:
                        logger.warning(f"索引 {idx}: 对话内容为空")
                        continue
                    
                    conversations.append({
                        "role": role,
                        "content": value
                    })
                
                if not conversations:
                    logger.warning(f"索引 {idx}: 转换后对话列表为空，跳过")
                    continue
                
                converted_item = {"conversations": conversations}
                
                # 保留图像信息
                if "image" in item:
                    converted_item["image"] = item["image"]
                
                converted.append(converted_item)
            except Exception as e:
                logger.error(f"索引 {idx} 转换失败: {e}")
        
        return converted
    
    @staticmethod
    def from_alpaca(data: List[Dict], validate: bool = True) -> List[Dict]:
        """
        从 Alpaca 格式转换
        
        Alpaca 格式:
        {
            "instruction": "...",
            "input": "...",
            "output": "..."
        }
        
        Args:
            data: 原始数据
            validate: 是否进行 Schema 校验
        """
        if validate:
            result = FormatConverter.validate_data(data, 'alpaca')
            if not result.valid:
                logger.warning(f"Alpaca 数据校验警告: {len(result.errors)} 条数据格式异常")
        
        converted = []
        
        for idx, item in enumerate(data):
            try:
                instruction = item.get("instruction", "")
                input_text = item.get("input", "")
                output = item.get("output", "")
                
                if not instruction:
                    logger.warning(f"索引 {idx}: instruction 字段为空，跳过")
                    continue
                
                if not output:
                    logger.warning(f"索引 {idx}: output 字段为空，跳过")
                    continue
                
                # 合并 instruction 和 input
                user_content = instruction
                if input_text:
                    user_content = f"{instruction}\n\n{input_text}"
                
                conversations = [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": output}
                ]
                
                converted_item = {"conversations": conversations}
                
                if "image" in item:
                    converted_item["image"] = item["image"]
                
                converted.append(converted_item)
            except Exception as e:
                logger.error(f"索引 {idx} 转换失败: {e}")
        
        return converted
    
    @staticmethod
    def from_openai(data: List[Dict], validate: bool = True) -> List[Dict]:
        """
        从 OpenAI 对话格式转换
        
        OpenAI 格式:
        {
            "messages": [
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}
            ]
        }
        
        Args:
            data: 原始数据
            validate: 是否进行 Schema 校验
        """
        if validate:
            result = FormatConverter.validate_data(data, 'openai')
            if not result.valid:
                logger.warning(f"OpenAI 数据校验警告: {len(result.errors)} 条数据格式异常")
        
        converted = []
        
        for idx, item in enumerate(data):
            try:
                conversations = []
                messages = item.get("messages", [])
                
                if not messages:
                    logger.warning(f"索引 {idx}: messages 字段为空，跳过")
                    continue
                
                for msg in messages:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    
                    if role in ["user", "assistant"]:
                        if not content:
                            logger.warning(f"索引 {idx}: 消息内容为空")
                            continue
                        conversations.append({
                            "role": role,
                            "content": content
                        })
                
                if not conversations:
                    logger.warning(f"索引 {idx}: 转换后对话列表为空，跳过")
                    continue
                
                converted_item = {"conversations": conversations}
                
                if "image" in item:
                    converted_item["image"] = item["image"]
                
                converted.append(converted_item)
            except Exception as e:
                logger.error(f"索引 {idx} 转换失败: {e}")
        
        return converted
    
    @staticmethod
    def from_llava(data: List[Dict], validate: bool = True) -> List[Dict]:
        """
        从 LLaVA 格式转换
        
        LLaVA 格式:
        {
            "id": "...",
            "image": "...",
            "conversations": [
                {"from": "human", "value": "<image>\n..."},
                {"from": "gpt", "value": "..."}
            ]
        }
        
        Args:
            data: 原始数据
            validate: 是否进行 Schema 校验
        """
        # LLaVA 格式与 ShareGPT 类似
        return FormatConverter.from_sharegpt(data, validate=validate)
    
    @staticmethod
    def to_preference_format(
        data: List[Dict],
        chosen_key: str = "chosen",
        rejected_key: str = "rejected",
        validate: bool = True
    ) -> List[Dict]:
        """
        转换为偏好学习格式 (用于 DPO/RLHF)
        
        输入格式:
        {
            "prompt": "...",
            "chosen": "好的回答",
            "rejected": "差的回答"
        }
        
        或:
        {
            "conversations": [...],
            "chosen_response": "...",
            "rejected_response": "..."
        }
        
        Args:
            data: 原始数据
            chosen_key: 优选回答的字段名
            rejected_key: 劣选回答的字段名
            validate: 是否进行校验
        """
        converted = []
        
        for idx, item in enumerate(data):
            try:
                if "prompt" in item:
                    # 已经是偏好格式
                    prompt = item.get("prompt", "")
                    chosen = item.get(chosen_key, "")
                    rejected = item.get(rejected_key, "")
                    
                    if not prompt:
                        logger.warning(f"索引 {idx}: prompt 字段为空，跳过")
                        continue
                    
                    if not chosen or not rejected:
                        logger.warning(f"索引 {idx}: chosen 或 rejected 字段为空，跳过")
                        continue
                    
                    converted.append({
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                        "image": item.get("image")
                    })
                elif "conversations" in item:
                    # 从对话格式转换
                    # 提取最后一个用户问题作为 prompt
                    prompt = ""
                    for conv in item["conversations"]:
                        if conv.get("role") == "user":
                            prompt = conv.get("content", "")
                    
                    if not prompt:
                        logger.warning(f"索引 {idx}: 无法从对话中提取 prompt，跳过")
                        continue
                    
                    chosen = item.get("chosen_response", "")
                    rejected = item.get("rejected_response", "")
                    
                    if not chosen or not rejected:
                        logger.warning(f"索引 {idx}: chosen_response 或 rejected_response 字段为空，跳过")
                        continue
                    
                    converted.append({
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected,
                        "image": item.get("image")
                    })
                else:
                    logger.warning(f"索引 {idx}: 无法识别的数据格式，跳过")
            except Exception as e:
                logger.error(f"索引 {idx} 转换失败: {e}")
        
        # 校验输出
        if validate and converted:
            errors = []
            for idx, item in enumerate(converted):
                try:
                    PreferenceDataItem.model_validate(item)
                except ValidationError as e:
                    errors.append({"index": idx, "error": str(e)})
            
            if errors:
                logger.warning(f"偏好数据校验: {len(errors)} 条数据格式异常")
        
        return converted
    
    @classmethod
    def convert(
        cls,
        data: List[Dict],
        source_format: str,
        target_format: str = "qwen",
        validate: bool = True
    ) -> List[Dict]:
        """
        通用格式转换方法
        
        Args:
            data: 原始数据
            source_format: 源格式
            target_format: 目标格式 (默认为 qwen)
            validate: 是否进行 Schema 校验
            
        Returns:
            转换后的数据
        """
        # 先转换为统一的中间格式
        if source_format == "sharegpt":
            intermediate = cls.from_sharegpt(data, validate=validate)
        elif source_format == "alpaca":
            intermediate = cls.from_alpaca(data, validate=validate)
        elif source_format == "openai":
            intermediate = cls.from_openai(data, validate=validate)
        elif source_format == "llava":
            intermediate = cls.from_llava(data, validate=validate)
        elif source_format == "qwen":
            intermediate = data  # 已经是目标格式
            if validate:
                result = cls.validate_data(data, 'qwen')
                if not result.valid:
                    logger.warning(f"Qwen 数据校验警告: {len(result.errors)} 条数据格式异常")
        else:
            raise ValueError(f"不支持的源格式: {source_format}。支持的格式: {', '.join(cls.SUPPORTED_FORMATS)}")
        
        # 目前统一输出为 qwen 格式 (conversations 格式)
        return intermediate
    
    @classmethod
    def convert_file(
        cls,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        source_format: str,
        target_format: str = "qwen",
        validate: bool = True,
        strict: bool = False
    ) -> DataValidationResult:
        """
        转换文件格式
        
        Args:
            input_path: 输入文件路径
            output_path: 输出文件路径
            source_format: 源格式
            target_format: 目标格式
            validate: 是否进行 Schema 校验
            strict: 是否严格模式
            
        Returns:
            DataValidationResult 校验结果
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        
        # 检查输入文件
        if not input_path.exists():
            raise FileNotFoundError(f"输入文件不存在: {input_path}")
        
        # 读取数据
        try:
            with open(input_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON 解析失败: {e}")
        
        if not isinstance(data, list):
            raise ValueError(f"数据格式错误: 期望 JSON 数组，实际为 {type(data).__name__}")
        
        # 校验原始数据
        validation_result = cls.validate_data(data, source_format, strict=strict)
        
        if strict and not validation_result.valid:
            raise ValueError(f"数据校验失败: {len(validation_result.errors)} 条错误")
        
        # 转换
        converted = cls.convert(data, source_format, target_format, validate=validate)
        
        # 保存
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(converted, f, ensure_ascii=False, indent=2)
        
        logger.info(f"格式转换完成: {input_path} -> {output_path}")
        logger.info(f"转换了 {len(converted)} 条数据 (原始 {len(data)} 条)")
        
        return validation_result
