"""
FastAPI 主应用
提供多模态大语言模型训练和推理的 REST API
"""

import os
import sys
import secrets
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Depends, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

# 添加项目根目录到路径
BACKEND_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BACKEND_ROOT))

from utils.logger import setup_logger, get_logger

# 初始化日志
logger = setup_logger(name="api", log_dir=str(BACKEND_ROOT / "logs"))


# ==================== API Key 认证 ====================

# API Key 配置 - 可通过环境变量设置
# 如果未设置，则生成一个随机 key 并在启动时打印
API_KEY = os.environ.get("MLLM_API_KEY")
API_KEY_ENABLED = os.environ.get("MLLM_API_KEY_ENABLED", "false").lower() == "true"

# API Key Header
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> Optional[str]:
    """
    验证 API Key
    
    如果 API_KEY_ENABLED=true，则需要有效的 API Key
    否则跳过验证（向后兼容）
    """
    if not API_KEY_ENABLED:
        return None
    
    if not API_KEY:
        logger.warning("API Key 认证已启用但未设置 MLLM_API_KEY 环境变量")
        return None
    
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="缺少 API Key，请在请求头中添加 X-API-Key"
        )
    
    if not secrets.compare_digest(api_key, API_KEY):
        raise HTTPException(
            status_code=403,
            detail="无效的 API Key"
        )
    
    return api_key


# ==================== Pydantic Models ====================

class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str = "healthy"
    version: str = "1.0.0"
    gpu_available: bool = False
    gpu_name: Optional[str] = None


class ModelDownloadRequest(BaseModel):
    """模型下载请求"""
    model_name: str = Field(default="qwen2-vl-2b", description="模型名称")
    use_mirror: bool = Field(default=True, description="是否使用镜像")


class ModelDownloadResponse(BaseModel):
    """模型下载响应"""
    status: str
    message: str
    model_path: Optional[str] = None


class TrainingRequest(BaseModel):
    """训练请求"""
    config_file: str = Field(default="configs/lora_config.yaml", description="配置文件路径")
    training_type: str = Field(default="lora", description="训练类型: lora, full, dpo, ppo")
    prompts_file: Optional[str] = Field(default=None, description="PPO 训练的提示文件路径")
    reward_model: Optional[str] = Field(default=None, description="PPO 训练的奖励模型路径")


class TrainingResponse(BaseModel):
    """训练响应"""
    status: str
    message: str
    task_id: Optional[str] = None


class InferenceRequest(BaseModel):
    """推理请求"""
    prompt: str = Field(..., description="输入提示")
    image_url: Optional[str] = Field(default=None, description="图像 URL")
    max_new_tokens: int = Field(default=512, description="最大生成 token 数")
    temperature: float = Field(default=0.7, description="温度参数")
    top_p: float = Field(default=0.9, description="Top-p 采样")
    model_path: Optional[str] = Field(default=None, description="自定义模型路径（微调后的模型）")
    adapter_path: Optional[str] = Field(default=None, description="LoRA adapter 路径")


class InferenceResponse(BaseModel):
    """推理响应"""
    status: str
    response: Optional[str] = None
    error: Optional[str] = None


class DataProcessRequest(BaseModel):
    """数据处理请求"""
    input_file: str = Field(..., description="输入文件路径")
    output_dir: str = Field(default="./data/processed", description="输出目录")
    source_format: str = Field(default="sharegpt", description="源数据格式")
    train_ratio: float = Field(default=0.9, description="训练集比例")


class DataProcessResponse(BaseModel):
    """数据处理响应"""
    status: str
    message: str
    train_file: Optional[str] = None
    eval_file: Optional[str] = None


class TaskStatusResponse(BaseModel):
    """任务状态响应"""
    task_id: str
    status: str  # pending, running, completed, failed
    progress: Optional[float] = None
    message: Optional[str] = None


class SupportedModelsResponse(BaseModel):
    """支持的模型列表"""
    models: List[Dict[str, str]]


# ==================== 全局状态 ====================

class AppState:
    """应用状态"""
    def __init__(self):
        self.model = None
        self.processor = None
        self.current_model_path: Optional[str] = None  # 当前加载的模型路径
        self.current_adapter_path: Optional[str] = None  # 当前加载的 adapter 路径
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.task_counter = 0

app_state = AppState()


# ==================== 生命周期 ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("API 服务启动中...")
    
    # 显示 API Key 认证状态
    if API_KEY_ENABLED:
        if API_KEY:
            logger.info("API Key 认证已启用")
        else:
            logger.warning("API Key 认证已启用但未设置 MLLM_API_KEY 环境变量，认证将被跳过")
    else:
        logger.info("API Key 认证未启用（设置 MLLM_API_KEY_ENABLED=true 启用）")
    
    yield
    logger.info("API 服务关闭中...")


# ==================== FastAPI App ====================

app = FastAPI(
    title="MLLM Training API",
    description="多模态大语言模型训练和推理 REST API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== API 路由 ====================

@app.get("/", response_model=HealthResponse)
async def root():
    """根路径 - 健康检查"""
    return await health_check()


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    gpu_available = False
    gpu_name = None
    
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        gpu_available=gpu_available,
        gpu_name=gpu_name
    )


@app.get("/models", response_model=SupportedModelsResponse)
async def list_models():
    """列出支持的模型"""
    models = [
        {"name": "qwen2-vl-2b", "full_name": "Qwen/Qwen2-VL-2B-Instruct", "params": "2B"},
        {"name": "qwen2-vl-7b", "full_name": "Qwen/Qwen2-VL-7B-Instruct", "params": "7B"},
        {"name": "llava-1.5-7b", "full_name": "llava-hf/llava-1.5-7b-hf", "params": "7B"},
        {"name": "llava-1.5-13b", "full_name": "llava-hf/llava-1.5-13b-hf", "params": "13B"},
    ]
    return SupportedModelsResponse(models=models)


@app.post("/models/download", response_model=ModelDownloadResponse)
async def download_model(
    request: ModelDownloadRequest,
    background_tasks: BackgroundTasks,
    api_key: Optional[str] = Depends(verify_api_key)
):
    """下载模型"""
    logger.info(f"收到模型下载请求: {request.model_name}")
    
    try:
        from scripts.download_model import download_model as do_download
        
        # 在后台执行下载
        def download_task():
            try:
                path = do_download(request.model_name, use_mirror=request.use_mirror)
                logger.info(f"模型下载完成: {path}")
            except Exception as e:
                logger.error(f"模型下载失败: {e}")
        
        background_tasks.add_task(download_task)
        
        return ModelDownloadResponse(
            status="started",
            message=f"模型 {request.model_name} 下载已开始，请稍后检查"
        )
    except Exception as e:
        logger.error(f"启动下载失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/training/start", response_model=TrainingResponse)
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    api_key: Optional[str] = Depends(verify_api_key)
):
    """启动训练任务"""
    logger.info(f"收到训练请求: type={request.training_type}, config={request.config_file}")
    
    # 验证训练类型
    valid_types = ["lora", "full", "dpo", "ppo"]
    if request.training_type not in valid_types:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的训练类型: {request.training_type}。支持的类型: {', '.join(valid_types)}"
        )
    
    # 生成任务 ID
    app_state.task_counter += 1
    task_id = f"train_{app_state.task_counter}"
    
    app_state.tasks[task_id] = {
        "status": "pending",
        "type": request.training_type,
        "config": request.config_file,
        "progress": 0.0
    }
    
    def training_task():
        try:
            app_state.tasks[task_id]["status"] = "running"
            logger.info(f"任务 {task_id} 开始执行")
            
            # 根据训练类型选择脚本
            if request.training_type == "lora":
                from fine_tuning.lora_finetune import LoRATrainer
                from fine_tuning.trainer_config import load_config
                config = load_config(request.config_file)
                trainer = LoRATrainer(config)
                trainer.train()
            elif request.training_type == "full":
                from fine_tuning.full_finetune import FullFinetuneTrainer
                from fine_tuning.trainer_config import load_config
                config = load_config(request.config_file)
                trainer = FullFinetuneTrainer(config)
                trainer.train()
            elif request.training_type == "dpo":
                from rlhf.dpo_trainer import DPOTrainerWrapper
                from fine_tuning.trainer_config import load_config
                config = load_config(request.config_file)
                trainer = DPOTrainerWrapper(config)
                trainer.train()
            elif request.training_type == "ppo":
                from rlhf.ppo_trainer import PPOTrainerWrapper
                from fine_tuning.trainer_config import load_config
                config = load_config(request.config_file)
                trainer = PPOTrainerWrapper(config)
                
                # 加载提示文件
                prompts = []
                if request.prompts_file and Path(request.prompts_file).exists():
                    with open(request.prompts_file, 'r', encoding='utf-8') as f:
                        prompts = [line.strip() for line in f if line.strip()]
                else:
                    # 使用默认提示
                    prompts = [
                        "请描述这张图片中的内容。",
                        "这张图片展示了什么场景？",
                        "图片中有哪些物体？",
                    ]
                    logger.warning("未指定提示文件，使用默认提示进行 PPO 训练")
                
                trainer.load_model(reward_model_path=request.reward_model)
                trainer.train(prompts)
            else:
                # 这个分支理论上不会到达，因为前面已经验证过
                raise ValueError(f"未实现的训练类型: {request.training_type}")
            
            app_state.tasks[task_id]["status"] = "completed"
            app_state.tasks[task_id]["progress"] = 1.0
            logger.info(f"任务 {task_id} 完成")
            
        except Exception as e:
            app_state.tasks[task_id]["status"] = "failed"
            app_state.tasks[task_id]["message"] = str(e)
            logger.error(f"任务 {task_id} 失败: {e}")
    
    background_tasks.add_task(training_task)
    
    return TrainingResponse(
        status="started",
        message=f"训练任务已启动",
        task_id=task_id
    )


@app.get("/training/status/{task_id}", response_model=TaskStatusResponse)
async def get_training_status(task_id: str):
    """获取训练任务状态"""
    if task_id not in app_state.tasks:
        raise HTTPException(status_code=404, detail="任务不存在")
    
    task = app_state.tasks[task_id]
    return TaskStatusResponse(
        task_id=task_id,
        status=task["status"],
        progress=task.get("progress"),
        message=task.get("message")
    )


@app.get("/training/tasks")
async def list_tasks():
    """列出所有任务"""
    return {"tasks": app_state.tasks}


@app.post("/inference", response_model=InferenceResponse)
async def inference(
    request: InferenceRequest,
    api_key: Optional[str] = Depends(verify_api_key)
):
    """模型推理
    
    支持三种模式：
    1. 默认模式：使用基础模型 Qwen/Qwen2-VL-2B-Instruct
    2. 全量微调模式：指定 model_path 加载微调后的完整模型
    3. LoRA 模式：指定 adapter_path 加载 LoRA adapter（可选配合 model_path 指定基础模型）
    """
    logger.info(f"收到推理请求: prompt={request.prompt[:50]}...")
    
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        
        # 确定要使用的模型路径
        model_path = request.model_path or "Qwen/Qwen2-VL-2B-Instruct"
        adapter_path = request.adapter_path
        
        # 检查是否需要重新加载模型
        need_reload = (
            app_state.model is None or
            app_state.current_model_path != model_path or
            app_state.current_adapter_path != adapter_path
        )
        
        if need_reload:
            # 清理旧模型
            if app_state.model is not None:
                del app_state.model
                del app_state.processor
                app_state.model = None
                app_state.processor = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            logger.info(f"加载模型: {model_path}")
            if adapter_path:
                logger.info(f"加载 LoRA adapter: {adapter_path}")
            
            # 加载 processor
            app_state.processor = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=True
            )
            
            # 加载模型
            app_state.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True
            )
            
            # 如果指定了 adapter，加载 LoRA 权重
            if adapter_path:
                from peft import PeftModel
                logger.info(f"合并 LoRA adapter: {adapter_path}")
                app_state.model = PeftModel.from_pretrained(
                    app_state.model,
                    adapter_path
                )
                # 可选：合并权重以提高推理速度
                # app_state.model = app_state.model.merge_and_unload()
            
            app_state.model.eval()
            app_state.current_model_path = model_path
            app_state.current_adapter_path = adapter_path
            logger.info("模型加载完成")
        
        # 构建消息
        messages = [{"role": "user", "content": request.prompt}]
        text = app_state.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        # 处理输入
        inputs = app_state.processor(text=text, return_tensors="pt")
        inputs = {k: v.to(app_state.model.device) for k, v in inputs.items()}
        
        # 生成
        with torch.no_grad():
            outputs = app_state.model.generate(
                **inputs,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                do_sample=True
            )
        
        # 解码
        response_text = app_state.processor.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        logger.info(f"推理完成: {response_text[:50]}...")
        
        return InferenceResponse(
            status="success",
            response=response_text
        )
        
    except Exception as e:
        logger.error(f"推理失败: {e}")
        return InferenceResponse(
            status="error",
            error=str(e)
        )


@app.post("/data/process", response_model=DataProcessResponse)
async def process_data(
    request: DataProcessRequest,
    api_key: Optional[str] = Depends(verify_api_key)
):
    """处理数据"""
    logger.info(f"收到数据处理请求: {request.input_file}")
    
    try:
        from scripts.prepare_data import prepare_data
        
        prepare_data(
            input_file=request.input_file,
            output_dir=request.output_dir,
            source_format=request.source_format,
            train_ratio=request.train_ratio
        )
        
        return DataProcessResponse(
            status="success",
            message="数据处理完成",
            train_file=f"{request.output_dir}/train.json",
            eval_file=f"{request.output_dir}/eval.json"
        )
        
    except Exception as e:
        logger.error(f"数据处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/data/upload")
async def upload_data(
    file: UploadFile = File(...),
    api_key: Optional[str] = Depends(verify_api_key)
):
    """上传数据文件"""
    logger.info(f"收到文件上传: {file.filename}")
    
    try:
        # 保存文件
        upload_dir = BACKEND_ROOT / "data" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = upload_dir / file.filename
        
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        logger.info(f"文件保存成功: {file_path}")
        
        return {
            "status": "success",
            "message": "文件上传成功",
            "file_path": str(file_path)
        }
        
    except Exception as e:
        logger.error(f"文件上传失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 启动入口 ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
