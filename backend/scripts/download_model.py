#!/usr/bin/env python3
"""
模型下载脚本
支持从 Hugging Face 下载多模态大语言模型
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 支持的模型列表
SUPPORTED_MODELS = {
    "qwen2-vl-2b": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2-vl-7b": "Qwen/Qwen2-VL-7B-Instruct",
    "llava-1.5-7b": "llava-hf/llava-1.5-7b-hf",
    "llava-1.5-13b": "llava-hf/llava-1.5-13b-hf",
}

def setup_mirror():
    """设置 Hugging Face 镜像（中国用户加速）"""
    mirror_url = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ["HF_ENDPOINT"] = mirror_url
    logger.info(f"使用 Hugging Face 镜像: {mirror_url}")

def download_model(model_name: str, save_dir: str = None, use_mirror: bool = True):
    """
    下载指定模型
    
    Args:
        model_name: 模型名称或 Hugging Face 模型 ID
        save_dir: 保存目录
        use_mirror: 是否使用镜像
    """
    if use_mirror:
        setup_mirror()
    
    # 解析模型名称
    if model_name.lower() in SUPPORTED_MODELS:
        model_id = SUPPORTED_MODELS[model_name.lower()]
    else:
        model_id = model_name
    
    logger.info(f"开始下载模型: {model_id}")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
        from huggingface_hub import snapshot_download
        
        # 确定保存路径
        if save_dir:
            cache_dir = Path(save_dir)
        else:
            cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"模型将保存到: {cache_dir}")
        
        # 下载模型文件
        logger.info("正在下载模型文件...")
        model_path = snapshot_download(
            repo_id=model_id,
            cache_dir=str(cache_dir),
            resume_download=True,
            local_files_only=False,
        )
        
        logger.info(f"模型文件下载完成: {model_path}")
        
        # 验证下载
        logger.info("正在验证模型...")
        
        if "qwen" in model_id.lower():
            # Qwen2-VL 使用 AutoProcessor
            processor = AutoProcessor.from_pretrained(
                model_id,
                trust_remote_code=True,
                cache_dir=str(cache_dir)
            )
            logger.info("Processor 加载成功")
        else:
            # 其他模型使用 AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                cache_dir=str(cache_dir)
            )
            logger.info("Tokenizer 加载成功")
        
        logger.info("=" * 50)
        logger.info("模型下载并验证成功!")
        logger.info(f"模型 ID: {model_id}")
        logger.info(f"保存路径: {model_path}")
        logger.info("=" * 50)
        
        return model_path
        
    except ImportError as e:
        logger.error(f"缺少必要的依赖: {e}")
        logger.error("请运行: pip install transformers huggingface_hub")
        sys.exit(1)
    except Exception as e:
        logger.error(f"下载失败: {e}")
        raise

def list_models():
    """列出支持的模型"""
    print("\n支持的模型列表:")
    print("-" * 60)
    for short_name, full_name in SUPPORTED_MODELS.items():
        print(f"  {short_name:20} -> {full_name}")
    print("-" * 60)
    print("\n使用示例:")
    print("  python download_model.py qwen2-vl-2b")
    print("  python download_model.py Qwen/Qwen2-VL-2B-Instruct")
    print()

def main():
    parser = argparse.ArgumentParser(
        description="多模态大语言模型下载工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s qwen2-vl-2b              # 下载 Qwen2-VL-2B (推荐入门)
  %(prog)s qwen2-vl-7b              # 下载 Qwen2-VL-7B
  %(prog)s --list                   # 列出所有支持的模型
  %(prog)s --no-mirror qwen2-vl-2b  # 不使用镜像下载
        """
    )
    
    parser.add_argument(
        "model",
        nargs="?",
        default="qwen2-vl-2b",
        help="模型名称或 Hugging Face 模型 ID (默认: qwen2-vl-2b)"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="模型保存目录"
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="不使用 Hugging Face 镜像"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出支持的模型"
    )
    
    args = parser.parse_args()
    
    if args.list:
        list_models()
        return
    
    download_model(
        model_name=args.model,
        save_dir=args.save_dir,
        use_mirror=not args.no_mirror
    )

if __name__ == "__main__":
    main()
