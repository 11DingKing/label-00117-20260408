#!/usr/bin/env python3
"""
模型评估工具
支持多种评估指标
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from tqdm import tqdm

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    模型评估器
    """
    
    def __init__(
        self,
        model_path: str,
        torch_dtype: str = "bfloat16",
    ):
        """
        初始化评估器
        
        Args:
            model_path: 模型路径
            torch_dtype: 数据类型
        """
        self.model_path = model_path
        self.torch_dtype = getattr(torch, torch_dtype, torch.bfloat16)
        self.model = None
        self.processor = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def load_model(self):
        """加载模型"""
        logger.info(f"加载模型: {self.model_path}")
        
        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=self.torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        
        self.model.eval()
        logger.info("模型加载完成")
    
    def generate(
        self,
        prompt: str,
        image_path: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        生成响应
        
        Args:
            prompt: 提示文本
            image_path: 图像路径 (可选)
            max_new_tokens: 最大生成 token 数
            temperature: 温度
            top_p: Top-p 采样
            
        Returns:
            生成的文本
        """
        if self.model is None:
            self.load_model()
        
        # 准备输入
        messages = [{"role": "user", "content": prompt}]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        if image_path:
            from PIL import Image
            image = Image.open(image_path).convert('RGB')
            inputs = self.processor(
                text=text,
                images=[image],
                return_tensors="pt"
            ).to(self.device)
        else:
            inputs = self.processor(
                text=text,
                return_tensors="pt"
            ).to(self.device)
        
        # 生成
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
            )
        
        # 解码
        response = self.processor.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return response
    
    def evaluate_dataset(
        self,
        eval_file: str,
        output_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        评估数据集
        
        Args:
            eval_file: 评估数据文件
            output_file: 输出文件 (可选)
            
        Returns:
            评估结果
        """
        if self.model is None:
            self.load_model()
        
        # 加载评估数据
        with open(eval_file, 'r', encoding='utf-8') as f:
            eval_data = json.load(f)
        
        results = []
        
        for item in tqdm(eval_data, desc="评估中"):
            prompt = ""
            reference = ""
            
            # 提取提示和参考答案
            for conv in item.get("conversations", []):
                if conv["role"] == "user":
                    prompt = conv["content"]
                elif conv["role"] == "assistant":
                    reference = conv["content"]
            
            # 生成响应
            image_path = item.get("image")
            response = self.generate(prompt, image_path)
            
            results.append({
                "prompt": prompt,
                "reference": reference,
                "generated": response,
                "image": image_path,
            })
        
        # 计算指标
        metrics = self._compute_metrics(results)
        
        # 保存结果
        if output_file:
            output = {
                "metrics": metrics,
                "results": results,
            }
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
            logger.info(f"评估结果已保存到: {output_file}")
        
        return metrics
    
    def _compute_metrics(self, results: List[Dict]) -> Dict[str, float]:
        """
        计算评估指标
        
        Args:
            results: 评估结果列表
            
        Returns:
            指标字典
        """
        try:
            from rouge_score import rouge_scorer
            import nltk
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            
            # 确保 NLTK 数据已下载
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            # 初始化 ROUGE 评分器
            scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
            smoothing = SmoothingFunction().method1
            
            rouge1_scores = []
            rouge2_scores = []
            rougeL_scores = []
            bleu_scores = []
            
            for result in results:
                reference = result["reference"]
                generated = result["generated"]
                
                # ROUGE 分数
                rouge_scores = scorer.score(reference, generated)
                rouge1_scores.append(rouge_scores['rouge1'].fmeasure)
                rouge2_scores.append(rouge_scores['rouge2'].fmeasure)
                rougeL_scores.append(rouge_scores['rougeL'].fmeasure)
                
                # BLEU 分数
                ref_tokens = nltk.word_tokenize(reference.lower())
                gen_tokens = nltk.word_tokenize(generated.lower())
                bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothing)
                bleu_scores.append(bleu)
            
            metrics = {
                "rouge1": sum(rouge1_scores) / len(rouge1_scores),
                "rouge2": sum(rouge2_scores) / len(rouge2_scores),
                "rougeL": sum(rougeL_scores) / len(rougeL_scores),
                "bleu": sum(bleu_scores) / len(bleu_scores),
                "num_samples": len(results),
            }
            
        except ImportError:
            logger.warning("缺少评估依赖，仅返回基本统计")
            metrics = {
                "num_samples": len(results),
                "avg_generated_length": sum(len(r["generated"]) for r in results) / len(results),
            }
        
        logger.info("评估指标:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
        
        return metrics


def main():
    parser = argparse.ArgumentParser(description="模型评估工具")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型路径"
    )
    parser.add_argument(
        "--eval-file",
        type=str,
        required=True,
        help="评估数据文件"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出文件"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
        help="数据类型"
    )
    
    args = parser.parse_args()
    
    evaluator = ModelEvaluator(
        model_path=args.model,
        torch_dtype=args.dtype,
    )
    
    evaluator.evaluate_dataset(
        eval_file=args.eval_file,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
