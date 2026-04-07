"""
模型工具测试
"""

import json
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

try:
    from model.model_merger import LoRAMerger
    from model.model_evaluator import ModelEvaluator
    HAS_MODEL_TOOLS = True
except ImportError:
    HAS_MODEL_TOOLS = False


pytestmark = pytest.mark.skipif(
    not HAS_MODEL_TOOLS,
    reason="模型工具依赖未安装"
)


class TestLoRAMerger:
    """LoRA 合并器测试"""
    
    def test_init(self, temp_dir):
        """测试初始化"""
        merger = LoRAMerger(
            base_model_path="base/model",
            lora_path="lora/weights",
            output_path=str(temp_dir / "merged"),
            torch_dtype="float16"
        )
        
        assert merger.base_model_path == "base/model"
        assert merger.lora_path == "lora/weights"
        assert merger.output_path == temp_dir / "merged"
    
    def test_init_default_dtype(self, temp_dir):
        """测试默认数据类型"""
        merger = LoRAMerger(
            base_model_path="base/model",
            lora_path="lora/weights",
            output_path=str(temp_dir / "merged")
        )
        
        import torch
        assert merger.torch_dtype == torch.bfloat16
    
    @patch('model.model_merger.AutoModelForCausalLM')
    @patch('model.model_merger.AutoProcessor')
    @patch('model.model_merger.PeftModel')
    def test_merge(self, mock_peft, mock_processor, mock_model, temp_dir):
        """测试合并功能（模拟）"""
        # 设置 mock
        mock_base_model = MagicMock()
        mock_model.from_pretrained.return_value = mock_base_model
        
        mock_merged_model = MagicMock()
        mock_peft_model = MagicMock()
        mock_peft_model.merge_and_unload.return_value = mock_merged_model
        mock_peft.from_pretrained.return_value = mock_peft_model
        
        merger = LoRAMerger(
            base_model_path="base/model",
            lora_path="lora/weights",
            output_path=str(temp_dir / "merged")
        )
        
        result = merger.merge()
        
        # 验证调用
        mock_model.from_pretrained.assert_called_once()
        mock_peft.from_pretrained.assert_called_once()
        mock_peft_model.merge_and_unload.assert_called_once()
        mock_merged_model.save_pretrained.assert_called_once()
        
        assert result == str(temp_dir / "merged")


class TestModelEvaluator:
    """模型评估器测试"""
    
    def test_init(self):
        """测试初始化"""
        evaluator = ModelEvaluator(
            model_path="test/model",
            torch_dtype="float16"
        )
        
        assert evaluator.model_path == "test/model"
        assert evaluator.model is None
        assert evaluator.processor is None
    
    def test_init_default_dtype(self):
        """测试默认数据类型"""
        evaluator = ModelEvaluator(model_path="test/model")
        
        import torch
        assert evaluator.torch_dtype == torch.bfloat16
    
    @patch('model.model_evaluator.AutoModelForCausalLM')
    @patch('model.model_evaluator.AutoProcessor')
    def test_load_model(self, mock_processor, mock_model):
        """测试加载模型（模拟）"""
        mock_model_instance = MagicMock()
        mock_model.from_pretrained.return_value = mock_model_instance
        
        mock_processor_instance = MagicMock()
        mock_processor.from_pretrained.return_value = mock_processor_instance
        
        evaluator = ModelEvaluator(model_path="test/model")
        evaluator.load_model()
        
        assert evaluator.model is not None
        assert evaluator.processor is not None
        mock_model_instance.eval.assert_called_once()
    
    def test_compute_metrics_basic(self):
        """测试基本指标计算"""
        evaluator = ModelEvaluator(model_path="test/model")
        
        results = [
            {
                "reference": "这是参考答案",
                "generated": "这是生成答案"
            }
        ]
        
        # 即使没有评估库，也应该返回基本统计
        metrics = evaluator._compute_metrics(results)
        
        assert "num_samples" in metrics
        assert metrics["num_samples"] == 1
    
    def test_evaluate_dataset_file_not_found(self, temp_dir):
        """测试评估不存在的数据集"""
        evaluator = ModelEvaluator(model_path="test/model")
        
        with pytest.raises(FileNotFoundError):
            evaluator.evaluate_dataset(str(temp_dir / "nonexistent.json"))


class TestModelEvaluatorMetrics:
    """模型评估指标测试"""
    
    def test_compute_metrics_with_rouge(self):
        """测试 ROUGE 指标计算"""
        try:
            from rouge_score import rouge_scorer
            import nltk
        except ImportError:
            pytest.skip("缺少评估依赖")
        
        evaluator = ModelEvaluator(model_path="test/model")
        
        results = [
            {
                "reference": "The quick brown fox jumps over the lazy dog.",
                "generated": "A quick brown fox jumped over a lazy dog."
            },
            {
                "reference": "Machine learning is a subset of artificial intelligence.",
                "generated": "Machine learning is part of AI."
            }
        ]
        
        metrics = evaluator._compute_metrics(results)
        
        assert "rouge1" in metrics
        assert "rouge2" in metrics
        assert "rougeL" in metrics
        assert "bleu" in metrics
        assert 0 <= metrics["rouge1"] <= 1
        assert 0 <= metrics["bleu"] <= 1
