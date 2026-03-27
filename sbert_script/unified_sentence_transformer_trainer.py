# -*- encoding: utf-8 -*-
"""
统一的 Sentence Transformer 训练器
支持 sentence-transformers v3.0+, v3.1+, v4.0+, v5.0+ 版本
整合了密集嵌入和稀疏嵌入的训练功能
"""

import os
import re
import json
import atexit
import gc
import argparse
from typing import Dict, List, Optional, Union, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from datasets import Dataset
from tqdm import tqdm

# Sentence Transformers imports
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    InputExample,
)
from sentence_transformers.evaluation import (
    EmbeddingSimilarityEvaluator,
    TripletEvaluator,
    SimilarityFunction
)
from sentence_transformers.losses import (
    CoSENTLoss,
    MultipleNegativesRankingLoss,
    CosineSimilarityLoss
)
from sentence_transformers.training_args import BatchSamplers

# Version-specific imports with fallback
try:
    from sentence_transformers import SparseEncoder  # v5.0+
    SPARSE_ENCODER_AVAILABLE = True
except ImportError:
    SPARSE_ENCODER_AVAILABLE = False

try:
    from sentence_transformers.util import mine_hard_negatives  # v3.1+
    HARD_NEGATIVES_AVAILABLE = True
except ImportError:
    HARD_NEGATIVES_AVAILABLE = False

from transformers.trainer_utils import set_seed


@dataclass
class TrainingConfig:
    """训练配置类"""
    # 模型配置
    model_name_or_path: str = "sentence-transformers/all-mpnet-base-v2"
    model_cache_folder: str = "./models"
    output_dir: str = "./output"
    model_type: str = "dense"  # dense, sparse
    
    # 数据配置
    train_file: str = ""
    test_size: float = 0.1
    num_negatives: int = 5
    use_hard_negatives: bool = True
    
    # 训练配置
    num_train_epochs: int = 3
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    eval_strategy: str = "steps"
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 3
    logging_steps: int = 500
    fp16: bool = False
    bf16: bool = False
    
    # 硬件配置
    cuda_devices: str = "0"
    seed: int = 42
    
    # 其他配置
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False


class NegativeSampler:
    """负样本生成器"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
    
    def generate_random_negatives(self, num_negs: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """生成随机负样本"""
        positive_df = pd.DataFrame()
        negative_df = pd.DataFrame()

        grouped = self.df.groupby("standard_question")
        for name, group in tqdm(grouped, desc="Random negative sampling", total=len(grouped)):
            # 从除当前标准问外的其他相似问中随机选择n个样本作为负样本
            other_questions = self.df[self.df["standard_question"] != name]["similar_question"]
            if len(other_questions) >= num_negs:
                negative_samples = other_questions.sample(n=num_negs).values
            else:
                negative_samples = other_questions.sample(n=len(other_questions), replace=True).values
            
            negative_samples_df = pd.DataFrame({
                "standard_question": [name] * len(negative_samples), 
                "similar_question": negative_samples
            })
            positive_df = pd.concat([positive_df, group])
            negative_df = pd.concat([negative_df, negative_samples_df])

        return positive_df, negative_df
    
    def generate_hard_negatives(self, 
                              model: SentenceTransformer, 
                              num_negs: int = 5,
                              **kwargs) -> Dataset:
        """生成困难负样本 (需要 v3.1+)"""
        if not HARD_NEGATIVES_AVAILABLE:
            raise ImportError("Hard negatives mining requires sentence-transformers>=3.1.0")
        
        dataset = Dataset.from_dict({
            "anchor": self.df['standard_question'],
            "positive": self.df['similar_question'],
        })
        
        # 默认参数
        mine_params = {
            "range_min": 10,
            "range_max": 50,
            "max_score": 0.8,
            "margin": 0.1,
            "num_negatives": num_negs,
            "sampling_strategy": "random",
            "batch_size": 128,
            "use_faiss": True,
        }
        mine_params.update(kwargs)
        
        return mine_hard_negatives(
            dataset=dataset,
            model=model,
            **mine_params
        )


class LossEvaluator:
    """自定义损失评估器"""
    
    def __init__(self, 
                 data_loader: DataLoader, 
                 loss_model: nn.Module,
                 name: str = '',
                 device: Optional[torch.device] = None):
        self.data_loader = data_loader
        self.loss_model = loss_model
        self.name = name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 将损失模型移动到设备
        self.loss_model.to(self.device)
    
    def __call__(self, model, epoch: int = -1, steps: int = -1) -> float:
        """计算验证损失"""
        self.loss_model.eval()
        
        total_loss = 0
        num_batches = len(self.data_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.data_loader, desc=f"Evaluating {self.name}", disable=False):
                sentence_features, labels = batch
                # 移动数据到设备
                sentence_features = [
                    {k: v.to(self.device) for k, v in features.items()}
                    for features in sentence_features
                ]
                labels = labels.to(self.device)
                
                loss = self.loss_model(sentence_features, labels)
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        self.loss_model.train()
        
        return avg_loss


class UnifiedSentenceTransformerTrainer:
    """统一的 Sentence Transformer 训练器"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = self._setup_device()
        self.model = None
        self.trainer = None
        
        # 设置随机种子
        set_seed(config.seed)
        
        # 创建输出目录
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        
        # 注册清理函数
        atexit.register(self._cleanup)
    
    def _setup_device(self) -> torch.device:
        """设置GPU设备"""
        os.environ["CUDA_VISIBLE_DEVICES"] = self.config.cuda_devices
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if device.type == "cuda":
            print(f"使用GPU: {torch.cuda.get_device_name()}")
            print(f"CUDA版本: {getattr(torch.version, 'cuda', 'N/A')}")
            print(f"可用GPU数量: {torch.cuda.device_count()}")
        else:
            print("使用CPU训练")
        
        return device
    
    def _cleanup(self):
        """清理内存"""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f"清理内存时出错: {e}")
    
    def load_model(self) -> Union[SentenceTransformer, 'SparseEncoder']:
        """加载模型"""
        if self.config.model_type == "sparse":
            if not SPARSE_ENCODER_AVAILABLE:
                raise ImportError("稀疏编码器需要 sentence-transformers>=5.0.0")
            self.model = SparseEncoder(
                self.config.model_name_or_path,
                cache_folder=self.config.model_cache_folder,
                device=str(self.device)
            )
        else:
            self.model = SentenceTransformer(
                self.config.model_name_or_path,
                cache_folder=self.config.model_cache_folder,
                device=str(self.device)
            )
        
        print(f"已加载模型: {self.config.model_name_or_path}")
        return self.model
    
    def load_and_prepare_data(self, train_file: Optional[str] = None) -> Tuple[Dataset, Dataset]:
        """加载和准备训练数据"""
        train_file = train_file or self.config.train_file
        
        # 读取数据
        df = pd.read_csv(train_file, header=0, sep=",", encoding="utf-8", index_col=False)
        print(f"原始数据形状: {df.shape}")
        
        # 清理数据
        df = df.applymap(lambda x: re.sub(r'["""]', "", str(x)))
        df = df.dropna()
        print(f"清理后数据形状: {df.shape}")
        
        # 生成负样本
        sampler = NegativeSampler(df)
        
        if self.config.use_hard_negatives and HARD_NEGATIVES_AVAILABLE and self.model:
            # 使用困难负样本
            dataset = sampler.generate_hard_negatives(
                self.model, 
                num_negs=self.config.num_negatives
            )
        else:
            # 使用随机负样本
            positive_df, negative_df = sampler.generate_random_negatives(
                num_negs=self.config.num_negatives
            )
            
            # 创建标签
            positive_df['label'] = 1.0
            negative_df['label'] = 0.0
            all_examples_df = pd.concat([positive_df, negative_df])
            all_examples_df.rename(columns={
                "standard_question": "sentence1", 
                "similar_question": "sentence2"
            }, inplace=True)
            
            dataset = Dataset.from_dict({
                "sentence1": all_examples_df['sentence1'],
                "sentence2": all_examples_df['sentence2'],
                "label": all_examples_df['label'],
            })
        
        # 切分训练集和验证集
        dataset_split = dataset.train_test_split(
            test_size=self.config.test_size, 
            seed=self.config.seed, 
            shuffle=True
        )
        
        train_dataset = dataset_split["train"]
        eval_dataset = dataset_split["test"]
        
        print(f"训练集大小: {len(train_dataset)}")
        print(f"验证集大小: {len(eval_dataset)}")
        
        return train_dataset, eval_dataset
    
    def create_loss_function(self, dataset_format: str = "auto") -> nn.Module:
        """创建损失函数"""
        if self.model is None:
            raise ValueError("请先加载模型")
        
        # 根据数据格式选择损失函数
        if dataset_format == "triplet" or (dataset_format == "auto" and "anchor" in dataset_format):
            # (anchor, positive, negative) 格式
            return MultipleNegativesRankingLoss(self.model)
        else:
            # (sentence1, sentence2, score) 格式
            return CoSENTLoss(self.model)
    
    def create_evaluator(self, eval_dataset: Dataset, loss_function: Optional[nn.Module] = None):
        """创建评估器"""
        if "anchor" in eval_dataset.column_names:
            # Triplet 格式
            return TripletEvaluator(
                anchors=eval_dataset["anchor"],
                positives=eval_dataset["positive"],
                negatives=eval_dataset["negative"],
                name="triplet_eval"
            )
        else:
            # Pair 格式
            return EmbeddingSimilarityEvaluator(
                sentences1=eval_dataset["sentence1"],
                sentences2=eval_dataset["sentence2"],
                scores=eval_dataset["label"],
                main_similarity=SimilarityFunction.COSINE,
                name="similarity_eval"
            )
    
    def create_training_arguments(self) -> SentenceTransformerTrainingArguments:
        """创建训练参数"""
        return SentenceTransformerTrainingArguments(
            # 必需参数
            output_dir=self.config.output_dir,
            
            # 训练参数
            num_train_epochs=self.config.num_train_epochs,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            
            # 评估和保存
            eval_strategy=self.config.eval_strategy,
            eval_steps=self.config.eval_steps,
            save_strategy=self.config.eval_strategy,
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            logging_steps=self.config.logging_steps,
            
            # 最佳模型选择
            load_best_model_at_end=self.config.load_best_model_at_end,
            metric_for_best_model=self.config.metric_for_best_model,
            greater_is_better=self.config.greater_is_better,
        )
    
    def train(self, train_file: Optional[str] = None):
        """执行训练"""
        print("=" * 60)
        print("开始训练 Sentence Transformer 模型")
        print("=" * 60)
        
        # 1. 加载模型
        if self.model is None:
            self.load_model()
        
        # 2. 准备数据
        train_dataset, eval_dataset = self.load_and_prepare_data(train_file)
        
        # 3. 创建损失函数
        loss_function = self.create_loss_function()
        
        # 4. 创建评估器
        evaluator = self.create_evaluator(eval_dataset, loss_function)
        
        # 5. 创建训练参数
        args = self.create_training_arguments()
        
        # 6. 创建训练器
        self.trainer = SentenceTransformerTrainer(
            model=self.model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            loss=loss_function,
            # evaluator=evaluator,  # 可选
        )
        
        # 7. 开始训练
        print("开始训练...")
        self.trainer.train()
        
        # 8. 保存模型
        final_model_path = os.path.join(self.config.output_dir, "final")
        if self.model is not None:
            self.model.save_pretrained(final_model_path)
        print(f"模型已保存到: {final_model_path}")
        
        return self.model
    
    def evaluate(self, eval_dataset: Optional[Dataset] = None):
        """评估模型"""
        if self.model is None:
            raise ValueError("请先训练或加载模型")
        
        if eval_dataset is None:
            _, eval_dataset = self.load_and_prepare_data()
        
        evaluator = self.create_evaluator(eval_dataset)
        results = evaluator(self.model)
        
        print("评估结果:")
        if isinstance(results, dict):
            for metric, value in results.items():
                print(f"  {metric}: {value:.4f}")
        else:
            print(f"  评估分数: {results:.4f}")
        
        return results
    
    @classmethod
    def from_config_file(cls, config_file: str) -> 'UnifiedSentenceTransformerTrainer':
        """从配置文件创建训练器"""
        with open(config_file, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        
        config = TrainingConfig(**config_dict)
        return cls(config)
    
    def save_config(self, config_file: Optional[str] = None):
        """保存配置到文件"""
        if config_file is None:
            config_file = os.path.join(self.config.output_dir, "training_config.json")
        
        config_dict = self.config.__dict__.copy()
        # 移除敏感信息
        sensitive_keys = []  # 根据需要添加敏感配置键
        for key in sensitive_keys:
            if key in config_dict:
                config_dict[key] = "***HIDDEN***"
        
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        
        print(f"配置已保存到: {config_file}")


def main():
    """主函数示例"""
    parser = argparse.ArgumentParser(description="统一的 Sentence Transformer 训练器")
    parser.add_argument("--config", type=str, help="配置文件路径")
    parser.add_argument("--train_file", type=str, help="训练数据文件路径")
    parser.add_argument("--model_path", type=str, default="sentence-transformers/all-mpnet-base-v2", 
                       help="预训练模型路径")
    parser.add_argument("--output_dir", type=str, default="./output", help="输出目录")
    parser.add_argument("--model_type", type=str, default="dense", choices=["dense", "sparse"],
                       help="模型类型")
    
    args = parser.parse_args()
    
    if args.config:
        # 从配置文件加载
        trainer = UnifiedSentenceTransformerTrainer.from_config_file(args.config)
    else:
        # 使用命令行参数
        config = TrainingConfig(
            model_name_or_path=args.model_path,
            output_dir=args.output_dir,
            train_file=args.train_file,
            model_type=args.model_type
        )
        trainer = UnifiedSentenceTransformerTrainer(config)
    
    # 保存配置
    trainer.save_config()
    
    # 开始训练
    model = trainer.train(args.train_file)
    
    # 评估模型
    trainer.evaluate()
    
    print("训练完成!")


if __name__ == "__main__":
    main()