#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一 Sentence Transformer 训练器使用示例
"""

import os
import pandas as pd
from unified_sentence_transformer_trainer import UnifiedSentenceTransformerTrainer, TrainingConfig

def create_sample_data():
    """创建示例训练数据"""
    sample_data = [
        ("如何注册账户？", "怎么创建新账号？"),
        ("如何注册账户？", "账户注册流程是什么？"),
        ("如何注册账户？", "新用户如何注册？"),
        ("忘记密码怎么办？", "密码忘了怎么找回？"),
        ("忘记密码怎么办？", "如何重置密码？"),
        ("忘记密码怎么办？", "密码重置流程"),
        ("如何充值？", "怎么给账户充钱？"),
        ("如何充值？", "充值方式有哪些？"),
        ("如何充值？", "如何向账户添加资金？"),
        ("客服电话是多少？", "联系客服的电话号码"),
        ("客服电话是多少？", "客服热线是什么？"),
        ("客服电话是多少？", "怎么联系人工客服？"),
    ]
    
    df = pd.DataFrame(sample_data, columns=["standard_question", "similar_question"])
    return df

def main():
    """主函数"""
    print("=" * 60)
    print("统一 Sentence Transformer 训练器 - 示例")
    print("=" * 60)
    
    # 1. 创建示例数据
    print("1. 创建示例数据...")
    df = create_sample_data()
    
    # 确保数据目录存在
    os.makedirs("./data", exist_ok=True)
    train_file = "./data/sample_train_data.csv"
    df.to_csv(train_file, index=False, encoding='utf-8')
    print(f"示例数据已保存到: {train_file}")
    print(f"数据形状: {df.shape}")
    print("数据预览:")
    print(df.head())
    
    # 2. 创建配置
    print("\n2. 创建训练配置...")
    config = TrainingConfig(
        # 模型配置 - 使用较小的模型进行快速测试
        model_name_or_path="sentence-transformers/all-MiniLM-L6-v2",
        model_cache_folder="./models",
        output_dir="./output/sample-model",
        model_type="dense",
        
        # 数据配置
        train_file=train_file,
        test_size=0.2,  # 20% 作为验证集
        num_negatives=3,  # 减少负样本数量以适应小数据集
        use_hard_negatives=False,  # 小数据集使用随机负样本
        
        # 训练配置 - 使用较小的参数进行快速训练
        num_train_epochs=2,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="steps",
        eval_steps=10,
        save_steps=10,
        save_total_limit=2,
        logging_steps=5,
        fp16=False,  # 兼容性考虑
        bf16=False,
        
        # 硬件配置
        cuda_devices="0",
        seed=42,
        
        # 其他配置
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )
    
    print("训练配置:")
    print(f"  模型: {config.model_name_or_path}")
    print(f"  输出目录: {config.output_dir}")
    print(f"  训练轮数: {config.num_train_epochs}")
    print(f"  批次大小: {config.per_device_train_batch_size}")
    
    # 3. 创建训练器
    print("\n3. 创建训练器...")
    trainer = UnifiedSentenceTransformerTrainer(config)
    
    # 4. 保存配置
    print("\n4. 保存配置...")
    trainer.save_config()
    
    # 5. 开始训练
    print("\n5. 开始训练...")
    try:
        model = trainer.train()
        print("✅ 训练完成!")
        
        # 6. 评估模型
        print("\n6. 评估模型...")
        results = trainer.evaluate()
        print(f"评估结果: {results}")
        
        # 7. 测试模型效果
        print("\n7. 测试模型效果...")
        test_sentences = [
            "如何注册新账户？",
            "忘记密码了怎么办？",
            "充值方式有哪些？",
            "客服电话多少？"
        ]
        
        print("测试句子编码:")
        embeddings = model.encode(test_sentences)
        print(f"嵌入向量形状: {embeddings.shape}")
        
        # 计算相似度
        from sentence_transformers.util import cos_sim
        similarities = cos_sim(embeddings, embeddings)
        print("相似度矩阵:")
        print(similarities.numpy())
        
        print("\n✅ 示例运行完成!")
        print(f"训练好的模型保存在: {config.output_dir}/final")
        
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()