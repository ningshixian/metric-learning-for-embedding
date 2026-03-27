# 统一 Sentence Transformer 训练器使用说明

## 概述

这个统一训练器整合了您项目中不同版本的 sentence-transformer 训练功能，支持：

- **版本兼容性**: 支持 sentence-transformers v3.0+, v3.1+, v4.0+, v5.0+
- **模型类型**: 密集嵌入 (Dense) 和稀疏嵌入 (Sparse)
- **负样本策略**: 随机负样本和困难负样本挖掘
- **多种损失函数**: CoSENT, MultipleNegativesRanking 等
- **敏感信息保护**: 自动屏蔽配置中的敏感信息

## 版本差异处理

### v3.0 vs v3.1+
- v3.1+ 支持困难负样本挖掘 (`mine_hard_negatives`)
- 自动检测版本并回退到随机负样本

### v4.0+
- 改进的训练参数配置
- 更好的评估器支持

### v5.0+
- 支持稀疏编码器 (`SparseEncoder`)
- 自动检测并启用稀疏嵌入功能

## 快速开始

### 1. 基本使用

```python
from unified_sentence_transformer_trainer import UnifiedSentenceTransformerTrainer, TrainingConfig

# 创建配置
config = TrainingConfig(
    model_name_or_path="sentence-transformers/all-mpnet-base-v2",
    train_file="data/train_data.csv",
    output_dir="./output/my-model",
    num_train_epochs=3
)

# 创建训练器
trainer = UnifiedSentenceTransformerTrainer(config)

# 开始训练
model = trainer.train()

# 评估模型
results = trainer.evaluate()
```

### 2. 使用配置文件

```bash
# 使用配置文件训练
python unified_sentence_transformer_trainer.py --config config_example.json

# 或使用命令行参数
python unified_sentence_transformer_trainer.py \
    --train_file data/train_data.csv \
    --model_path sentence-transformers/all-mpnet-base-v2 \
    --output_dir ./output \
    --model_type dense
```

### 3. 稀疏嵌入训练 (v5.0+)

```python
config = TrainingConfig(
    model_name_or_path="naver/splade-cocondenser-ensembledistil",
    model_type="sparse",
    train_file="data/train_data.csv",
    output_dir="./output/sparse-model"
)

trainer = UnifiedSentenceTransformerTrainer(config)
model = trainer.train()
```

## 数据格式要求

训练数据应为 CSV 格式，包含以下列：

```csv
standard_question,similar_question
"如何注册账户？","怎么创建新账号？"
"如何注册账户？","账户注册流程是什么？"
"忘记密码怎么办？","密码忘了怎么找回？"
```

## 配置参数说明

### 模型配置
- `model_name_or_path`: 预训练模型路径
- `model_cache_folder`: 模型缓存目录
- `model_type`: 模型类型 ("dense" 或 "sparse")

### 数据配置
- `train_file`: 训练数据文件路径
- `test_size`: 验证集比例 (0.1 = 10%)
- `num_negatives`: 每个正样本对应的负样本数量
- `use_hard_negatives`: 是否使用困难负样本挖掘

### 训练配置
- `num_train_epochs`: 训练轮数
- `learning_rate`: 学习率
- `warmup_ratio`: 预热比例
- `per_device_train_batch_size`: 训练批次大小
- `eval_strategy`: 评估策略 ("steps" 或 "epoch")

### 硬件配置
- `cuda_devices`: 使用的GPU设备 (如 "0,1")
- `fp16`: 是否使用半精度训练
- `bf16`: 是否使用 BFloat16

## 功能特性

### 1. 自动版本检测
```python
# 自动检测可用功能
if HARD_NEGATIVES_AVAILABLE:
    # 使用困难负样本
else:
    # 回退到随机负样本

if SPARSE_ENCODER_AVAILABLE:
    # 支持稀疏编码器
```

### 2. 负样本生成
```python
# 随机负样本
sampler = NegativeSampler(df)
pos_df, neg_df = sampler.generate_random_negatives(num_negs=5)

# 困难负样本 (v3.1+)
dataset = sampler.generate_hard_negatives(model, num_negs=5)
```

### 3. 多种损失函数
```python
# 自动选择损失函数
if dataset_format == "triplet":
    loss = MultipleNegativesRankingLoss(model)
else:
    loss = CoSENTLoss(model)
```

### 4. 敏感信息保护
```python
# 保存配置时自动屏蔽敏感信息
trainer.save_config()  # 敏感信息被替换为 "***HIDDEN***"
```

## 迁移指南

### 从旧版本代码迁移

#### v3 版本迁移
```python
# 旧代码
from trainer_sbert_v3 import train
train()

# 新代码
from unified_sentence_transformer_trainer import UnifiedSentenceTransformerTrainer, TrainingConfig
config = TrainingConfig.from_config_file("stella.json")
trainer = UnifiedSentenceTransformerTrainer(config)
trainer.train()
```

#### v3.1 版本迁移
```python
# 旧代码
dataset = mine_hard_negatives(dataset, model, ...)

# 新代码
sampler = NegativeSampler(df)
dataset = sampler.generate_hard_negatives(model, num_negs=5)
```

## 故障排除

### 1. 版本兼容性问题
```
ImportError: cannot import name 'mine_hard_negatives'
```
**解决**: 升级到 sentence-transformers>=3.1.0 或设置 `use_hard_negatives=False`

### 2. GPU 内存不足
```
RuntimeError: CUDA out of memory
```
**解决**: 减少 `per_device_train_batch_size` 或启用 `fp16=True`

### 3. 稀疏编码器不可用
```
ImportError: cannot import name 'SparseEncoder'
```
**解决**: 升级到 sentence-transformers>=5.0.0

## 最佳实践

1. **数据准备**: 确保训练数据质量，至少 1000+ 样本对
2. **超参数调优**: 从默认配置开始，逐步调整学习率和批次大小
3. **硬件选择**: 使用 GPU 训练，启用混合精度加速
4. **版本管理**: 记录使用的 sentence-transformers 版本
5. **模型评估**: 使用多个评估指标验证模型效果

## 示例完整流程

```python
# 1. 准备配置
config = TrainingConfig(
    model_name_or_path="sentence-transformers/all-mpnet-base-v2",
    train_file="data/faq_pairs.csv",
    output_dir="./models/faq-model",
    num_train_epochs=5,
    use_hard_negatives=True,
    num_negatives=10
)

# 2. 创建训练器
trainer = UnifiedSentenceTransformerTrainer(config)

# 3. 保存配置
trainer.save_config()

# 4. 训练模型
model = trainer.train()

# 5. 评估效果
results = trainer.evaluate()
print(f"模型效果: {results}")

# 6. 使用模型
sentences = ["用户问题1", "用户问题2"]
embeddings = model.encode(sentences)
similarity = model.similarity(embeddings, embeddings)
```

## 联系和支持

如有问题或建议，请参考项目文档或提交 Issue。