# Sentence Transformer 训练器整理总结

## 🎯 整理成果

我已经将您项目中的多个 sentence-transformers 训练文件整理成了一个统一的类，主要包含以下文件：

### 📁 新增文件

1. **`unified_sentence_transformer_trainer.py`** - 核心统一训练器
2. **`config_example.json`** - 配置文件示例  
3. **`example_usage.py`** - 使用示例脚本
4. **`README_unified_trainer.md`** - 详细使用说明
5. **`requirements.txt`** - 更新的依赖文件

## 🔧 核心功能

### 版本兼容性
- ✅ **v3.0+**: 基础训练功能
- ✅ **v3.1+**: 困难负样本挖掘 (`mine_hard_negatives`)
- ✅ **v4.0+**: 改进的训练参数和评估器
- ✅ **v5.0+**: 稀疏编码器支持 (`SparseEncoder`)

### 训练策略
- 🔄 **随机负样本**: 适用于所有版本
- ⚡ **困难负样本**: v3.1+ 自动启用
- 📊 **多种损失函数**: CoSENT, MultipleNegativesRanking
- 🎯 **自动数据格式检测**: Triplet vs Pair 格式

### 安全特性
- 🔒 **敏感信息屏蔽**: 配置文件自动隐藏敏感数据
- 🛡️ **版本检测**: 自动检测可用功能并回退
- 💾 **内存管理**: 自动GPU内存清理

## 📋 整合的原始文件

| 原始文件 | 功能 | 整合到新类中的部分 |
|---------|------|------------------|
| `negative_generate.py` | 负样本生成 | `NegativeSampler` 类 |
| `loss_evaluator.py` | 损失评估 | `LossEvaluator` 类 |
| `trainer_sbert_v3.py` | v3.0 训练 | 核心训练逻辑 |
| `trainer_sbert_v3_1.py` | v3.1 训练 | 困难负样本支持 |
| `v4-fine-tuning-embedding.ipynb` | v4.0 训练 | 现代训练参数 |
| `v5-fine-tuning-sparse-embedding.ipynb` | v5.0 稀疏训练 | 稀疏编码器支持 |

## 🚀 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 基本使用
```python
from unified_sentence_transformer_trainer import UnifiedSentenceTransformerTrainer, TrainingConfig

# 创建配置
config = TrainingConfig(
    model_name_or_path="sentence-transformers/all-mpnet-base-v2",
    train_file="data/train_data.csv",
    output_dir="./output/my-model"
)

# 训练模型
trainer = UnifiedSentenceTransformerTrainer(config)
model = trainer.train()
```

### 3. 运行示例
```bash
python example_usage.py
```

## 🔄 版本升级建议

### 从旧代码迁移
```python
# 旧代码
from trainer_sbert_v3 import train
train()

# 新代码  
from unified_sentence_transformer_trainer import UnifiedSentenceTransformerTrainer, TrainingConfig
config = TrainingConfig(...)
trainer = UnifiedSentenceTransformerTrainer(config)
trainer.train()
```

## 📊 优势对比

| 特性 | 旧版本 | 新统一版本 |
|-----|--------|-----------|
| 版本兼容 | ❌ 单一版本 | ✅ 多版本支持 |
| 代码复用 | ❌ 重复代码 | ✅ 统一接口 |
| 配置管理 | ❌ 分散配置 | ✅ 集中配置 |
| 安全性 | ❌ 无保护 | ✅ 敏感信息屏蔽 |
| 易用性 | ❌ 复杂设置 | ✅ 简单易用 |

## 🛠️ 自定义扩展

### 添加新的负样本策略
```python
class CustomSampler(NegativeSampler):
    def generate_custom_negatives(self, ...):
        # 自定义负样本逻辑
        pass
```

### 添加新的评估器
```python
def create_custom_evaluator(self, eval_dataset):
    # 自定义评估逻辑
    return CustomEvaluator(...)
```

## 📝 注意事项

1. **版本依赖**: 确保安装正确的 sentence-transformers 版本
2. **GPU 内存**: 根据显存调整 `batch_size` 
3. **数据格式**: CSV 文件需包含 `standard_question,similar_question` 列
4. **敏感信息**: 配置文件会自动屏蔽敏感信息

## 🤝 后续维护

- 定期更新 sentence-transformers 版本兼容性
- 根据新版本功能扩展训练器
- 优化训练性能和内存使用
- 增加更多评估指标和可视化

---

**总结**: 通过这次整理，您的项目现在拥有了一个统一、安全、易用的 sentence-transformer 训练器，支持多个版本的功能，同时保护敏感信息。所有原始功能都得到保留并得到增强。