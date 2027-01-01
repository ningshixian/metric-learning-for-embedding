> **已归档（2027-01）**：本仓已与姊妹仓合并升级为 [embedding-rerank-lab](https://github.com/ningshixian/embedding-rerank-lab)（中文 FAQ/检索最小可复现基准与选型笔记），后续更新都在新仓。本仓历史含上游 vendored 整包/拷贝实现，新仓已全部移除、不迁移副本，归属见新仓 ATTRIBUTION.md。本仓只读留档。
>
> ---

# metric-learning-for-embedding

> **项目定位**：度量学习与对比学习的损失函数整理仓。价值在下面的三层分类 taxonomy 与选型指南，以及 `metric_learning/`、`contrastive_learning/`、`classification_margin/` 三个目录的自有整理实现（约 51 个文件）。
>
> **来源与边界（重要）**：`pytorch_metric_learning/` 目录是上游开源项目 [pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning) 的整包 vendored 副本（313 个文件），**不是本仓作者的原创代码**，保留仅作对照参考，其许可证与归属以上游为准。部分 loss 实现参考了 sentence-transformers 的同类实现并做了整理与审查修复。
>
> **姊妹仓**：排序视角见 [learning_to_rank](https://github.com/ningshixian/learning_to_rank)；本仓管 embedding 表征，姊妹仓管候选排序。

---

# 损失函数整理总览

```text
.
├── metric_learning/
├── contrastive_learning/
└── classification_margin/
```

重点：
- 把“度量学习”和“对比学习”两条主线彻底分开
- 把分类边界类损失单独放到 `classification_margin/`
- 已对当前 loss 实现做过一轮代码审查，并修复了已确认的实现错误

## 1. `metric_learning/`

这一层放直接约束嵌入距离结构的损失。核心目标是让正样本更近、负样本更远，或者让类内更紧、类间更分离。

代表文件：
- `ContrastiveLoss.py`
- `OnlineContrastiveLoss.py`
- `CosineSimilarityLoss.py`
- `TripletLoss.py`
- `triplet_loss.py`
- `BatchHardTripletLoss.py`
- `BatchAllTripletLoss.py`
- `BatchSemiHardTripletLoss.py`
- `BatchHardSoftMarginTripletLoss.py`
- `MegaBatchMarginLoss.py`
- `GlobalOrthogonalRegularizationLoss.py`

适合的问题：
- 已有正负样本对
- 已有类别标签，可在 batch 内构造 triplet
- 需要 hard negative / semi-hard negative mining

简单选型：
- 二元正负对：先看 `ContrastiveLoss.py`
- 有类别标签且每类至少 2 个样本：先看 batch triplet 系列
- 想强化 hardest negative 信号：看 `OnlineContrastiveLoss.py` 或 `MegaBatchMarginLoss.py`
- 已有连续相似度标签：看 `CosineSimilarityLoss.py`

## 2. `contrastive_learning/`

这一层放以对比学习、排序学习、in-batch negatives、蒸馏和嵌入压缩为核心的损失。这里的大部分实现更贴近文本检索、语义匹配和句向量训练场景。

### 2.1 检索 / In-batch negatives

代表文件：
- `MultipleNegativesRankingLoss.py`
- `CachedMultipleNegativesRankingLoss.py`
- `MultipleNegativesSymmetricRankingLoss.py`
- `CachedMultipleNegativesSymmetricRankingLoss.py`
- `GISTEmbedLoss.py`
- `CachedGISTEmbedLoss.py`
- `ContrastiveTensionLoss.py`
- `info_nce_dist.py`

适合的问题：
- query-positive 成对训练
- 检索任务，希望把同 batch 其它样本当负样本
- 希望利用 cached loss 扩大等效 batch

经验上：
- 默认起点通常是 `MultipleNegativesRankingLoss.py`
- batch 太小但还想保留大 batch 训练信号时，看 cached 版本
- 已有 teacher / guide 模型做假负样本过滤时，看 `GISTEmbedLoss.py`

### 2.2 相似度排序

代表文件：
- `CoSENTLoss.py`
- `AnglELoss.py`

适合的问题：
- STS
- 句对连续分数监督
- 更关心排序一致性，而不是简单回归误差

经验上：
- `CoSENTLoss.py` 往往比直接 cosine regression 信号更强
- `AnglELoss.py` 可以看作 CoSENT 的角度版本

### 2.3 蒸馏 / 教师学生

代表文件：
- `MSELoss.py`
- `MarginMSELoss.py`
- `DistillKLDivLoss.py`

适合的问题：
- 用 teacher embedding 或 teacher score 蒸馏 student
- 希望保留 teacher 的相对排序和分布信息

粗略选择：
- 拟合 teacher embedding：`MSELoss.py`
- 拟合正负样本间 margin：`MarginMSELoss.py`
- 拟合 teacher 的 soft ranking 分布：`DistillKLDivLoss.py`

### 2.4 多尺度 / 多层训练包装器

代表文件：
- `AdaptiveLayerLoss.py`
- `MatryoshkaLoss.py`
- `Matryoshka2dLoss.py`

适合的问题：
- 部署时需要可裁剪 embedding 维度
- 希望减少推理层数
- 一个模型兼容多种推理预算

### 2.5 其他相关实现

这个目录里还保留了一些和对比学习主线相邻的实现：
- `train_stsb_simcse.py`
- `siamese_contrastive.py`：PyTorch 版 Siamese + contrastive loss 示例
- `rdrop_model.py`：PyTorch 版 R-Drop 交叉熵损失工具

它们不是 sentence-transformers 风格的标准 loss 类，但仍属于对比学习 / 正则化训练链路的一部分。

## 3. `classification_margin/`

这一层放分类边界、角度间隔、softmax 变体和 OHEM 一类损失。它们不属于度量学习或对比学习主线，但经常用于表征学习阶段或分类头训练。

代表文件：
- `SoftmaxLoss.py`
- `amsoftmax.py`
- `aamsoftmax.py`
- `partial_fc_amsoftmax.py`
- `margin_softmax.py`
- `large_margin_softmax.py`
- `pc_softmax.py`
- `group_loss.py`
- `ohem_loss.py`
- `label_smooth.py`
- `taylor_softmax.py`
- `test.py`

适合的问题：
- 分类边界增强
- 角度间隔 / margin softmax
- hard example mining
- label smoothing / softmax 变体对比

## 4. 选型速查

如果你的任务是：

- 二元正负样本对监督：看 `metric_learning/ContrastiveLoss.py`
- 类别监督下做 triplet mining：看 `metric_learning/BatchHardTripletLoss.py`
- 文本检索 / query-positive 对比训练：看 `contrastive_learning/MultipleNegativesRankingLoss.py`
- STS / 连续相似度排序：看 `contrastive_learning/CoSENTLoss.py`
- teacher-student 蒸馏：看 `contrastive_learning/MSELoss.py`、`contrastive_learning/MarginMSELoss.py`、`contrastive_learning/DistillKLDivLoss.py`
- 多维度或多层裁剪部署：看 `contrastive_learning/MatryoshkaLoss.py`、`contrastive_learning/AdaptiveLayerLoss.py`
- 分类边界或 margin softmax：看 `classification_margin/`

## 5. 当前结论

删掉 dense prediction 之后，仓库主题更聚焦了：
- `metric_learning/` 负责距离结构学习
- `contrastive_learning/` 负责检索、排序、蒸馏和嵌入压缩
- `classification_margin/` 负责分类边界类损失

这比之前“分割损失、分类损失、对比学习损失混在一起”的结构更清楚，也更适合后续继续做专题整理。

## 6. 本轮修复

本轮对现有 loss 实现做了逐个审查，并修复了这些确定性问题：
- `metric_learning/TripletLoss.py`
  欧氏距离和曼哈顿距离原来错误地走了 similarity 路径，现已改为真正的 pairwise distance。
- `metric_learning/MegaBatchMarginLoss.py`
  mini-batch 版本的反向传播触发条件写错，导致中间分块可能不回传梯度；现已修正，并补了训练态恢复。
- `metric_learning/GlobalOrthogonalRegularizationLoss.py`
  batch size 小于 2 时会出现无意义的除法；现已改为返回零损失，避免异常值。
- `classification_margin/aamsoftmax.py`
  原实现依赖不存在的 `utils.accuracy`；现已内置 top-k accuracy 计算。
- `classification_margin/pc_softmax.py`
  初始化时硬编码 `.cuda()`；现已改为 buffer 注册，支持 CPU 和延后迁移设备。
- `contrastive_learning/info_nce_dist.py`
  原实现把张量直接分配到 CUDA，CPU / 非 CUDA 环境下不可用；现已改为跟随输入设备，并补充分布式初始化检查。
- `contrastive_learning/siamese_contrastive.py`
  增加了最小样本数检查，避免类别样本不足时在构造 pairs 阶段静默失败。
- `classification_margin/label_smooth.py`
- `classification_margin/large_margin_softmax.py`
- `classification_margin/taylor_softmax.py`
- `classification_margin/ohem_loss.py`
  这些文件原来会在模块导入阶段硬依赖 `*_cpp` 扩展；现已改成懒加载，只有使用对应加速版本时才报清晰错误。

## 7. 验证范围

已完成的验证：
- 使用 `/opt/homebrew/bin/python3.10 -m py_compile` 对 `metric_learning/`、`contrastive_learning/`、`classification_margin/` 全量静态编译
- 对修复过的关键模块做了最小运行验证，包括：
  `aamsoftmax`、`pc_softmax`、`TripletLoss`、`MegaBatchMarginLoss`、`GlobalOrthogonalRegularizationLoss`、`siamese_contrastive`
- 确认仓库内已无真实的 `keras` / `tensorflow` / `bert4keras` 运行依赖

## 8. 备注

仓库里仍有少量历史实现依赖可选本地扩展，但现在会以“按需报错”的方式工作，而不是导入阶段直接失败。主要是：
- 若干 `*_cpp` 扩展对应的 V3 / 加速实现

另外，还有两类内容没有在这轮强行重写：
- 某些上游 `sentence-transformers` 风格 loss 会返回配置字典或多项 loss 字典，这是它们当前设计的一部分，不在本轮“错误修复”范围内
- 一些 `__main__` 示例段仍然默认使用 CUDA，只影响手工示例运行，不影响 loss 类本身的导入和调用

因此，这份整理的重点是“分类清晰、引用一致、便于继续维护”，不是把所有历史脚本都改造成可直接运行的独立项目。
