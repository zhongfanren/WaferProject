# 复现实验

请从仓库根目录运行。所有命令使用当前环境的 Python，训练与结果生成会写入同名输出。完整复现需要自行准备数据与预训练权重。

## 1. 环境与输入

工作环境使用 PyTorch 2.7.1、timm 1.0.22、NumPy 2.0.2、scikit-learn 1.6.1、SciPy 1.13.1 和 pandas 2.3.3。完整训练使用支持 BF16 的 CUDA 设备。画图时请安装微软雅黑或 Noto Sans CJK SC。

| 输入 | 位置和要求 |
|---|---|
| [MixedWM38](https://github.com/Junliangwangdhu/WaferMap) | 将含 arr_0 和 arr_1 的原始数组放在 `data/wafermap_data.npz`。首次训练需要能加载 timm 的 ResNet18 预训练权重。 |
| [MIR-WM811K](http://mirlab.org/dataset/public/) | 使用原始发布包 `data/MIR-WM811K.zip`。仅读取可信来源的 pickle。此处使用带 lotName 的 Python 版本，授权及引用见 [NOTICE](../ijpr/NOTICE.txt)。 |

数据源引用包括 Wu, Jang and Chen (2015), [Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets](https://doi.org/10.1109/TSM.2014.2364237)，以及 [MIR-WM811K: Dataset for wafer map failure pattern recognition (2015)](http://mirlab.org/dataset/public/)。

## 2. 训练和评分

```bash
python -m experiments.review.train --batch-size 64
python -m experiments.review.train --batch-size 256
python -m ijpr.prepare data/MIR-WM811K.zip
python -m ijpr.fit_lots
```

前两条命令先去掉逐像素重复的图，再按种子分别训练，输出保存在 `results/review/batch64/` 和 `results/review/`。后两条命令按批次分离训练、验证、校准和测试，结果在 `results/ijpr/`。各模型分别保存在 `checkpoints/review/`、`checkpoints/ijpr/`。

## 3. 复核与容量决策

已有以上各组权重、分数和数据时可从这里开始。

```bash
python -m ijpr.views
python -m ijpr.context
python -m ijpr.extension
python -m ijpr.robustness
python -m ijpr.verify
python -m ijpr.report
python -m ijpr.workbook
```

按顺序计算方向特征、同批次信息、策略对照和稳健性。验证程序重放已导出的策略，并进行次序统计量模拟。最后两条命令从 CSV 生成本地 PDF 与 Excel。报告按完整的三组五种子结果设计。

自动漏标风险的分母是全部到达图。按批次评估时先对批内取平均，再对批次等权平均。成本是自动漏报、误报与整张图复核的情景费用之和。复核容量约束针对长期比例。它不保证任一班次的送审数量都有上限。

## 4. 可选实验与旧命令

- 初版联合定价与排序试验分别运行 `python -m ijpr.run` 和 `python -m ijpr.study`。
- 去重基线依次运行 `python -m experiments.review.eval --batch-size 64` 和 `python -m experiments.review.eval --batch-size 256`，再运行 `python -m experiments.review.verify`。校准敏感性及制表入口分别为 `experiments.review.sensitivity`、`experiments.review.tables`。历史权重审计 `experiments.review.audit` 额外需要旧版 ResNet18 权重。
- 旧版训练入口为 `python -m wafer.train`。旧对照的参数示例见 `python -m experiments.legacy.baseline_comparison --help`。旧程序可能复用同一权重重新划分数据，禁止将这种重划分视作独立重训。历史 JSON 用于追溯，不能替代新实验结果。
- 原 `from config import ProjectConfig` 改为 `from wafer.config import ProjectConfig`。类名保持不变。其余共用模块也使用 `wafer.` 前缀。
