# WaferProject：基于 Conformal Risk Control 的晶圆缺陷检测

WaferProject 是一个围绕 Conformal Risk Control，简称 CRC，构建的晶圆缺陷检测项目。它不仅关注平均分类指标，还强调在给定风险预算下，对关键缺陷的漏检风险进行约束与控制。

当前公开版本按照 GitHub 仓库的使用方式进行了整理：代码、配置和可复现实验命令保留在仓库中，而数据集、模型权重、论文源文件等大体积本地资产默认不纳入版本控制。

## 项目亮点

1. 支持多标签晶圆缺陷分类训练，并可切换不同 backbone。
2. 支持在给定风险预算下，使用 CRC 对各类别阈值进行校准。
3. 支持有限样本校正、alpha sweep、weighted CRC、cross-calibration 等多种策略对比。
4. 支持从实验结果中重建论文用表格和图片。

## 方法概览

本项目控制的是关键缺陷上的加权漏检风险：

$$
E\left[ \sum_{k \in K_{crit}} w_k \cdot \mathbb{I}(\hat{y}_k=0, y^*_k=1) \right] \leq \alpha
$$

当前主线默认设置：

1. 数据集：wafermap
2. 默认模型：resnet18
3. 默认风险预算：alpha = 0.005
4. 当前 8 个缺陷类别全部视为关键缺陷

## 仓库结构

核心代码：

1. [config.py](config.py)：全局项目配置
2. [train.py](train.py)：模型训练与 CRC 校准
3. [crc.py](crc.py)：CRC 核心实现
4. [model.py](model.py)：模型与 backbone 定义
5. [inference.py](inference.py)：模型加载与推理流程
6. [experiment_baseline_comparison.py](experiment_baseline_comparison.py)：baseline 对照实验
7. [experiment_calibration_strategies.py](experiment_calibration_strategies.py)：有限样本校正、cross-calibration、校准集规模实验
8. [experiment_alpha_sweep.py](experiment_alpha_sweep.py)：不同 alpha 下的风险权衡实验
9. [experiment_weighted_crc.py](experiment_weighted_crc.py)：weighted CRC 对照实验
10. [experiment_model_comparison.py](experiment_model_comparison.py)：不同 backbone 对照实验
11. [build_paper_assets.py](build_paper_assets.py)：根据结果重建论文表格和图片

产物目录：

1. [data/](data)：数据文件预期存放目录
2. [checkpoints/](checkpoints)：模型权重和校准 JSON 的预期存放目录
3. [results/](results)：实验输出与生成产物目录

## 安装说明

公开版本不强制要求固定的 conda 环境名称。只要 Python 环境满足依赖即可运行。

推荐 Python 版本：

1. Python 3.9
2. Python 3.10
3. Python 3.11

安装依赖：

```bash
python -m pip install -r requirements.txt
```

如果你的机器上有多个 Python，可将 `python` 替换为你自己的解释器路径。

主要依赖见 [requirements.txt](requirements.txt)：torch、torchvision、numpy、scikit-learn、timm、matplotlib、seaborn。

## 数据与模型下载

当前仓库默认不直接包含完整数据集和大体积预训练权重，而是保留目录结构，并在 README 中说明这些外部文件应当放到哪里。


本地预期路径：

1. 数据集文件：[data/wafermap_data.npz](data)
2. 示例模型权重：[checkpoints/resnet18_best_model.pt](checkpoints)
3. 示例校准文件：[checkpoints/resnet18_crc_calibration.json](checkpoints)

预留的公开下载位置：

1. 数据集下载：(https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets)
2. 预训练模型下载：仓库里的release


下载完成后，请将文件放入对应的 [data/](data) 或 [checkpoints/](checkpoints) 目录。



## 快速开始

运行实验前，请先确认以下条件：

1. 数据集文件已经放在 [data/](data) 中
2. 如果要复用预训练模型，所需 checkpoint 已放在 [checkpoints/](checkpoints) 中
3. 当前工作目录为仓库根目录

如果你想基于已有权重和结果快速复现实验，可直接运行：

```bash
python -u experiment_baseline_comparison.py --model resnet18 --seeds 42 52 62 --alpha 0.005
python -u experiment_calibration_strategies.py --model resnet18 --seeds 42 52 62 --alpha 0.005 --k-folds 5
python -u experiment_alpha_sweep.py --model resnet18 --seeds 42 52 62 --alphas 0.001 0.0025 0.005 0.01 0.02
python -u experiment_weighted_crc.py --model resnet18 --seeds 42 52 62 --alpha 0.005
python -u experiment_model_comparison.py --models simple_cnn resnet18 convnext_tiny deit_s --seeds 42 52 62 --alpha 0.005
```

如果你想根据已有结果重建论文表格和图片，可运行：

```bash
python -u build_paper_assets.py
```

## 完整复现流程

如果你想从训练开始完整复现，建议按下面顺序执行：

1. 检查 [config.py](config.py) 中的默认配置
2. 训练模型并执行 CRC 校准
3. 运行各类对照实验
4. 按需重新生成汇总资产

从头训练：

```bash
python -u train.py
```

运行主要实验：

```bash
python -u experiment_baseline_comparison.py --model resnet18 --seeds 42 52 62 --alpha 0.005
python -u experiment_calibration_strategies.py --model resnet18 --seeds 42 52 62 --alpha 0.005 --k-folds 5
python -u experiment_alpha_sweep.py --model resnet18 --seeds 42 52 62 --alphas 0.001 0.0025 0.005 0.01 0.02
python -u experiment_weighted_crc.py --model resnet18 --seeds 42 52 62 --alpha 0.005
python -u experiment_model_comparison.py --models simple_cnn resnet18 convnext_tiny deit_s --seeds 42 52 62 --alpha 0.005
python -u build_paper_assets.py
```

如果你只想运行有限样本校正对比，而不运行 cross-calibration 和 calibration-size 部分，可使用：

```bash
python -u experiment_calibration_strategies.py --model resnet18 --seeds 42 52 62 --alpha 0.005 --skip-kfold --skip-calsize
```

## 输出内容

常见输出文件如下：

1. [train.py](train.py)：`results/training_results_*.json`
2. [experiment_baseline_comparison.py](experiment_baseline_comparison.py)：`results/baseline_comparison_*.json`
3. [experiment_calibration_strategies.py](experiment_calibration_strategies.py)：`results/calibration_strategy_comparison_*.json`
4. [experiment_alpha_sweep.py](experiment_alpha_sweep.py)：`results/alpha_sweep_*.json`
5. [experiment_weighted_crc.py](experiment_weighted_crc.py)：`results/weighted_crc_*.json`
6. [experiment_model_comparison.py](experiment_model_comparison.py)：`results/model_comparison_*.json`
7. [build_paper_assets.py](build_paper_assets.py)：`results/paper_assets/tables/*.tex` 和 `results/paper_assets/figures/*.png`

当前仓库已经支持在多个实验族中按缺陷类别输出 threshold、recall、precision 和 risk contribution 等指标。

## 推理示例

如果你已经有训练好的模型权重和 CRC 校准文件，可以使用 [inference.py](inference.py) 进行推理：

```python
from config import ProjectConfig
from inference import CRCInferencePipeline

config = ProjectConfig()
pipeline = CRCInferencePipeline(
    config,
    model_path="checkpoints/resnet18_best_model.pt",
    calibration_path="checkpoints/resnet18_crc_calibration.json",
)
```

运行前请确保这两个文件已经存在于本地对应路径中。

## 常见问题

### 为什么 README 里直接使用 `python`？

因为公开版本不绑定某个固定环境名称。你可以使用 conda、venv 或系统 Python，只要依赖安装完整即可。

### 为什么数据和 checkpoint 不直接放在仓库里？

因为它们体积较大，不适合放进一个轻量的 GitHub 普通仓库。更合理的做法是单独托管，再在 README 中说明下载位置。

### 为什么 `train.py` 的命令行参数不多？

[train.py](train.py) 当前主要依赖 [config.py](config.py) 中定义的默认配置。它更像一个稳定的训练入口，而不是一个高度参数化的通用 CLI。

### 如果我只想复现论文主结论，应该怎么做？

优先复用已有 checkpoint，直接运行实验脚本，并在最后根据 JSON 结果重建汇总资产。通常这比从头训练所有模型更稳定，也更节省时间。
