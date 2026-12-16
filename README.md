# WaferProject · Cost-sensitive CRC

本分支研究多标签晶圆缺陷排查。给定任意已训练分类器的分数、误报和漏报价格，程序生成排查清单，用独立校准集控制每张晶圆真实缺陷中被漏掉的加权份额。模型无关指后处理不需要模型内部信息。不同模型仍需分别拟合分数映射、校准和评估。

[方法与接口](docs/cost_crc.md) · [第一轮结果](docs/cost_crc_results.md) · [第二轮跨标签校正与对照](docs/conditional_results.md) · [有限样本成本界](docs/finite_cost.md)

[第三轮实验与复现](docs/boundary_results.md) · [局部成本差、收敛条件与单路径高概率保证](docs/local_regret.md)

## 快速检查

从仓库根目录执行。测试使用合成样本和仓库内的汇总记录，无需下载数据或模型。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
```

## 复现成本敏感 CRC 论文图表

运行 `python -m experiments.cost_crc.paper`，从随仓库提供的汇总记录生成 7 张表和图 1。输出位于 `results/cost_crc/paper/`。见[图表对应关系、轻量依赖与完整复现实验步骤](reports/cost_crc/README.md)。

[原项目复现指南](docs/reproduction.md) 包含两套数据的准备、训练、独立校准和旧脚本迁移后的命令。人工复核课题保留在 `research/ijpr`，本轮无需运行。

## 目录

| 路径 | 内容 |
|---|---|
| [wafer/cost_crc.py](wafer/cost_crc.py) | 只使用分数的成本敏感路径与 CRC 校准 |
| [wafer/conditional.py](wafer/conditional.py) | 同片多标签分数校正与风险份额估计 |
| [experiments/cost_crc/](experiments/cost_crc/) | 模型对照、成本和风险扫描、重划分、模拟与离线报表 |
| [ijpr/](ijpr/) | 复核决策、次序统计量校准、按批次训练、成本与稳健性评估 |
| [wafer/](wafer/) | 数据集、模型、训练、推理与 CRC 共用实现 |
| [experiments/review/](experiments/review/) | 去重后的 MixedWM38 重训、复核与敏感性分析 |
| [experiments/legacy/](experiments/legacy/) | 原版 CRC-CLT 实验和历史制表工具 |
| [tests/](tests/) | 阈值、并列分数、复核边界及计费口径测试 |
| [results/legacy/](results/legacy/) | 原仓库中已有的历史实验 JSON，仅供追溯 |

## 如何阅读结果

区分真实缺陷的加权漏报份额、每张图漏掉任一标签的概率和漏报标签个数。成本对照使用假设价格。默认 CRC 控制指定风险的期望。对预先固定的路径，在独立同分布条件下可用 `delta=0.05` 额外控制总体风险越界概率。

仓库包含复现图表所需的汇总数据和实验报告。原始数据、训练权重、逐样本分数、投影片和论文源文件均保留在本地。数据使用请遵循原发布方的条款与 [MIR-WM811K 引用说明](ijpr/NOTICE.txt)。
