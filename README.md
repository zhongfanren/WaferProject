# WaferProject

本分支研究晶圆缺陷判读中的成本与风险控制。给定缺陷分数、漏报和误报的代价，以及工程师可用的复核能力，程序决定哪些晶圆图送审、哪些留给模型自动处理。

## 快速检查

从仓库根目录执行。单元测试只用合成样本，无需下载数据或模型。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
```

[完整复现指南](docs/reproduction.md) 包含两套数据的准备、训练、独立校准、策略重放和报表生成，也列出了旧脚本迁移后的命令。

## 目录

| 路径 | 内容 |
|---|---|
| [ijpr/](ijpr/) | 复核决策、次序统计量校准、按批次训练、成本与稳健性评估 |
| [wafer/](wafer/) | 数据集、模型、训练、推理与 CRC 共用实现 |
| [experiments/review/](experiments/review/) | 去重后的 MixedWM38 重训、复核与敏感性分析 |
| [experiments/legacy/](experiments/legacy/) | 原版 CRC-CLT 实验和历史制表工具 |
| [tests/](tests/) | 阈值、并列分数、复核边界及计费口径测试 |
| [results/legacy/](results/legacy/) | 原仓库中已有的历史实验 JSON，仅供追溯 |

## 如何阅读结果

重点区分每张图漏掉任一标签的风险、漏报标签个数和送审比例。成本对照基于可修改的假设，实际使用前需验证人工纠错能力、工时和各类错误代价。

原始数据、训练权重、新实验输出、投影片和论文材料均保留在本地。数据使用请遵循原发布方的条款与 [MIR-WM811K 引用说明](ijpr/NOTICE.txt)。
