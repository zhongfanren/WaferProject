# 成本敏感 CRC 论文图表复现

实验代码版本为 `c015e54`。以下命令从仓库根目录执行。这里的成本按假设价格计算，度量单位为一次误报。各次测试会重复使用部分晶圆，结果用于方法开发，不能代表独立产线验证或实际节省金额。

## 1. 直接重建表格与图

```bash
python -m pip install "numpy>=1.24" "pandas>=2.0" "matplotlib>=3.7"
python -m experiments.cost_crc.paper
python -m unittest tests.test_paper
```

默认读取本目录的 4 份汇总表。无需原始数据、模型权重、GPU 或论文文件。验证环境使用 NumPy 2.0.2、pandas 2.3.3、Matplotlib 3.9.2。结果写入 `results/cost_crc/paper/`，重复执行会更新同名文件。表格保留论文中的百分号和小数位。图形的字体和间距可能因环境而异。

| 图表 | 输出 | 数据来源 |
|---|---|---|
| 表 1，类别权重与价格 | `tables.json` → `price` | [脚本](../../experiments/cost_crc/paper.py)中固定的主情景，每个漏报成本为类别权重的 10 倍 |
| 表 2，平均成本 | `cost` | [fits.csv](fits.csv)，每个模型和方法取 5 个种子的均值 |
| 表 3，风险、误报与漏报 | `risk` | 同上，Over 统计测试平均损失超过 0.5% 的次数，Expanded 统计扩张次数 |
| 表 4，Share 相对 Ratio 的标签变动 | `swaps` | [swaps.csv](swaps.csv)，按预算合计新增和移除项，成本差为每张图的均值 |
| 表 5，CRC 与 KL95 的成本 | `stability` | 原划分用 fits，越界率用 [repartitions.csv](repartitions.csv) |
| 表 B1，种子结果 | `paired` | fits，括号内为样本标准差 |
| 表 B2，逐类别计数 | `classes` | [classes.csv](classes.csv)，按标签合计，重复出现的晶圆重复计数 |
| 图 1，Share 减 Ratio 的单位成本差 | `figure_data.csv`、`budget.pdf`、`budget.png` | repartitions，先配对再平均，负数表示 Share 成本更低 |

### 数据口径

- 四组模型配置各用 42、52、62、72、82 五个种子。每组留出 2,775 张校准图及 5,549 张测试图。主预算为 0.5%，风险取每张晶圆真实缺陷中被遗漏的加权份额，再跨晶圆平均。正常图损失为零。
- `fits.csv` 共 140 行。主预算下的 Shared、Base、Slope、Prob.、Ratio、Share 对应代码中的 Shared、CostCRC、Slope、ContextShared、ContextRatio、Context。KL95 在 Share 路径上使用 δ = 0.05。该保证针对总体平均损失，具体假设见[推导](../../docs/local_regret.md)。
- `classes.csv` 共 320 行，记录 Base 和 Share 的逐类阳性数 n、漏报数 fn 和误报数 fp。脚本用逐类价格和错误数独立核算这两种方法的成本。
- `swaps.csv` 共 100 行。in 与 out 分别指仅 Share 或仅 Ratio 纳入的标签。value 是对应真阳性项的漏报价格之和。脚本逐行验证成本差等于 (in_fp − out_fp − in_value + out_value) / 5549。
- `repartitions.csv` 共 100 行。每行按模型、种子、预算汇总 100 次配对重划分，mean_delta 是两种排序的平均成本差。CRC_over 和 KL95_over 是 Share 在两种校准方式下的越界次数。每个模型和预算合计 500 次，使用的样本相互重叠。

## 2. 从完整实验输出重新汇总

如已有 `results/cost_crc/` 中的实验记录，执行下列命令。输出写到独立目录，不改动本目录的汇总表。

```bash
python -m experiments.cost_crc.paper --results results/cost_crc --out results/cost_crc/rebuilt
```

输入为 `conditional/{runs,classes}.csv` 和 `boundary/{runs,swaps,resplits}.csv`。脚本逐项核对 200 组交叉记录的成本、加权风险、任一漏报率、FN 和 FP，并在汇总前检查 40,000 条重划分记录的配对完整性。输出除图表外还包含重建的 4 份 CSV。可对照默认运行的 `tables.json` 和 `figure_data.csv`。打包的汇总记录无法还原单张晶圆预测或每次重划分的细节。

## 3. 从 MixedWM38 重新训练

按[环境与输入](../../docs/reproduction.md)准备 `data/wafermap_data.npz`、预训练权重和完整依赖。这里仅用 MixedWM38。请在独立副本中执行，训练会更新同名检查点和实验文件。若已有四套模型的完整分数文件，可从 `experiments.cost_crc.run` 开始。训练结果可能受硬件和软件版本影响。

```bash
python -m pip install -r requirements.txt
python -m experiments.review.train --batch-size 64
python -m experiments.review.train --batch-size 256
python -m experiments.cost_crc.train trees
python -m experiments.cost_crc.train cnn
python -m experiments.cost_crc.run
python -m experiments.cost_crc.dependence
python -m experiments.cost_crc.conditional_resplit
python -m experiments.cost_crc.boundary
python -m experiments.cost_crc.paper --results results/cost_crc --out results/cost_crc/rebuilt
```
