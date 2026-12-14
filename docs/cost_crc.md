# 课题一 · 成本敏感的多标签 CRC

## 研究问题与实验约定

给定已经训练好的分类器输出的 K 个分数，决定要排查哪些缺陷。每个方法接收同一份分数、标签和划分，不访问图像、模型参数、梯度或额外视角。每个模型单独校准。研究只涉及自动生成的排查清单，不使用人工复核策略。

本轮是开发实验，既有 MixedWM38 划分已经参与早期方法开发。以下选择在本轮新方法结果汇总前写下，不构成外部预注册。

- 主风险为每张晶圆**真实缺陷中被漏掉的加权比例**，无缺陷时定义为 0。另报漏掉任一标签的晶圆比例、每片漏报和误报、清单长度及分类型计数。只对主风险使用 CRC。预算 0.005 不是生产标准，另考察 0.001、0.0025、0.01、0.02。
- 主情景沿用旧研究的敏感性权重 (1,1,1,1,1,4,2,3)，类别顺序为 Center、Donut、Edge-Loc、Edge-Ring、Loc、Near-full、Scratch、Random。每漏一项付 10 倍该项权重，每误报一项付 1。对照包括同价等权，以及主情景下漏报倍率改为 2、50。权重与报价都是假设。若多项误报只开一张单，需另建成本模型。
- 对每个基模型、划分、情景和预算分别评估。主指标为测试集每片成本，与同风险定义的共享阈值 CRC 逐划分配对比较。检验同一分数映射下成本权重和风险排序的增量。单列不带 CRC 的成本阈值，以检查约束是否实际改变决策。所有方法均保留，不能按测试表现选后处理器。
- 基模型为 ResNet18（批量 64，另有批量 256 的训练配置）、普通 CNN、极端随机树。五个种子相同，按去重图划分。每个模型只用训练集训练，验证集用于选轮次和拟合分数映射，校准集仅定阈值，测试集仅评估。各次划分间有重叠，不能视作独立样本做显著性检验。
- 第一个目标是验证统计程序能应用于所有模型。第二个目标是检查成本优势是否跨模型稳定。这两个结论分开陈述。

## 接入其他分类器

只需安装 NumPy、SciPy 和 scikit-learn。下面以一份已有的分数文件为例。替换分类器时，保留相同的标签列顺序，分别提供验证、校准、待预测三组形状为 (样本数, 类别数) 的分数。拟合仅需前两组对应的二元标签。验证集需同时出现 0 和 1。分数越高越倾向阳性，取值在 [0,1] 内，各列无须加和为 1。可以使用其他类别数。

```python
import numpy as np
from wafer.cost_crc import CostCRC

w = np.array([1, 1, 1, 1, 1, 4, 2, 3])
with np.load("results/review/batch64/scores_42.npz") as d:
    policy = CostCRC.fit(
        d["val_scores"], d["val_labels"], d["cal_scores"], d["cal_labels"],
        weights=w, miss=10*w, false_alarm=1, alpha=.005,
    )
    flags = policy.predict(d["test_scores"])
    print(flags.shape, policy.rule.threshold)
```

返回布尔清单。更换模型、分数转换、价格或风险权重后，应重新拟合和校准。接口无法从裸数组判断划分是否重合，调用方负责维护独立性。

## 决策、成本与风险

设 $S$ 是固定模型给出的整组分数，$Y_k$ 表示标签是否为真，$z_k(S)=1$ 表示把第 $k$ 类加入排查清单。代价与风险按同一张晶圆计量。令 $D=\sum_j w_jY_j$，真实份额 $a_k=w_kY_k/D$，约定 $D=0$ 时全部份额为零。

$$
C(z,Y)=\sum_k[c_k^{FP}(1-Y_k)z_k+c_k^{FN}Y_k(1-z_k)],
\qquad L(z,Y)=\sum_k a_k(1-z_k).
$$

$C$ 可以随清单扩张先降后升，故不把总成本直接当作标准 CRC 的单调损失。$L$ 单调不增且落在 $[0,1]$。一片只有 Scratch 的图漏掉 Scratch 时损失为 1。同时包含权重 2 的 Scratch 与权重 1 的 Center 时，只漏 Scratch 的损失为 2/3。成本在两种情况下均对漏掉的 Scratch 计 20。正常片参与平均，漏检损失为 0，误报仍计费。不能把该指标解释为缺陷片条件风险、按片任一漏检概率或逐类保证。

### 理想总体的最优结构

定义 $p_k=P(Y_k=1\mid S)$，$q_k=E[a_k\mid S]$，$d_k=c_k^{FP}(1-p_k)-c_k^{FN}p_k$。在所有只看 $S$ 的规则中，考虑最小化 $J(z)=E[C(z,Y)]$，约束 $R(z)=E[L(z,Y)]\le\alpha$。固定 $\lambda\ge0$ 后，$J+\lambda(R-\alpha)$ 中与第 $k$ 个选择有关的部分是 $(d_k-\lambda q_k)z_k$。故选入 $d_k\le\lambda q_k$ 的项最小化该拉格朗日函数。计算期望只用线性性，不要求各标签独立。

若 $\lambda=0$ 已可行，则直接实现最低成本。否则在 $q_k>0,d_k>0$ 的项上，按 $d_k/q_k$ 从低到高扩张。可将每个增量看成质量为 $q_k$ 的风险减少量，其单位价格为 $d_k/q_k$。以 $q_k$ 为权的比值分布的分位点决定边界，允许对边界原子随机化即可恰好达到预算。$q_k=0$ 时没有风险收益，按 $d_k$ 的符号决定。于是该规则 $z^*$ 满足互补松弛。对任一可行 $z$，

$$
J(z^*)=J(z^*)+\lambda(R(z^*)-\alpha)
\le J(z)+\lambda(R(z)-\alpha)\le J(z).
$$

这证明了已知真实条件量且允许边界随机化时的总体结论。确定性离散决策、估计的概率以及实际 CRC 边界都不能直接套用这个最优性结论。

### 实际实现与估计误差

[代码](../wafer/cost_crc.py) 用验证集拟合共享逻辑回归。特征为该类分数及其截断 logit、其他类别分数和、类别指示变量。每个模型独立拟合。再使用

$$
\widehat d_k=c_k^{FP}(1-\widehat p_k)-c_k^{FN}\widehat p_k,\qquad
\widehat q_k=\frac{w_k\widehat p_k}{w_k+\sum_{j\ne k}w_j\widehat p_j}.
$$

后者用其他标签的预测总权重近似分母。即便边际概率完全准确，通常也有 $\widehat q_k\ne q_k$，原因包括共现依赖和非线性倒数。该近似只影响排序，校准始终使用真实标签份额。非负阈值保证原本能降低估计成本的标签都保留。其余项按比值从低到高入选。

对每个固定的开发和校准结果，若最终阈值 $t$ 有限，则在独立同分布的未来总体上有如下上界。记 $b_k=d_k-tq_k$、$\widehat b_k=\widehat d_k-t\widehat q_k$，$\widehat z_k=1\{\widehat b_k\le0\}$。对任意可行参照 $z^*$，

$$
\begin{aligned}
J(\widehat z)-J(z^*)
&=E\sum_k b_k(\widehat z_k-z_k^*)+t(R(z^*)-R(\widehat z))\\
&\le E\sum_k |b_k|\,1\{1\{b_k\le0\}\ne\widehat z_k\}
+t(\alpha-R(\widehat z))\\
&\le E\sum_k|\widehat d_k-d_k|
+t E\sum_k|\widehat q_k-q_k|+t(\alpha-R(\widehat z)).
\end{aligned}
$$

第一步上界来自逐项比较真实拉格朗日最小值。符号判断不同时 $|b_k|\le|b_k-\widehat b_k|$，得到第二步。代价差第一项至多为 $\sum_k(c_k^{FP}+c_k^{FN})E|\widehat p_k-p_k|$。这个分解提示严预算下要关注份额估计误差。它含未知总体量，可能很松，没有给出随样本量收敛的速率。固定校准集的真实风险可能越界，最后一项也可能为负。不能用 marginal CRC 直接把随机乘子与风险拆成两个期望。

### 有限样本保证

固定模型、分数映射、情景与整条路径。对 $n$ 个独立留出的校准单位，选最小非负 $t$ 使

$$
\frac{1+\sum_{i=1}^n L_i(t)}{n+1}\le\alpha.
$$

损失曲线右连续、单调不增，最大损失为 1。程序按比值降序累计真实份额，在刚超过允许漏报质量时保留整个并列分数组。若连全报也无法通过修正条件，直接对所有未来样本报出全部标签，损失确定为 0。这也避免只纳入校准集已出现类别的问题。

给出便于核查的证明。把未来样本也放入，令 $t_*$ 为 $n+1$ 条实际损失曲线平均值达标的最小非负阈值。由于以 1 代替未来损失只会使约束收紧，校准阈值 $\widehat t\ge t_*$，故 $L_{n+1}(\widehat t)\le L_{n+1}(t_*)$。若这些曲线在固定开发结果后可交换，$t_*$ 对样本置换对称，右边的期望等于全体在 $t_*$ 处平均损失的期望，至多为 $\alpha$。该证明应用 [Angelopoulos 等，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html) 的标准 CRC 原理。

保证针对校准样本和新样本的联合期望。它不保证单次校准后的真实风险、测试样本均值、所有情景同时达标或分布漂移下的性能。也不授权在同一校准集上择优挑选模型或路径。未来部署应预先固定规则并另取独立校准数据。

## 八个对照与复现

| 程序名称 | 决策规则 | 使用相同的 CRC 校准损失 |
|---|---|---|
| Fixed | 原始分数至少 0.5 | 否 |
| Shared | 原始分数共用阈值 | 是 |
| WorkPath | 在验证集上重建旧 Work-CRC 的工作量路径，再按本研究损失重新校准 | 是 |
| Mapped | 拟合概率共用阈值 | 是 |
| Economic | 拟合概率下的逐标签最小估计成本 | 否 |
| EconomicShared | 保留纯成本清单，以拟合概率降序补入其余项 | 是 |
| Unnormalized | 保留纯成本清单，风险收益近似采用权重乘拟合概率 | 是 |
| CostCRC | 保留纯成本清单，风险收益近似再考虑同片其他缺陷的总权重 | 是 |

比较 CostCRC 与 Shared 反映整套流程，和 Economic 比较反映加入风险约束的价格，和 EconomicShared 比较才有助于分离扩张次序的增量。不同规则的阈值量纲不同。每种方法都从同一模型接收单次前向分数。

从项目根目录运行。环境与 MixedWM38 输入见[数据准备](reproduction.md)。如果已经有两套分数文件，则跳过前两条训练命令。训练和报表会替换对应同名文件，建议在独立实验副本中重训。

```bash
python -m experiments.review.train --batch-size 64
python -m experiments.review.train --batch-size 256
python -m experiments.cost_crc.train trees
python -m experiments.cost_crc.train cnn
python -m experiments.cost_crc.run
python -m experiments.cost_crc.resplit
python -m experiments.cost_crc.oracle
python -m experiments.cost_crc.report
python -m unittest discover -v
```

- 去重取每组逐像素相同图的第一行，核对组内标签。新模型按旧的 ResNet64 行号训练，逐模型核对四段索引及留出标签。模型输出要求为 [0,1] 内分数，若是 logits 可先做 sigmoid。已有的归一化图像最大像素编码为 3。两套 ResNet 使用同一组划分，训练计算精度和更新次数也有差异。
- 极端随机树使用 4×4 非重叠区域的像素均值，输入 169 维，128 棵树，共享多输出划分。简单 CNN 沿用原项目的四层卷积结构，随机初始化，批量 256，AdamW，初始学习率 0.001，20 轮，保留验证集宏 F1 最高轮次。训练只为增加基模型对照，使用 CRC 本身无需重训原模型。
- 输出在 `results/cost_crc/`。打开 `report.html` 切换模型、价格和预算。`runs.csv` 是逐划分结果，`vs_*` 表示本行成本减指定基线，`active` 表示 CostCRC 阈值严格为正。`classes.csv` 提供主情景分类计数，`summary.csv` 保存全情景汇总。指定部分模型或种子时写到 `partial/`，不作为完整结果。
- `resplits.csv` 是每个冻结模型将校准与测试集合并后重新随机划分 100 次的配对敏感性分析。验证参数不变，所有规则共享每次重划分。`oracle.csv` 记录独立合成实验。原始分数和报表只保存在本地。
- 仅运行合成检查时无需数据集、网络权重或 GPU。三标签问题有 101 个等概率观测状态，每个状态的 8 种标签组合可精确求和。两种潜在状态的混合引入条件相关性。线性规划允许边界随机化。校准规模取 64、256、1024，每种 400 次，预算 0.035。程序使用已知边际概率，分别比较共享概率、真实条件份额和近似份额，并断言每个成本感知规则的超额成本上界。
