# Markov 博弈中的跨玩家贡献评分与元学习率分配

[English README](README.md) · [跨玩家贡献矩阵](core/contribution_matrix.py) · [两折交叉评分](core/cross_validation.py) · [权重分配](core/weighting.py)

## 从玩家更新到群体表现

每个训练任务为玩家 $i$ 提供一个由自身收益产生的更新方向。矩阵第 $i$ 行、第 $j$ 列衡量沿该方向多更新一点，预计会让玩家 $j$ 的部署 Nash gap 降低多少。对角元素衡量自身影响，其余元素衡量对其他玩家的影响。每行平均值给出该方向对全体玩家的贡献。

$$
C_{ij}^{z,T}=-\langle\nabla_{\phi_i}R_{T,j}(\phi),q_i^z\rangle,
\quad s_i^z=\frac1N\sum_{j=1}^N C_{ij}^{z,T}.
$$

每轮将训练任务随机分为 A、B 两折。A 折提出方向，B 折提供第 3、4 步的群体平均 gap 端点梯度，再交换角色。训练直接算行均值。主实验诊断保留每个受影响玩家的导数并显式构造矩阵，导数实验再检验省略内层适应雅可比的影响。超参数验证和独立测试使用另外的任务。

例如，[英文说明的五人算例](README.md#inspect-a-real-matrix)中，玩家 3 的自身贡献为 −0.001345，而群体平均贡献为 +0.000900。它的更新预计会使自己的 gap 增大，同时令另外三名玩家的 gap 降低，群体平均仍有改善。

## 复现实验

在仓库根目录运行。将 `smoke` 改成 `formal` 即可使用正式预算。省略 `--study` 会按原入口运行权重生成实验。

```bash
python -m pip install -r requirements.txt
python -B verify.py
python -u -B run.py --study main_replication --profile smoke --workers 2
python -u -B run.py --study weight_generation --profile smoke --workers 2
python -u -B run.py --study derivative_audit --profile smoke --workers 2
```

| 实验 | 研究问题 | 正式结果压缩包，路径相对于 results/ |
|---|---|---|
| [论文主实验](experiments/main_replication) | 同一几何候选集合按贡献重排后，少步部署效果是否改善？ | `main_replication/formal/player_rate_analysis.zip` |
| [权重生成对照](experiments/weight_generation) | 等差阶梯与按分差、正贡献、几何距离生成的乘数有何差异？ | `formal/rank_weight_formal_analysis.zip` |
| [导数诊断](experiments/derivative_audit) | 端点近似与完整链式导数给出的评分是否一致？ | `derivative_audit/formal/gap_chain_potential_analysis.zip` |

### 论文主表

主实验采用 63100–63131 共 32 个配对种子。下表是第 100 轮元训练后，第 3、4 步平均 Nash gap，越低越好。Reuse-group 使用几何候选值和两折群体贡献排序。

| 场景 | 等权 FO | 随机打乱 | 几何直接分配 | Reuse-group |
|---|---:|---:|---:|---:|
| 动态拥塞 | 0.14180 | 0.14174 | 0.15877 | **0.12633** |
| 外生拥塞 | 0.14228 | 0.14222 | 0.15814 | **0.12738** |
| 低异质性拥塞 | 0.08611 | 0.08603 | 0.09383 | **0.05094** |
| 正协调环 | 0.18632 | 0.18628 | **0.16482** | 0.16627 |
| 有向正协调环 | 0.14945 | 0.14914 | **0.13150** | 0.13216 |
| 反协调环 | **0.29055** | 0.29091 | 0.31126 | 0.29375 |

主实验的 `jobs/<场景>/<种子>/probe_XXX.npz` 中保存了共享等权初始化下的诊断结果。可以将 `fo_cross_contribution` 沿最后一维取平均，与 `score` 核对。矩阵三个维度依次是任务、提出方向的玩家、受影响的玩家。`weights_reuse_group` 为对应分配结果。导数实验的 `matrix_XXX.npz` 同时提供 `fo_cross_contribution` 和 `full_cross_contribution`。这些逐任务文件保存在本地任务目录，压缩包收录汇总结果。

## 权重生成对照实验

### 研究问题

在同一少步部署目标和两折贡献评分下，玩家贡献的**排名**是否足以确定权重，还是应保留贡献分差、正贡献比例或查询梯度的几何分布？本实验的比较单位是同场景、同种子训练的两种方法。训练完成后，在同一批独立任务上评估各自学到的初始化。

### 运行

在仓库根目录执行。支持 Python 3.8，唯一第三方依赖为 NumPy。已有符合要求的环境可以跳过安装。

```bash
python -m pip install -r requirements.txt
python -B verify.py
mkdir -p logs
nohup python -u -B run.py --profile formal --workers 4 >> logs/formal.log 2>&1 &
```

使用 `--profile smoke` 可跑通五个场景的短流程，输出与 formal 隔离。每个进程使用一个计算线程。每五轮和预设训练节点原子保存参数，每个场景、种子分别保存结果。中断后重跑原命令即可继续。日志先给出验证进度，再打印 FROZEN 和测试进度，以 COMPLETE 和压缩包路径结束。配置、源码和运行版本有变动时，请用新的 `--output-dir`。

### 权重定义

每项任务中有五个玩家。记评分为 s，玩家权重的均值为 1，外层各玩家分别使用自身的加权 FO 方向。所有算法的基础外层步长为 3.2，内层步长为 0.12。均值约束固定的是乘数总和，最终参数位移仍取决于各方向的大小。

| 输出名称 | 权重从哪里来 | 谁获得较大的权重 |
|---|---|---|
| rank | 从 1−λ 到 1+λ 的 N 个等距点；第 r 名权重为 1+λ(2r−N−1)/(N−1) | 评分从低到高，r 从 1 到 N |
| direct | 旧版 Direct。将 1+a(s−均分)/ρ 投影到均值为 1 且各分量在 [0.1,3] 的集合，ρ=0.002533252905644868 取自旧实验的验证文件 | 投影保留评分次序，达到边界时可能并列 |
| direct_norm | 任务内先中心化，以最大绝对分差归一，再乘强度 a 并加 1 | 按评分分差分配，相同分数得到相同权重；整组同分则等权 |
| direct_positive | 正评分按占比分配总量 N，再以 a 与等权作凸组合；全部非正则等权 | 权重取决于评分正部的相对大小 |
| geo_rank | 原几何中位数程序用 25 次迭代产生中心，按到中心的相对距离生成候选集合，按强度 a 向等权收缩 | 同 rank，依同一贡献评分重新分配候选值 |
| geo_raw_original | 直接使用原始几何权重，a=1 | 距离几何中心近的玩家获得较大权重 |

“评分归一化”在可核对的旧版程序中没有单独命名，故列出两种明确可复现的口径。direct_norm 保留有符号分差，direct_positive 可以使所有负评分玩家同权。强度为 1 时两者都允许零权重。rank 始终使用 λ<1，五玩家 λ=0.75 时权重集为 (0.25, 0.625, 1, 1.375, 1.75)。排名平分时按共享的随机次键决定顺序。另保留 uniform、同阶梯随机分配 rank_shuffle、rank_fixed075、direct_legacy、geo_rank_original、norm_full 和 positive_full。

### 实验协议

1. 训练任务覆盖正协调环、反协调环、有向反协调环、外生转移双站拥塞和负载反馈双站拥塞。各场景分别训练，配置见 protocol.json。每个场景内各方法共用零初始化、64 个训练任务、折划分、查询预算及随机种子。每轮从 4、8、12、20 中抽取查询预算，在后半段读取玩家自身原始收益的 FO 梯度。另一折用第 3、4 步的群体平均原始收益 Nash gap 端点导数打分。该评分省略内层轨迹雅可比。参数轨迹分开后，各方法看到的实际分数可以不同。
2. 每个主方法有六个候选强度，均包含等权。6 个验证种子（97200–97205）分别训练 100 轮，在每种子 256 个独立验证任务上，按相对等权的 R4 降幅选参，五个场景和各随机种子等权。每种方法锁定一个跨场景强度，并列时选较小值。若最佳值落在边界，结论仅适用于已测网格。
3. 在 32 个新种子（98200–98231）上重新训练；每个种子使用 512 个独立测试任务。主指标 R4 是第 3、4 步、任务和玩家的平均 Nash gap。预算曲线在 T>0 时使用第 floor(T/2)+1 至 T 步的平均，T=0 直接评价初始化。以第 100 轮为主要结果，同时保留第 0、50 轮。
4. 在等权 FO 的三个训练节点，从完全相同的参数出发，用 128 个独立评分任务生成所有权重，另取 256 个独立任务检验单次更新。先记录原始分配的五个权重次序统计量、离散度、真实位移与 R4。再逐任务将两种权重向等权收缩至二者中较小的均方根偏差，匹配整体提议步长为 0.01。若边界投影造成实际步长偏差，该对仍记录，仅从匹配汇总中排除。共同离散度为零时两者退化为同一等权方向。

### 如何判读

下载 results/formal/rank_weight_formal_analysis.zip 即可分析。先看 selection.json 和 validation_grid.csv，再读以下文件。

- **analysis/paired_R4.csv** 的 control_minus_rank 为对照 R4 减阶梯 R4，正值表示阶梯更优。对于五个场景、四种主要对照（direct、direct_norm、direct_positive、geo_rank），sim_low 和 sim_high 给出以种子为单位的配对 bootstrap 百分位区间（50,000 次，对 20 项比较作 Bonferroni 调整）。同时报告绝对差、相对降幅、胜数、平数和逐项区间。区间跨零意味着未能分辨差异，不能据此宣称等效。
- **analysis/adaptation_curves.svg** 和 **analysis/adaptation_means.csv** 展示不同内层预算下的结果。固定 λ=0.75 及旧版原始强度的绝对表现也在 CSV 中。curves_by_seed.csv 可重建任意预设配对。
- **analysis/weights_at_common_start.csv** 与 **analysis/matched_steps_summary.csv** 分别回答“分出的数值有何不同”和“在相同权重离散程度与步长下，单步差异还在吗”。后者是局部机制诊断，长期训练效果仍以独立测试 R4 为准。

若阶梯仅优于随机分配，可以支持贡献排序有信息。要主张阶梯生成优于几何候选，应直接查看 geo_rank 行。若只胜过 geo_raw_original，还可能是分配对象改变带来的改善。单个场景取得优势时，应结合其余场景报告适用范围。
