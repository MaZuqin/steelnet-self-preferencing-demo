# LEs 最低订单份额、运营成本与达标率

[图 11 复绘脚本](paper_figure.py) · [刚柔逐项对照](results/刚柔逐项对照.csv) · [成本核对](results/运营成本核对.csv) · [逐路径数据](tables/) · [逐期数据](records/index.csv)

This self-contained LT-1 experiment reports the discounted sum of holding and backlog costs. The penalty affects training and checkpoint selection only. Use `python verify_release.py` to check the 44,400 path results and all 21,130,400 simulated periods without a GPU or trained weights. The root demo is a separate experiment.

使用 `python paper_figure.py` 在本地生成一行三列的图 11。图 a、b、c 依次展示刚性配额成本分解、成本与份额达标率的关系、各制度组合的运营成本与达标率。

## 如何读图

评估采用受限信息共享、两条支路对称提前期 LT-1 和随机跳跃需求。每个训练种子在同一组 20 条、每条 366 期的路径上评估。表中给出 5 个独立训练种子的等权平均。图 11 只展示 SPC-HAPPO。MAPPO 数据单独保留在主实验表中。

- **a** 展示刚性配额。柱内为两项成本，单位为百万。柱上方的百分比相对于自由分配的运营成本。
- **b** 展示三个最低份额下的策略。实线按考核权重 0、1、5、20、100 连接。虚线连接最后一档柔性策略和同一最低份额下的刚性策略。各点来自实际评估，连线不表示连续可行边界。
- **c** 的每格上方为相对自由分配的成本变化率，下方括号内为达标率，两者均以百分比表示。绿色虚线框和 b 中的浅绿色区域标出 95% 达标率参照，仅供读图，不参与策略选择。

令 $q=0.50+\delta$。主实验的 $q$ 从 0.50 至 1.00，每次增加 0.05，另加 0.66。图 a、c 每隔 0.10 取一点，同时保留 0.66。图 b 使用 0.50、0.70、0.90。最低份额 0.50 允许 LEs 获得超过一半的订单。0.66 是额外测试的下限。Free 解除份额限制，在每个种子中共用同一策略，按各下限重新计算达标率。

## 成本口径

设 $H_t$ 为库存持有成本，$B_t$ 为订单积压成本。运营成本 $J_C$ 在每条路径上按下式计算。

$$J_C=\sum_{t=0}^{365}0.99^t(H_t+B_t).$$

三个节点按平台、LEs、SMEs 排列。正的净库存分别乘以 100、20、20，负的净库存取绝对值后分别乘以 300、200、200。初始库存、积压和在途均为零。采购上限为 220。

设 $s_t$ 为取整前的 SMEs 订单份额。柔性考核在训练和验证选模时使用的单期损失为

$$\ell_t=(H_t+B_t)/10{,}000 + \lambda_{\mathrm{SP}} [s_t-(1-q)]_+^2.$$

数据列 `cost = hold + back`。列 `train_objective` 和轨迹中的 `penalty` 另行记录。达标率计算使用执行后的整数订单，分母只含采购量为正的周期。LEs 获得的订单量大于或等于 $q$ 乘以当期采购总量时计为达标。刚性配额在取整时把 SMEs 数量限制在 $\lfloor(1-q)Q_t\rfloor$ 以内。刚性与自由均由 `regime` 识别。

### 同一最低份额下的比较

以下为随机跳跃需求、最低份额 0.90 下的主实验结果。表中成本以原始单位列出。相对变化的分母为同组刚性配额运营成本。

| 制度 | 考核权重 | 运营成本 | 达标率 | 相对刚性变化 |
|---|---:|---:|---:|---:|
| 刚性配额 | — | 485,153.09 | 100% | — |
| 柔性考核 | 1 | 475,209.82 | 0% | −2.05% |
| 柔性考核 | 20 | 508,618.00 | 98.05% | +4.84% |

权重取 20 时，柔性方案增加约 55,424.31 的持有成本，节约约 31,959.41 的积压成本。差额以未四舍五入的数值计算。比较结果会随初始策略改变。例如，最低份额 0.70、权重 5 时，主实验的柔性运营成本高 2.02%。调整初始订单分配比例后，柔性成本比同批刚性对照低 1.51%，达标率为 99.74%。这些数字来自有限训练下的策略评估，不能据此推断理论最优成本或通用最优权重。

## 数据目录

| 目录或文件 | 内容 |
|---|---|
| [results/main](results/main/) | 主实验的作图数据、逐种子及汇总表，含平台采购和供应商补货的评估结果 |
| [results/warm](results/warm/) | 调整策略初值的敏感性检验 |
| [results/dense](results/dense/) | 在 0.50、0.70、0.90 下增加 1.5、2、2.5、3、4、10 六档考核权重 |
| [results/equal](results/equal/) | 按最近整数执行固定目标份额的单独对照，达标定义与最低份额不同 |
| [results/soft_vs_hard.csv](results/soft_vs_hard.csv) | 相同实验组、需求和目标下的刚柔差额、分项差额、达标率、按 5 个训练种子配对的区间 |
| [results/cost_audit.csv](results/cost_audit.csv) | 从三个节点的净库存重新计算持有与积压成本，并列示未计入的惩罚等值 |
| [tables](tables/) | 按实验组和训练种子保存的 20 份逐路径 CSV，包含路径编号、各项成本、累计订单量和有效周期数 |
| [records](records/) | 80 组轨迹分为 95 个仅含仿真观测的 NPZ、[制度参数表](records/policies.csv)与[轨迹索引](records/index.csv) |
| [data/real_demand_wide.csv](data/real_demand_wide.csv) | 与[演示项目数据](../../demand/data/real_demand_wide.csv)逐字节一致的 7,320 个观测，输入时按原有约定除以 1,000。见[数据卡](../../docs/DATA_CARD.md)及[权利说明](../../RIGHTS.md) |

`tables/<group>/paths_<seed>.csv` 有每个测试策略的 20 条逐路径结果。4 组共有 740 个训练策略，每个策略测试 3 种需求，共 44,400 行。路径编号从 1 开始。表中的 `model` 为组内策略序号，`weight` 为柔性考核系数。主实验另有 200 期需求干预，分别取 0%、20%、50%、100%，仅改变第 80 至 99 期的需求，时期编号从 0 开始。

`records/<group>/` 下的文件按种子和需求场景命名。主实验中的跳跃、泊松、钢铁需求各分为路径 1–10 与 11–20 两份，读取程序按序拼接。其他场景每份含 20 条路径，各文件名见索引的 `archive_files` 列。文件的字段只有需求、跳跃幅度、采购量决策、SMEs 份额决策及两家供应商的补货量。外生量按时期和路径存储。决策量按时期、策略和路径存储。用 [records.py](records.py) 与明文制度表重建 19 列逐期记录。程序按原有 float32 运算次序还原整数订单、发货、各节点净库存、持有成本、积压成本、份额缺口、惩罚及奖励，并逐文件比对原始 19 列数组的 SHA-256。常规测试为 16,250,400 条，需求干预为 4,880,000 条。未附带本实验的训练过程日志、网络权重和优化器状态。

## 复核与重绘

在本目录运行。仅验证数据和导出单条路径时只需 Python 和 NumPy。默认导出主实验 2026 种子、随机跳跃需求、最低份额 0.90、考核权重 20 的第一条路径。

```sh
python -m pip install numpy
python verify_release.py
python records.py --check-all
python records.py --scenario jump --seed 2026 --path 1 --out trajectory.csv
python records.py --group main --scenario pulse50 --seed 2027 --model 0 --path 2 --out pulse.csv
```

[verify_release.py](verify_release.py) 同时校验逐路径成本、订单守恒、达标率及逐种子汇总。以下命令可在 CPU 下运行。使用独立环境安装依赖，复绘会更新同名图件。只重画图 11 可单独执行 `python paper_figure.py`。

```sh
python -m pip install -r requirements.txt
python cost_audit.py
python reproduce.py --mode figures
python check_outputs.py --all --pdf --no-raw
```

## 重新训练

本目录提供重新实现的 LT-1 数值实验。根目录的演示模型使用另一套提前期配置，本实验独立训练。平台及 LEs 的价值网络在训练时使用 SMEs 观测块的随机掩码，保留概率取 0.50。执行时各方使用各自可见信息。批量规模、训练轮次、初值和掩码概率是本实现的设定。需求训练使用随机跳跃过程，验证种子为 74028。测试采用跳跃需求 3027、泊松需求 3026 及 20 条钢铁需求序列。

建议在新复制的目录运行，保留已发布的结果用于对照。使用支持 CUDA 的 PyTorch。训练种子为 2026 至 2030。各策略采用 24 条并行路径、366 期、460 轮，每轮更新 3 次。验证每 10 轮进行一次，从已训练候选中选择验证目标最低的策略。硬件、浮点运算与批量布局可能引起重新训练结果的差异。

```sh
python reproduce.py --mode smoke
python reproduce.py --mode all
python check_outputs.py --all --pdf
```

[main_source_v1.zip](main_source_v1.zip) 仅存放主实验训练时的 Python 源文件。当前源码另含补充实验的固定目标份额与批量训练支持。从头重新训练后，`check_outputs.py` 可以同时识别两个版本的源码指纹。
