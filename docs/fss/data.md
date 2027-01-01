# 05　数据格式与读取示例

[仓库首页](../../README.md)　·　[上一篇　数值核验](numerics.md)　·　[下一篇　安装与运行](run.md)

[results/howard/](../../results/howard/) 保存微波实验可复算的数据。原版图按工况名关联，独立搜索按个体编号 `number` 关联。原始电场、论文图线取样和模型外推值分开保存。脚本统一在仓库根目录运行，加载 NPZ 时关闭 pickle。

下表和示例使用 0.254 mm 基板的对照数据。[section61/](../../results/howard/section61/) 单独保存 [0.250 mm 基板](section61.md)的搜索协议、搜索记录、复核时序和原图取样。该目录的 `reference.npz` 直接用 `empty` 保存正文厚度的空载结果，省去 `rounded_thickness`。`digitized.npz` 中的图线相同，场图相关系数按各自的电场重新计算。跨实验配对使用 `bits`。

`section61/shortlist.npz` 的每个键是十进制编号，对应一份形状为 `[8000, 4]` 的时序。`section61/confirmed/` 下的七个文件各自保存 `code`、`trace[60000, 4]` 和求解参数。`finalists.npz` 汇总同一批时序，`confirmed.csv` 保存各时长的读数，`loaded.npz` 是第 108 号的加载结果。见[复算命令](run.md#resume250)。

[排序对照表](../../results/howard/ranking/top3.csv)按基板厚度（μm）、排序方法和名次标识每行。两列评分取两窗代价中的较大值。`pass_40000` 和 `pass_60000` 是原幅度门槛，`dense` 列为 10 MHz 带外最低透射，`power` 列为 4–30 GHz 最大功率和。`accepted` 要求两种时长均符合全部条件。该目录只另存四份新增的长时序，其余从原搜索的 `finalists.npz` 读取。

| 要查的内容 | 文件 | 读取程序 |
| --- | --- | --- |
| 原图案及其时域电场 | [reference.npz](../../results/howard/reference.npz) | [archive.py](../../fss/archive.py) · [audit.py](../../fss/audit.py) |
| 论文图 6.3 和 6.4 读数 | [digitized.npz](../../results/howard/digitized.npz) | [paper.py](../../fss/paper.py) |
| 材料、边界、截断长度及短时外推 | [convergence.csv](../../results/howard/convergence.csv) · [prony.csv](../../results/howard/prony.csv) | [convergence.py](../../fss/convergence.py) · [prony.py](../../fss/prony.py) |
| 搜索方案、顺序及代价 | [protocol.json](../../results/howard/protocol.json) · [history.csv](../../results/howard/history.csv) | [genetic.py](../../fss/genetic.py) |
| 独立积分与 Prony 重建 | [ga-check.npz](../../results/howard/ga-check.npz) · [ga-prony.csv](../../results/howard/ga-prony.csv) | [search_check.py](../../fss/search_check.py) · [short_record.py](../../fss/short_record.py) |
| 入选版图的长时复核 | [finalists.npz](../../results/howard/finalists.npz) · [confirmed.csv](../../results/howard/confirmed.csv) | [confirm.py](../../fss/confirm.py) |
| 独立设计的介质加载 | [loaded.npz](../../results/howard/loaded.npz) | [loading.py](../../fss/loading.py) |

<a id="reference"></a>

## 原版图的时间序列

`reference.npz` 用 `code[120]` 保存二值编码，`dt` 为时间步长，单位 s。每份面平均时序为 `[60000, 4]`，第一维是时间步，四列依次是入射侧同偏振、入射侧交叉偏振、透射侧同偏振、透射侧交叉偏振的电场。场值相对于相同激励的空域记录使用。时序尚未转换为 dB。

| 数组名 | 对应的物理条件 | 空域参考 |
| --- | --- | --- |
| `air`、`air_load` | 空载尺寸和加载尺寸的纯空气网格，无金属也无基板 | 自身 |
| `slab` | RT/duroid 5880 裸基板，无金属 | `air` |
| `empty`、`horizontal` | 论文金属图案和基板，分别沿纵、横方向激励，无附加样品 | `air` |
| `rounded_thickness` | 基板厚度按论文正文取 0.25 mm | `air` |
| `eps2`、`eps4`、`eps25` | 保留样品背面。相对介电常数依次为 2、4、2.5，最后一组在 15 GHz 令损耗角正切为 0.1 | `air_load` |
| `direct_eps2`、`direct_eps4`、`direct_eps25` | 从基板侧入射，介质延伸至吸收层。提取金属面出射场前要移除介质传播相位与衰减 | `air_load` |
| `slab_eps2`、`slab_eps4`、`slab_eps25` | 上述三个介质侧算例去掉金属，用于核对平板解析解 | `air_load` |
| `loss_tangent0`、`loss_tangent1` | 分别在 10.8、19.16 GHz 令损耗角正切为 0.1 | `air_load` |
| `conductivity0`、`conductivity1` | 电导率固定为 0.1 S/m，分别对两个频点记录场分布 | `air_load` |

后两组的 `*_loss0`、`*_loss1` 为各次材料在 15 GHz 处的等效损耗角正切。`finite_field`、`loss_tangent_field`、`conductivity_field` 各为复数数组 `[2, 2, 120, 120]`。两轴依次是频率与切向分量，频率按 10.8、19.16 GHz 排列，分量按版图横、纵方向排列。最后两轴对应行、列。调用 [intensity](../../fss/response.py) 将交错场插值到格心。`*_deviation` 是逐步积分与间隔 32 步独立积分的相对范数差。

### 读取原版图并重算空载双谷

```python
from pathlib import Path
import numpy as np
from fss.audit import notches
from fss.geometry import expand
from fss.response import spectrum

root = Path("results/howard")
with np.load(root / "reference.npz", allow_pickle=False) as d:
    cell = expand(d["code"])
    s = spectrum(d["empty"], d["air"], float(d["dt"]))
print(cell.shape, int(cell.sum()))
print(notches(s["ghz"], s["s21"], 26).round(2))
```

展开后应有 30 × 30 格，其中 476 格为金属。结果第一列是频率，单位 GHz，第二列是透射幅度，单位 dB。默认采样网格上为 13.49、24.04 GHz。`spectrum` 返回的 `s11`、`s21`、`cross11`、`cross21` 均为长度 3,001 的复数数组。

## 论文读数与数值检查

- `digitized.npz` 中的 `empty`、`eps2`、`eps4` 是两列浮点数，依次表示频率 GHz 与透射幅度 dB。三个数组的行数为 494、443、327。同名键在 `reference.npz` 中是时间序列。后缀 `_valleys` 表示两处谷底读数。
- `rho_finite`、`rho_loss_tangent` 和 `rho_conductivity` 均为 `[2, 2, 2, 2]`。四轴依次是原图上或下、全部裸露区域或剔除贴边格、红或绿通道、10.8 或 19.16 GHz。`rho_loss_tangent[:, 0, 0, :]` 对应[场图相关表](validation.md#loss)的前两列数值。
- `convergence.csv` 中 `comparison_end_GHz` 是本行比较频段上限，`max_dS21` 为相对基准时序的复透射最大绝对差。`power_max_compared` 只统计该区间，`power_max_to_32` 统计 2–32 GHz。
- `prony.csv` 以 `case`、`order` 标识算例和预测阶数。阶数 0 表示直接截断，秩与模态数留空。`relative_l2` 是无量纲比例，转换为百分数时乘 100。

<a id="search"></a>

## 搜索记录

`protocol.json` 固定网格、频率窗口、带外采样、种群规模和种子。`history.csv` 每行对应一次新的 FDTD 求解。字段 `number` 从 1 开始，`generation` 从 0 开始。个体编号与作者的原始个体序列无关。

| 字段 | 含义 |
| --- | --- |
| `bits` | 15 个字节编码成 30 个十六进制字符。每字节一行，高位在左，读取时保留前导零 |
| `cost0`、`cost1` | 低、高频目标的印刷式代价，越低越优 |
| `f0_GHz`、`f1_GHz` | 两个窗口内的最低透射点，单位 GHz |
| `valley0_dB`、`valley1_dB` | 对应点的透射幅度，单位 dB |
| `local0`、`local1` | 该点是否是相对于左右邻点的局部极小值 |
| `outside_min_dB` | 103 个指定带外点中的最低透射，单位 dB |
| `sample_pass` | 两个局部谷和全部指定带外点均满足要求时为 1。要按所在文件区分初筛、外推和实算 |
| `max_power` | 2–32 GHz 内的最大功率和 |
| `seconds` | 0.254 mm 记录中每个个体的 FDTD 求解用时，单位 s。用时不含模型初始化与文件写出。0.250 mm 公开表省去计时列 |

`ga-check.npz` 的 `db` 形状为 `[1000, 909]`，第 0 行是第 1 个个体。列顺序由 `mhz` 给出，先放两个窗口及其左右各一个邻点，每组 403 列，再放带外三段 41、21、41 列。整行没有按频率升序排列。`ga-prony.csv` 保存对同一编号的外推结果，其中 `rank` 为最小二乘有效秩，`modes` 为保留模态数，`residual` 为拟合段的相对残差。

`finalists.npz` 以编号的十进制字符串为键，每个键对应一份 60,000 步记录。`confirmed.csv` 以 `number` 与 `steps` 联合标识一行，`power_4_to_30` 只统计 4–30 GHz，`dense_outside_dB` 是 10 MHz 间隔下的三段带外最小值。`loaded.npz` 保存所选个体的 `number`、`code` 和两组有限样品时序 `eps2`、`eps4`。

### 从第 276 条记录恢复版图并检查带外透射

```python
import csv
from pathlib import Path
import numpy as np
from fss.geometry import expand
from fss.objective import evaluate
from fss.response import spectrum

root = Path("results/howard")
with (root / "history.csv").open(encoding="utf-8", newline="") as f:
    row = next(r for r in csv.DictReader(f) if r["number"] == "276")
bits = np.unpackbits(np.frombuffer(bytes.fromhex(row["bits"]), dtype=np.uint8))
with np.load(root / "finalists.npz", allow_pickle=False) as final:
    trace = final[row["number"]]
with np.load(root / "reference.npz", allow_pickle=False) as ref:
    scores = evaluate(spectrum(trace, ref["air"], float(ref["dt"])))
print(expand(bits).mean(), scores["outside_min_dB"], scores["sample_pass"])
```

金属覆盖率应为 0.44，带外最低透射约 −1.91 dB，达标标记为 1。自行运行搜索得到的每个原始文件位于 `.work/ga1000/`。仓库保留每个个体的判定频点及入选结构的长记录。重做全部时域求解见[运行指南](run.md#search)。
