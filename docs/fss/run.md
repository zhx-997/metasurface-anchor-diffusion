# 06　安装与运行

[仓库首页](../../README.md)　·　[上一篇　数据格式](data.md)　·　[回到版图与电磁模型](model.md)

所有命令都在仓库根目录执行。Python 模块名与 [fss/](../../fss/) 下的同名文件对应。仓库内的数值存档放在 [results/howard/](../../results/howard/)。重新计算使用 Git 忽略的 `.work/`，每个新算例使用独立目录。

| 任务 | 依赖 | 所需输入 |
| --- | --- | --- |
| [从存档复算](#cpu) | Python 3.10 以上、NumPy、SciPy | 仓库提供的 NPZ 和 CSV |
| [重新求解原图案](#gpu) | CuPy、CUDA 运行库、NVRTC，支持 CUDA Graph 的 GPU | [120 位编码](../../fss/geometry.py) |
| [从论文核对图线](#paper) | PyMuPDF、Pillow、NumPy、SciPy | 266 页压缩版原文和已求解的电场 |
| [复查边界和时间长度](#convergence) | 同 GPU 求解 | 原版图和基准时序 |
| [重新搜索](#search) | GPU 求解环境、DEAP | 搜索种子和条件。只重放种群顺序时可用 CPU |
| [重绘三张矢量图](#svg) | Matplotlib、lxml、NumPy、SciPy | 仓库中的数值存档 |

<a id="cpu"></a>

## 先核对一个空载算例

```sh
python -m pip install "numpy>=1.22" "scipy>=1.10"
python -m fss.geometry
python -m fss.audit
```

第一项检查独立构造 15 行边界，逐位翻转编码。输出应为 62 位取 1、476/900 格覆盖金属、6 个角接触。第二项从原始时域记录求复透射与反射，同时在 10 个频点直接求复指数内积。空载 `refined` 行应出现 13.49122 和 24.03980 GHz。加载结果按[参考面](model.md#两种参考面的交叉核验)分别输出。

### 其余 CPU 复算命令

| 命令 | 检查内容 | 预期输出 |
| --- | --- | --- |
| `python -m fss.section61` | 复算 0.250 mm 基板的原图、搜索和已有复核数据 | 已确认的五张版图、待补的 954 号及与 0.254 mm 的对照 |
| `python -m fss.prony` | 前 8,000 步外推和 60,000 步实算 | 5 个算例 × 3 种时序处理的误差 |
| `python -m fss.search_check` | 从 909 个频点重新计算两个代价与门槛 | 逐项核对搜索表，输出复核名单 |
| `python -m fss.confirm` | 用长时序核对短记录、外推及延长计算 | 每个入选编号的 8,000、40,000、60,000 步读数 |
| `python -m fss.loading` | 同一搜索版图的三种介质条件 | 空载、相对介电常数 2 和 4 的谷频及功率 |

如需验证种群生成顺序，另安装 `deap==1.4.3` 并运行 `python -m fss.genetic results/howard --replay`。这条命令只读取种子、父代目标值和既有编码。搜索过程的参数取自 [protocol.json](../../results/howard/protocol.json)。

<a id="gpu"></a>

## 重新计算图 6.1 的版图

本次使用 Python 3.10、NumPy 2.2.6、SciPy 1.15.3、CuPy 13.6.0、CUDA 12.8 与 DEAP 1.4.3。已有完整 CUDA 12 工具包时，在独立 Python 环境中安装

```sh
python -m pip install numpy==2.2.6 scipy==1.15.3 cupy-cuda12x==13.6.0 deap==1.4.3
```

Windows 另行安装 CUDA 运行时与编译库时，本次使用 `nvidia-cuda-runtime-cu12==12.8.90` 与 `nvidia-cuda-nvrtc-cu12==12.8.93`。将 `CUDA_PATH` 指向包含 `bin` 和 `include` 的 CUDA 运行库目录，`NVRTC_BIN` 指向含 NVRTC 动态库的目录。首次求解由 CuPy 编译 [yee.cu](../../fss/yee.cu)。程序在每个空载算例开始时计算裸基板，与平板解析解比较。

**只求一个算例**时，执行以下命令。输出目录会包含 `air.npz`、`slab.npz` 和 `y.npz`。

```sh
python -m fss.reference .work/example --pol y
```

| 选项 | 单位或取值 | 默认值或作用 |
| --- | --- | --- |
| `--pol` | `x`、`y`、`xy` | 默认 `xy`，分别求两个正交偏振。`y` 为版图纵向 |
| `--substrate` | mm | 0.254 |
| `--load` | 相对介电常数 | 省略时为空载。指定后附加厚 3.048 mm 的样品 |
| `--loss`、`--loss-ghz` | 无量纲、GHz | 样品损耗角正切默认为 0，材料换算参考频率默认为 15 GHz |
| `--steps`、`--n` | 步、格 | 60,000 和 120，分别须为 32 和 30 的倍数 |
| `--pml`、`--gap` | 格 | 吸收层厚度 16，单侧空气区 90 |
| `--air` | 目录 | 从已有算例读取相同网格、时长和监测面的纯空气时序 |
| `--probes` | GHz，可列多个值 | 额外保存指定频率的复切向电场 |

### 全套原版图对照

下列顺序先计算论文正文厚度 0.25 mm，再用 0.254 mm 做主对照。相同网格可共用空域参考。程序核对步长、层数和吸收层设置。

```sh
python -m fss.reference .work/large120 --substrate 0.25 --pol y
python -m fss.reference .work/published/empty --air .work/large120
python -m fss.reference .work/published/eps2 --load 2 --pol y
python -m fss.reference .work/published/eps4 --load 4 --pol y --air .work/published/eps2
python -m fss.reference .work/published/eps25 --load 2.5 --loss 0.1 --pol y --probes 10.8 19.16 --air .work/published/eps2
python -m fss.termination .work/published/eps2 .work/direct/eps2
python -m fss.termination .work/published/eps4 .work/direct/eps4
python -m fss.termination .work/published/eps25 .work/direct/eps25
python -m fss.loss .work/published/eps25 .work/field_check
python -m fss.archive --output .work/reference.npz
```

`published` 保存有限厚度结果，`direct` 保存从基板侧入射、介质侧匹配的对照。`field_check` 保存两个标注频率的单独求解及其切向场。最后一步检查各组输入、网格与时序，写入独立存档。

<a id="paper"></a>

## 从论文原图重新读取数据

代码按 [Howard 论文](validation.md#原文与复核入口)的压缩版标定，PDF 第 205、207、208 页分别为印刷页 178、180、181。取样依赖原始嵌入图像的尺寸与图例颜色。原文不随仓库分发。把命令中的 `dissertation.pdf` 换成相应文件路径。

```sh
python -m pip install "pymupdf>=1.24" "Pillow>=10"
python -m fss.check_figure "dissertation.pdf"
python -m fss.paper "dissertation.pdf" --output .work/digitized.npz
python -m fss.audit --results .work
```

`check_figure` 只读 PDF。后两项依赖前面全套算例的场数据和新打包的时序。复算仓库已保存的取样点时直接使用[CPU 命令](#cpu)。

<a id="convergence"></a>

## 重做边界、时长和损耗对照

```sh
python -m fss.reference .work/extended4 --steps 180000 --load 4 --pol y
python -m fss.reference .work/sub10 --loss-ghz 10 --air .work/published/empty --pol y
python -m fss.boundary .work/boundary/empty --steps 30016
python -m fss.boundary .work/boundary/eps4 --load 4
python -m fss.convergence --output .work/convergence.csv
```

`convergence` 逐点核对延长记录的前 60,000 步是否与仓库基准一致。跨设备复算时，浮点运算差异可能触发这项严格检查。见[误差定义](numerics.md)。

<a id="search"></a>

## 从随机种群重新搜索

<a id="resume250"></a>

### 从 GitHub 上的 0.250 mm 记录继续

使用 `research/dual-resonance-fss` 分支。先在仓库根目录执行 `python -m fss.section61`，仅核对存档。检查 25 代编码可另运行 `python -m fss.genetic results/howard/section61 --replay`，需要 DEAP。下面的命令供后续接手者使用，需要前文的 CUDA、CuPy 和 DEAP 环境。

将 [section61 目录](../../results/howard/section61/)完整复制到一个新的工作目录，保留其中的 `confirmed` 子目录。以下是 PowerShell 命令。已有副本时直接使用该副本，跳过复制。

```powershell
New-Item -ItemType Directory -Path .work -Force
if (Test-Path -LiteralPath .work/continue61) { throw "Choose a new work directory" }
Copy-Item -LiteralPath results/howard/section61 -Destination .work/continue61 -Recurse
```

按顺序执行下列命令。每条命令成功后再执行下一条。第一条读取六份已完成的长时序，只需新增第 954 号。用生成的 `confirmed.csv` 检查第 108 号仍是最早达标个体。第二条给它附加 3.048 mm 厚的无损样品，相对介电常数分别为 2 和 4。第三条核对全部入选结构的前 8,000 步、40,000 和 60,000 步读数、加载响应、编号和基板厚度。

```sh
python -m fss.confirm --results .work/continue61 --solve .work/continue61/confirmed
python -m fss.loading --history .work/continue61 --confirmed .work/continue61/confirmed --solve 108 --file .work/continue61/loaded.npz
python -m fss.section61 --results .work/continue61
```

第一条命令生成 `finalists.npz` 和 `confirmed.csv`。两者均已存在时使用 `python -m fss.confirm --results .work/continue61` 核对，避免覆盖已有结果。保留 0.254 mm 对照。原版图的加载数据在 `reference.npz` 中，搜索出的第 108 号使用独立的 `loaded.npz`。仓库提供了 1,000 张版图在 909 个核对频点的结果及入选 7 张的原始短时记录。1,000 份完整短时文件保存在原工作目录。

### 从头重复论文第 6.1 节的 0.250 mm 搜索

按前文安装 CuPy、CUDA 和 DEAP。执行下面的命令可以从随机种群完成整个[正文厚度复现](section61.md)，并用同一厚度重算论文原版图。

```sh
python -m fss.section61 --build .work/section61
python -m fss.section61 --results .work/section61/results
python -m fss.genetic .work/section61/results --replay
```

第一条命令会进行 1,000 个个体的电磁求解和后续长时复核。搜索过程中断后，在同一数值环境下再次运行相同命令，程序检查协议、空气参考和已完成的位串后继续。每个新实验使用独立工作目录。已有完整输出时用第二条命令复算，第三条命令单独核对种群生成顺序。

仅重新求解原图案及其介质加载，可以运行 `python -m fss.section61 --reference .work/section61`。该命令保留空载、有限样品、介质侧出射及场变换的计算文件。完整构建会复用同一工作目录中已完成的原版图算例。使用原论文核对参数图和场图对应关系时，另安装 PyMuPDF 和 Pillow，再运行 `python -m fss.section61 --pdf "dissertation.pdf"`。这项检查读取仓库中的 0.250 mm 存档和指定的原始 PDF。

要将自行读取的图线和场图统计也保存进新算例，先执行上述 `--reference` 命令，随后执行以下命令，再执行 `--build`。该步骤可选，电磁求解和随机搜索只需要仓库中的版图和数值基准。

```sh
python -m fss.paper "dissertation.pdf" --work .work/section61 --output .work/section61/paper/digitized.npz
```

程序对相同的空域、电磁网格和原版图时序采用逐点相等检查。跨设备重算时，GPU 的浮点运算差异可能触发此检查。仓库中的数据可直接通过 CPU 命令复算。

### 0.254 mm 的英制尺寸对照

```sh
python -m fss.genetic .work/ga1000
python -m fss.genetic .work/ga1000 --replay
python -m fss.search_check --export .work/ga1000 --results .work/replay
python -m fss.short_record .work/ga1000 --output .work/replay/ga-prony.csv
python -m fss.confirm --results .work/replay --solve .work/confirmed
python -m fss.loading --history .work/replay --confirmed .work/confirmed --solve 276 --file .work/replay/loaded.npz
```

第一条命令保存 `protocol.json`、空域和裸基板时序，并为每个个体写一份编号文件。每一代结束后更新 `history.csv`。中断后用相同命令、相同设备和数值环境继续，程序重建随机序列并核对已存的位串与空域数据。若使用不同种子或改变条件，应写入其他目录。

最后一条命令重做本文记录的第 276 个个体。不同的搜索结果应从其 `confirmed.csv` 选取同时通过复核的编号。`--solve` 需要对应的长时序文件。读数解释见[多目标搜索](search.md)。

<a id="svg"></a>

## 从仓库存档绘图

```sh
python -m pip install "matplotlib>=3.8" lxml
python -m fss.figures
```

绘图程序使用 Times New Roman、宋体和 DejaVu Sans，重写 [howard-spectra.svg](../howard-spectra.svg)、[howard-fields.svg](../howard-fields.svg)、[howard-search.svg](../howard-search.svg)。保存前检查文字范围与相互重叠，保存后检查 SVG 中是否嵌入位图。原图和重建图的含义见[原版图报告](validation.md)和[独立搜索结果](search.md#results)。
