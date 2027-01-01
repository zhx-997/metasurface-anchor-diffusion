# 超表面逆设计

当前分支 `research/dual-resonance-fss` 提供微波双谐振频率选择表面的版图、时域有限差分法（FDTD）求解器、多目标遗传搜索程序和复核数据。默认分支 `main` 维护光学多锚点条件扩散模型。本分支也保留了光学代码、设计问答和评估存档。

**[Howard 第 6.1 节复现](docs/fss/section61.md)**　0.250 mm 基板的 1,000 张版图中，6 张通过初筛，5 张通过长时复核。第 954 号未通过带外要求。第 108 号空载时两处谷底为 13.72、22.60 GHz，加载相对介电常数 4 的样品后为 9.43、15.38 GHz。[每组只复核三张的排序对照](docs/fss/section61.md#ranking)另行比较四种筛选规则。

| 研究方向 | 输入与输出 | 程序 | 存档 |
| --- | --- | --- | --- |
| [微波双谐振单元](docs/fss/model.md) | 两个目标频段与透射要求，搜索 120 位金属图案，求解随频率变化的复反射和透射 | [fss/](fss/) | [results/howard/](results/howard/) |
| [光学衍射单元 MetaGen B2](B2.md) | 单个波长与 49 个衍射级次的目标功率，生成 64 × 64 二值图案和高度 | [b2/](b2/) | [results/b2.npz](results/b2.npz) |

## 从存档开始

以下命令在仓库根目录执行。使用 Python 3.10 或更高版本，在当前 Python 环境中安装 NumPy 和 SciPy，即可在 CPU 上复算。原论文、训练集和生成器权重不参与这一步。

```sh
python -m pip install "numpy>=1.22" "scipy>=1.10"
python -m fss.section61
python -m fss.audit
```

`fss.section61` 复核 [0.250 mm 的完整记录](results/howard/section61/)，包括七份长时序与第 108 号的加载结果。`fss.audit` 从 [0.254 mm 的时域记录](results/howard/reference.npz)重算频谱，并和[论文图线读数](results/howard/digitized.npz)比较。后者的 `empty` 行对应保留基板的空载单元，10 MHz 采样间隔下两个谷为 13.49、24.04 GHz。

| 要做的事 | 命令 | 核对对象 |
| --- | --- | --- |
| 复算论文正文厚度的结果 | `python -m fss.section61` | 原图及其加载、双目标搜索、七张版图的长时复核和第 108 号的加载 |
| 比较每组三次长时求解的筛选方法 | `python -m fss.ranking` | 两个候选集合中四种方法各自选出的前三名及实算结果 |
| 检查碎片位序与周期边界 | `python -m fss.geometry` | 120 位分别控制哪些金属区域 |
| 检查短时外推误差 | `python -m fss.prony` | 前 8,000 步预测与 60,000 步实算 |
| 复算遗传搜索 | `python -m fss.search_check` | 每个候选的代价、谷频、谷深和带外透射 |
| 复核入选版图 | `python -m fss.confirm` | 同一版图在三种计算时长下的结果 |
| 检查独立设计的加载响应 | `python -m fss.loading` | 第 276 个版图的空载与两组介质加载结果 |
| 复算光学 B2 评估 | `python verify.py` | 四组生成器共 2,560 个候选的排名、误差与计时 |

## 双谐振技术文档

研究对象为 Christopher T. Howard 2025 年博士论文第 6.1 节的二值碎片单元。复现原图案可从[电磁模型](docs/fss/model.md)读到[验证报告](docs/fss/validation.md)。检查搜索得到的版图可从[独立搜索结果](docs/fss/search.md#results)按编号查阅[数据格式](docs/fss/data.md#search)。

| 文档 | 内容 | 对应实现 |
| --- | --- | --- |
| [正文厚度与英制尺寸对照](docs/fss/section61.md) | 论文参数、双频结果、独立重算和公开数据 | [section61.py](fss/section61.py) · [新一轮记录](results/howard/section61/) |
| [01　版图与周期电磁模型](docs/fss/model.md) | 图 6.1 的参数映射、材料层、Yee 网格、激励和参考面 | [geometry.py](fss/geometry.py) · [fdtd.py](fss/fdtd.py) · [yee.cu](fss/yee.cu) |
| [02　多目标遗传搜索](docs/fss/search.md) | 图 6.2 的种群更新、式（6.1）、筛选规则、独立搜索结果与加载复核 | [genetic.py](fss/genetic.py) · [objective.py](fss/objective.py) · [confirm.py](fss/confirm.py) |
| [03　原版图复现报告](docs/fss/validation.md) | 图 6.3 和图 6.4 的对照、介质边界、损耗定义与场图标注 | [reference.py](fss/reference.py) · [termination.py](fss/termination.py) · [loss.py](fss/loss.py) |
| [04　数值误差与收敛](docs/fss/numerics.md) | 裸基板解析校验、边界敏感性、可用频段及附录 C 的 Prony 外推 | [convergence.py](fss/convergence.py) · [prony.py](fss/prony.py) |
| [05　数据格式与读取示例](docs/fss/data.md) | NPZ 数组、CSV 字段、单位、编号和从记录恢复候选的方法 | [archive.py](fss/archive.py) · [response.py](fss/response.py) · [search_check.py](fss/search_check.py) |
| [06　安装与运行](docs/fss/run.md) | CPU 复算、CUDA 求解、搜索接续、原图取数和 SVG 绘制 | [audit.py](fss/audit.py) · [paper.py](fss/paper.py) · [figures.py](fss/figures.py) |

查看原图案的结果可直接打开[透射谱](docs/howard-spectra.svg)和[双频场分布](docs/howard-fields.svg)。查看遗传算法产生的结构及其响应可打开[独立搜索结果](docs/howard-search.svg)。

## 光学扩散技术文档

| 文档 | 内容 | 对应实现或数据 |
| --- | --- | --- |
| [九个环节与 29 项设计问答](B2.md) | 锚点、去噪、监督、强化学习和候选选择的设计依据 | [系统总图](docs/B2-system.svg) · [各环节分图与 TikZ 源文件](docs/figures/) |
| [网络结构与公式](docs/architecture.md) | 两通道结构残差、几何分类、条件映射和仿真奖励 | [anchors.py](b2/anchors.py) · [generator.py](b2/generator.py) · [feedback.py](b2/feedback.py) |
| [数据定义与评估](docs/evaluation.md) | 条件交换、候选漏选、单结构复算和计时范围 | [selection.py](b2/selection.py) · [verify.py](verify.py) · [冻结权重计时](results/frozen-timing.json) |

光学目录提供模型核心模块和候选存档。生成新图案需要原工程的锚点库和模型权重。微波实验的求解和搜索均可从本分支的版图编码开始。
