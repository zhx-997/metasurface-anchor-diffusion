# 38 号超表面的近红外分光

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="bench.png" />
  <source media="(prefers-reduced-motion: no-preference)" type="image/webp" srcset="bench.webp" />
  <img src="bench.gif" width="100%" alt="近红外分光三维示意。800 nm 光束垂直入射二氧化硅超表面，观察屏显示 37 个传播级次。" />
</picture>

[24 秒光路视频](bench.mp4?raw=true) · [74 秒完整影片](../replay/design.mp4?raw=true) · [实验台静帧](bench.png) · [训练与推理对照图](../figures/case.svg) · [系统架构](../../README.md#architecture)

本片用三维模型展示透射式超表面如何将法向入射光分配到多个方向。实验台、光源和观察屏是为说明光路搭建的虚拟场景。周期单元的图案、高度与各级次的透射功率取自[候选存档](../../results/b2.npz)。画面中的白线标记近红外光路，器件性能依据 RCWA 计算结果评价。

| 时间 | 镜头 | 数据与画面 |
| --- | --- | --- |
| 0–5 秒 | 光源与实验台 | 波长 800 nm，横电偏振（TE），从二氧化硅基底一侧法向入射。 |
| 5–9 秒 | 样片夹具 | 开发目标 0 的 38 号候选。方形窗口标记图案区域。 |
| 9–15 秒 | 微结构 | 64 × 64 图案沿两个方向各重复 5 次。材料区高度 1.010525 μm，周期 2.86 μm。左上角展示一个周期的原始二值图案。 |
| 15–19 秒 | 分光 | 空间中标出透射功率最高的五个方向。它们合计占全部透射级次功率的 68.07%。 |
| 19–24 秒 | 观察屏 | 显示 37 个传播级次。镜头最终正对屏幕，矩阵的行号向下增加，列号向右增加。 |

## 目标与仿真的光斑对照

![目标与仿真透射功率在观察屏上的位置。两张图共用圆面积标尺。方框标出 (2, −2) 级，右图给出绝对偏差最大的五个级次。](comparison.svg)

目标与仿真使用相同的波长、周期和入射方向，因而各级次的位置一致。比较两张图时，主要看同一位置上圆面积的变化。偏差最大的是左下方的 $(2,-2)$ 级，光斑中心在零级左侧 41.16 mm、下方 41.16 mm。目标要求该级次接收入射功率的 10.31%，仿真得到 1.04%，相差 9.27 个百分点。右图五个级次合计占全部绝对偏差的 49.76%。

## 从级次到光斑

存档中 `bits[2, 0, 38]` 解包后有 2,006 个材料像素，`height[2, 0, 38]` 给出整体高度。微结构镜头保留原图中的孤立像素、孔洞和边界。镜头中的反射、景深与表面高光用于呈现几何形貌。仿真透射功率直接读取 `power[2, 0, 38]`，对应[求解函数](../../b2/selection.py)提取的中央 7 × 7 个级次。

以矩阵中心为零级，行、列偏移分别记为 $m,n$，两者的范围均为 $-3$ 至 $3$。设真空波长为 $\lambda$，正方形周期为 $P$。在法向入射、空气侧出射的条件下，根据[周期结构的光栅方程](https://optics.synopsys.com/hc/en-us/articles/360034394354-Grating-projections-in-FDTD-overview)，出射方向余弦满足

$$
u=\frac{n\lambda}{P},\qquad v=\frac{m\lambda}{P},\qquad w=\sqrt{1-u^2-v^2}.
$$

对 $w>0$ 的级次，以零级光斑为原点，向右、向下为正，屏面坐标为

$$
(x,y)=D\left(\frac{u}{w},\frac{v}{w}\right).
$$

本例中有 37 个方向满足传播条件。另外 12 个位置的存档透射功率均为零。第一级沿单轴偏转约 16.24°，第三级偏转约 57.05°。因此，观察屏边缘的光斑间距比中央更大。

虚拟屏距 $D$ 取 45 mm，屏面有效边长取 176 mm。按上式计算，单轴最大偏移约为 80.96 mm。屏距、外壳尺寸、光线宽度和光斑扩散范围都是场景参数。屏面用固定形状的光斑标示出射方向，亮度系数取 $\ln(1+40p/p_{\max})/\ln(41)$，使较弱的级次也能辨认。定量比较使用原始功率，光斑直径仅用于显示。

## 重绘

[场景脚本](scene.py)使用 Blender 4.5 LTS、Cycles 和 OptiX 渲染五个镜头。[合成脚本](film.py)调用 FFmpeg 生成无声影片，并用华文中宋标注镜头。运行环境需要能使用 OptiX 的 NVIDIA 显卡，且字体目录中有 `STZHONGS.TTF`。

在仓库根目录运行以下命令。若 Blender 没有加入系统搜索路径，将 `--blender` 的参数换成可执行文件的路径。

```sh
python -m pip install numpy Pillow opencv-python imageio-ffmpeg
python docs/optics/film.py --blender blender
```

源镜头写入 `.work/optics/`，成片写入 `.work/optics/web/`。已有五段源镜头时，运行 `python docs/optics/film.py` 可单独合成。MP4 为 1920 × 1080、24 帧/秒，WebP 用于首页循环播放，GIF 为九秒节选。启用减少动态效果时显示实验台静帧。

[功率对照图脚本](comparison.py)直接从存档重绘矢量图，不需要 Blender。图中使用华文中宋、宋体和 Times New Roman。

```sh
python -m pip install numpy matplotlib lxml
python docs/optics/comparison.py
```
