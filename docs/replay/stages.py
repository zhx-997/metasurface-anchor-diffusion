import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from render import Case, HERE, ROOT, S, W, Sheet, ease, field, mask


FPS = 16
WEB_WIDTH = 1152


class Records(Case):
    def __init__(self):
        super().__init__()
        with np.load(HERE / "stages.npz", allow_pickle=False) as d:
            self.groups = [d[f"group{k}"].astype(float)/16 for k in (2, 14, 37)]
            self.offset, self.moving = d["offset"], d["move"]/4
            self.matched, self.matches, self.mse = d["matched"], d["matches"], d["mse"]
            self.losses = d["losses"]
            self.goal, self.sim = d["target"].astype(float), d["power"].astype(float)
            self.threshold, self.rl_h = d["threshold"].item(), d["rl_height"]
        with np.load(HERE.parent / "figures/plates.npz", allow_pickle=False) as d:
            self.paths, self.errors = d["rollouts"], d["errors"].astype(float)
            self.adv = d["advantages"]
            np.testing.assert_array_equal(self.moving[[0,-1]], d["aligned"])
            np.testing.assert_allclose(self.matches[[0,-1]], d["prototypes"][[3,4]], atol=2e-6)
            np.testing.assert_allclose(self.rl_h[-1], d["heights"], atol=2e-7)
            for i, group in enumerate(self.groups):
                center = d["prototypes"][i].reshape(16,2,16,2).mean((1,3))
                np.testing.assert_allclose(group.mean(0), center, atol=2e-6)
        np.testing.assert_allclose(self.losses[:3].sum(), self.losses[3], atol=2e-7)
        self.diff = np.abs(self.sim-self.goal)
        np.testing.assert_allclose(self.diff.sum(1)/self.goal.sum(), self.errors, atol=3e-7)
        self.reward = 1/(1+self.errors)
        u = np.clip((self.reward-self.threshold)/(1-self.threshold+1e-8), -1, 1)
        self.scores = .5*(1+np.tanh(np.where(u>=0, 5., 2.)*u))
        self.z = (self.scores-self.scores.mean())/self.scores.std()
        np.testing.assert_allclose(self.z.clip(min=0), self.adv, atol=2e-7)
        self.binary = self.steps >= .5


class Page(Sheet):
    def __init__(self, height, title, context):
        self.im = Image.new("L", (W*S, height*S), 255)
        self.pen = ImageDraw.Draw(self.im)
        self.height = height
        self.text(32, 36, title, 33, anchor="lm")
        self.text(W-32, 37, context, 26, "song", "rm")
        self.line((32,70), (W-32,70), width=1.7)

    def note(self, left, right):
        y = self.height-73
        self.line((32,y), (W-32,y), width=1)
        self.text(32, y+38, left, 27, anchor="lm")
        self.text(W-32, y+38, right, 27, "song", "rm")

    def pulse(self, start, end, progress):
        a, b = np.array(start), np.array(end)
        if 0 < progress < 1:
            self.disc(*(a+(b-a)*progress), 7)

    def flow(self, x, y, end, progress):
        self.arrow(x,y,end)
        self.pulse((x,y), (end-9,y), progress)

    def cell(self, array, x, y, w):
        # 边框落在网格外侧，边界像素保留图案本身的值。
        self.paste(mask(array,w),x,y)
        self.rect(x-3,y-3,w+5.5,w+5.5,stroke=1.5)
        self.ticks(x,y,w,9,18)

    def area(self, array, x, y, w):
        # 正方形面积表示每块的平均材料占比。
        pitch = w/len(array)
        for (row,col), side in np.ndenumerate(np.rint(S*pitch*np.sqrt(array))/S):
            if side >= 1/S:
                self.rect(x+(col+.5)*pitch-side/2, y+(row+.5)*pitch-side/2,
                          side-1/S, side-1/S)
        self.rect(x,y,w,w,stroke=1.5)


def centers(c,t):
    p = Page(560, "簇内图案的逐点平均", "2,000 条记录　·　1,988 种图案　·　64 个几何中心")
    fraction = ease((t-.55)/5.55)
    for i,(k,group) in enumerate(zip((2,14,37), c.groups, strict=True)):
        x = 255+i*465
        n = 1+round((len(group)-1)*fraction)
        if i:
            p.line((x-233,98),(x-233,459),width=1)
        p.text(x-140,121,"当前样本",26)
        p.text(x+92,121,f"{k} 号簇均值",29)
        p.area(group[n-1],x-204,220,128)
        p.area(group[:n].mean(0),x-22,170,228)
        p.arrow(x-68,284,x-30)
        p.text(x-140,388,f"{n} / {len(group)}",29,"roman")
        step = 376/len(group)
        for j in range(len(group)):
            p.rect(x-188+j*step,437,step-2,14,stroke=0 if j<n else 1)
    p.note("按聚类结果依次计入每个样本", "方块面积表示区域内材料所占的比例")
    return p


def alignment(c,t):
    j = round(ease((t-.85)/5.15)*35)
    dy, dx = c.offset[j]
    k = c.matched[j]
    p = Page(560, "周期平移与最近中心", "64 个中心　·　每个中心比较 4,096 种位移")
    p.text(190,116,"参考图案",29)
    p.text(658,116,f"最近中心　#{k}",29)
    p.area(c.moving[j],46,156,288)
    p.area(c.matches[j],514,156,288)
    # 以边界原点的周期像标出平移量。
    a, b = 46+4.5*dx, 156+4.5*dy
    p.poly([(a-7,138),(a+7,138),(a,152)])
    p.poly([(28,b-7),(28,b+7),(42,b)])
    p.flow(354,298,494,j/35)
    p.text(424,254,f"下移 {dy} 行",26)
    p.text(424,338,f"右移 {dx} 列",26)
    p.line((850,100),(850,456),width=1)
    p.text(1128,116,"沿图示位移的均方误差",28)
    def point(n,error):
        return 972+404*n/35, 392-203*(error-.07)/.05
    p.line((972,177),(972,392),(1384,392),width=1.7)
    for y in (.07,.08,.09,.10,.11,.12):
        _,py = point(0,y)
        p.line((965,py),(972,py))
        p.text(954,py,f"{y:.2f}",23,"roman","rm")
    for n in range(0,36,5):
        px,_ = point(n,.07)
        p.line((px,392),(px,400))
        p.text(px,422,n,24,"roman")
    curve = [point(n,v) for n,v in enumerate(c.mse)]
    p.line(*curve,width=1.25)
    if j:
        p.line(*curve[:j+1],width=3)
    cx, cy = curve[j]
    p.line((cx,cy),(cx,392),width=1.25)
    p.disc(cx,cy,7)
    p.text(1174,458,"向右平移的列数",23,"song")
    p.note(f"当前匹配　{k} 号中心　　均方误差 {c.mse[j]:.4f}",
           f"全局最小值 {c.mse[-1]:.4f}　·　下移 4 行，右移 35 列")
    return p


TILES = (58,576,1094)


def noise(c,t):
    # 四个演示区间始终共用同一份噪声，网络只接收最后一个状态。
    phase = min(3,int(max(0,t-.6)/1.55))
    sigma = (phase + ease((t-.6-1.55*phase)/1.14))/8
    a, b = c.a>=.5, c.a+sigma*c.e>=.5
    flipped = a != b
    p = Page(610,"固定噪声，改变扰动幅度","M2 推理　·　开发目标 0　·　38 号锚点")
    for x,data,name in zip(TILES,(a,b,flipped),("起始图案","带噪图案","发生翻转的位置"),strict=True):
        p.text(x+144,114,name,30)
        p.cell(data,x,156,288)
        label = "翻转" if x==TILES[2] else "黑色"
        p.text(x+144,491,f"{label}像素　{int(data.sum()):,}",27)
    p.text(461,253,"+ σ ε",38,"italic")
    p.flow(374,300,548,sigma*2)
    p.text(461,340,"同一份噪声",25,"song")
    p.text(979,254,"逐点比较",28)
    p.flow(892,300,1066,sigma*2)
    p.text(979,340,"相对起点",25,"song")
    p.line((32,529),(W-32,529),width=1)
    p.text(150,571,f"σ = {sigma:.3f}",35,"italic")
    p.line((321,560),(1337,560),width=1.5)
    p.line((321,560),(321+2032*sigma,560),width=5)
    for i in range(5):
        x=321+254*i
        p.line((x,553),(x,568),width=1.7)
        p.text(x,589,f"{i/8:g}",25,"roman")
    p.disc(321+2032*sigma,560,8.5)
    return p


def wipe(p, before, after, x, y, w, part):
    # 分界线两侧直接取相邻两个已记录状态，不产生额外的网络输出。
    n = round(64*part)
    display = before.copy()
    display[:,:n] = after[:,:n]
    p.cell(display,x,y,w)
    if 0<n<64:
        pos=x+w*n/64
        p.line((pos,y-4),(pos,y+w+4),width=7,ink=255)
        p.line((pos,y-4),(pos,y+w+4),width=2.5)
        p.poly([(pos-8,y-18),(pos+8,y-18),(pos,y-5)])


def denoising(c,t):
    p = Page(610,"两次调用同一个条件去噪网络","M2 推理　·　开发目标 0　·　38 号锚点")
    one, two = ease((t-1.25)/2.1), ease((t-4.95)/2.1)
    p.text(202,114,"带噪输入",30)
    p.cell(c.binary[0],TILES[0],156,288)
    p.text(202,489,f"h = {c.h[0]:.6f} μm",29,"roman")
    for i,(start,progress,sigma,name) in enumerate(((.4,one,.5,"第一次更新"),(4.1,two,.25,"第二次输出"))):
        x = TILES[i+1]
        p.text(x+144,114,name,30)
        p.text(x-115,250,"SongUNet",30,"bold")
        p.flow(x-202,300,x-28,ease((t-start)/.86))
        p.text(x-115,342,f"σ = {sigma:.2f}",29,"italic")
        if t>=start+.85:
            wipe(p,c.binary[i],c.binary[i+1],x,156,288,progress)
        else:
            p.rect(x-3,153,293.5,293.5,stroke=1.5)
            p.ticks(x,156,288,9,18)
            p.text(x+144,249,"结构估计",27)
            p.text(x+144,304,"与输入取均值" if i==0 else "直接作为输出",29)
            changes = np.count_nonzero(c.binary[i] != c.binary[i+1])
            p.text(x+144,358,f"翻转 {changes:,} 个像素",25,"song")
        if progress>=1:
            p.text(x+144,489,f"h = {c.h[i+1]:.6f} μm",29,"roman")
        elif progress>0:
            n = round(progress*64)
            diff = np.count_nonzero(c.binary[i,:,:n] != c.binary[i+1,:,:n])
            p.text(x+144,489,f"已显示 {diff:,} 处变化",25,"song")
        if progress==1:
            change = np.count_nonzero(c.binary[i] != c.binary[i+1])
            p.text(x-115,398,f"翻转 {change:,} 点",24,"song")
    if t<4.1:
        left = "第一步取带噪输入与结构估计的均值"
    else:
        left = "第二步读取前一步的连续状态，直接输出结构估计"
    p.note(left, "两步共用目标功率与波长　λ = 0.800 μm")
    return p


def model(p, forward, backward, frozen):
    # 两条反馈路径共用同一张网络简图。每列特征图对应一个空间分辨率。
    p.text(175,110,"共享生成器",29)
    p.rect(60,144,230,246,stroke=1.8)
    p.text(175,177,"SongUNet",32,"bold")
    for j in range(3):
        p.line((90+j*29,222+j*22),(260-j*29,222+j*22),width=1.1)
    for i in range(7):
        level = min(i,6-i)
        x, y = 88+29*i, 234+level*21
        height = (55,37,26,17)[level]
        if i<6:
            p.line((x,y),(x+29,234+min(i+1,5-i)*21),width=1.7)
        active = 7*forward>=i+1 or 7*backward>=7-i
        p.rect(x-8,y-height/2,16,height,0 if active else 255)
        p.rect(x-8,y-height/2,16,height,stroke=1.8)
    p.line((60,325),(290,325),width=1.4)
    if backward>=1 and not frozen:
        p.rect(60,325,230,65)
    p.text(175,358,"条件输入层冻结" if frozen else "条件输入层可训练",
           25,ink=255 if backward>=1 and not frozen else 0)


def feedback(p, x, y, progress, caption):
    p.text(720,449,caption,27)
    path = np.array([(x,y),(x,487),(32,487),(32,268),(58,268)],dtype=float)
    lengths = np.linalg.norm(np.diff(path,axis=0),axis=1)
    done = 0.
    for a,b,length in zip(path[:-1],path[1:],lengths,strict=True):
        direction = (b-a)/length
        for start in np.arange(0,length,18):
            passed = done+start<=progress*sum(lengths)
            p.line(a+start*direction,a+min(start+10,length)*direction,
                   width=3.5 if passed and progress>0 else 1.55)
        distance = progress*sum(lengths)-done
        if 0<distance<=length and progress<1:
            loc = a+distance*direction
            normal = np.array([-direction[1],direction[0]])
            p.poly([loc+direction*11,loc-direction*11+normal*10,loc-direction*11-normal*10])
        done += length
    p.poly([(59,268),(44,262),(44,274)])


def loss(c,t):
    p = Page(600,"第一次反馈　几何监督","监督训练第 31 步　·　匹配锚点 38　·　σ = 0.25")
    model(p, ease((t-.3)/.95) if t<7.75 else 0, ease((t-7.75)/.83), False)
    p.flow(300,267,364,ease((t-1.25)/.38))
    p.text(494,110,"64 个分类标签",28)
    batches = min(8,max(0,int((t-1.42)/.41)))
    for k in range(64):
        row,col = divmod(k,8)
        x, y = 382+32*col,156+32*row
        if k==38:
            p.rect(x-15,y-15,30,30)
            p.text(x,y,38,23,"bold",ink=255)
        else:
            p.disc(x,y,6,outline=0 if row<batches else 1.5)
    if 1.62<t<4.7 and batches<8:
        p.rect(366,141+32*batches,256,30,stroke=1.7)
    p.text(903,110,"三项监督损失",28)
    p.line((640,268),(676,268),(676,180),(676,354),width=1.7)
    for i,(label,n) in enumerate(zip(("图案重建","高度重建","几何分类"),(1,1,64),strict=True)):
        y = 180+87*i
        p.flow(676,y,736,ease((t-4.7-.22*i)/.38))
        p.text(752,y-4,label,26,anchor="lm")
        p.text(882,y-4,f"{n} 项",23,"song","lm")
        if t>=4.98+.22*i:
            p.text(1088,y-4,f"{c.losses[i]:.5f}",29,"roman","rm")
        p.line((752,y+22),(1088,y+22),width=.9)
        fill = ease((t-4.98-.22*i)/.67)
        if fill>0:
            p.rect(752,y+18,336*fill*c.losses[i]/c.losses[3],8)
        p.line((1100,y),(1130,y),width=1.5)
    p.line((1130,180),(1130,354),width=1.5)
    p.flow(1130,267,1180,ease((t-5.95)/.45))
    p.text(1293,110,"等权求和",28)
    p.rect(1189,198,208,139,stroke=1.7)
    p.text(1293,236,"总损失",26)
    if t<6.3:
        p.text(1293,289,"Σ",38,"roman")
    else:
        p.text(1293,291,f"{c.losses[3]:.5f}",38,"bold")
    feedback(p,1293,337,ease((t-6.35)/1.4),"累积 8 批梯度，统一更新生成器参数")
    if t<1.62:
        status = "在全部锚点上计算结构估计与匹配分数"
    elif t<4.7:
        status = f"每批计算 8 个锚点　·　已处理 {8*batches} / 64"
    elif t<6.35:
        status = "按标签选取重建分支，汇总三项损失"
    else:
        status = "监督梯度传回生成器及其条件输入层"
    p.note(status, "38 号参与两项重建，全部锚点参与分类")
    return p


def candidates(c,t):
    p = Page(630,"从同一锚点采样四条轨迹","强化学习第 1 轮　·　38 号锚点　·　波长 0.800 μm")
    p.cell(c.a>=.5,493,96,80)
    p.text(603,119,"共同起点",27,anchor="lm")
    p.text(603,158,"图案与高度分别加噪",26,"song","lm")
    p.line((720,186),(720,199),width=1.75)
    p.line((195,199),(1245,199),width=1.75)
    phase = int(t>=3.1)+int(t>=5.65)
    start = (.80,3.10,5.65)[phase]
    progress = ease((t-start)/1.63)
    for j in range(4):
        x = 195+350*j
        p.line((x,199),(x,242),width=1.7)
        p.pulse((720,199),(x,199),ease((t-.19)/.36))
        p.pulse((x,199),(x,236),ease((t-.55)/.29))
        p.poly([(x,243),(x-6,229),(x+6,229)])
        p.text(x+27,223,f"轨迹 {j+1}",24,"song","lm")
        start_image = c.a>=.5 if phase==0 else c.paths[phase-1,j]
        wipe(p,start_image,c.paths[phase,j],x-119,262,238,progress)
        if progress==1:
            p.text(x,532,f"h = {c.rl_h[phase,j]:.6f} μm",27,"roman")
        else:
            p.text(x,532,("初始扰动","第一次更新","第二次更新")[phase],25,"song")
    p.note(("分别采样初始噪声　σ = 0.50","第一次去噪后加入探索噪声","第二次去噪后加入探索噪声")[phase],
           "64 个锚点各采样 4 次，共 256 个候选")
    return p


def power(c,t):
    j = min(3,int(t/2.8))
    local = t-j*2.8
    p = Page(600,"比较 49 个衍射级次的透射功率","强化学习第 1 轮　·　38 号锚点　·　波长 0.800 μm")
    p.text(170,122,f"轨迹 {j+1} 的结构",28)
    p.cell(c.paths[-1,j],54,200,232)
    p.text(170,472,f"h = {c.rl_h[-1,j]:.6f} μm",26,"roman")
    p.text(346,280,"RCWA",25,"bold")
    p.flow(304,315,388,ease(local/.37))
    peak = max(c.goal.max(), c.sim.max())
    cut = ease((local-.37)/1.08)
    for x,label,value,reveal in ((550,"仿真功率",c.sim[j],cut),
                                 (890,"目标功率",c.goal,1.),
                                 (1254,"逐项绝对差",c.diff[j],cut)):
        p.text(x,122,label,29)
        field(p,value,x-140,175,280,peak,reveal)
    p.text(720,315,"−",44,"roman")
    p.text(1079,315,"=",44,"roman")
    p.line((397,167),(397,463),width=2)
    p.line((1043,167),(1043,463),width=2)
    p.text(901,489,"三图共用同一比例，圆面积表示功率或功率差",25,"song")
    if cut==1:
        label=f"相对 L1 误差　{c.errors[j]:.4f}"
    else:
        label="比较仿真与目标的对应级次"
    p.note(f"轨迹 {j+1} / 4　　绝对差之和除以目标总功率",label)
    return p


def rewards(c,t):
    p = Page(600,"第二次反馈　电磁奖励","强化学习第 1 轮　·　38 号锚点　·　4 条轨迹")
    model(p,ease((t-.15)/.8) if t<9.5 else 0,ease((t-9.5)/.8),True)
    p.flow(300,267,343,ease((t-.95)/.41))
    p.text(396,110,"轨迹",27)
    p.text(1353,110,"策略梯度",26)
    for j,arr in enumerate(c.paths[-1]):
        y = 179+65*j
        p.text(365,y,j+1,28,"bold")
        p.paste(mask(arr,48),389,y-24)
        p.rect(389,y-24,48,48,stroke=1.3)
    locations = (536,694,852,1010,1168)
    stages = ("仿真误差","原始奖励","校准奖励","组内优势","截断后")
    values = (c.errors,c.reward,c.scores,c.z,c.adv)
    for i,(x,title,column) in enumerate(zip(locations,stages,values,strict=True)):
        p.text(x,110,title,26)
        phase = ease((t-1.3-i*1.19)/.88)
        p.line((x-63,139),(x+63,139),width=.9)
        if phase>0:
            p.line((x-63,139),(x-63+126*phase,139),width=3.7)
        for j,value in enumerate(column):
            y = 179+65*j
            delay = 1.3+i*1.19+j*.12
            part = ease((t-delay)/.45)
            if i:
                p.pulse((x-97,y),(x-61,y),part)
            if part<1:
                if i==0:
                    p.line((x-45,y),(x+45,y),width=1)
                continue
            if i==4 and value>0:
                p.rect(x-59,y-23,118,46)
                p.text(x,y,f"{value:.3f}",31,"bold",ink=255)
            else:
                number = f"{value:.4f}" if i<3 else f"{value:.3f}"
                p.text(x,y,number,29,"roman")
            if i==3:
                p.line((x,y+16),(x,y+26),width=1.2)
                p.line((x,y+21),(x+40*value,y+21),width=4)
    p.line((457,150),(457,401),width=1.2)
    p.line((1255,150),(1255,401),width=1.2)
    if t>=6.93:
        for j in np.flatnonzero(c.adv>0):
            y = 179+65*int(j)
            p.line((1270,y),(1320,y),(1320,276),width=1.7)
            p.pulse((1270,y),(1320,y),ease((t-6.93)/.25))
            p.pulse((1320,y),(1320,276),ease((t-7.18)/.37))
        p.arrow(1320,276,1365)
        p.line((1385,297),(1385,401),width=1.7)
    p.disc(1385,276,21,outline=1.8)
    p.text(1385,276,"Σ",30,"roman")
    feedback(p,1385,401,ease((t-7.55)/1.95),"策略梯度与 0.1 倍监督梯度相加，更新生成器")
    labels = ("按锚点分组，保留每条轨迹的两步动作","读取四个候选的相对 L1 误差",
              "原始奖励　r = 1 / (1 + E)",f"按历史阈值 {c.threshold:.4f} 校准奖励",
              "在同组四个候选间标准化校准奖励","负优势截为零，保留轨迹 1 和 4",
              "按正优势加权，计算两步动作的策略梯度","梯度通过动作概率传回共享生成器")
    idx = int(np.searchsorted((1.3,2.49,3.68,4.87,6.06,7.05,7.75),t))
    p.note(labels[idx],"全批共 64 组，图中展示其中一组")
    return p


@lru_cache(maxsize=1)
def grid(c):
    return c.bank(False).resize((368*S,368*S),Image.Resampling.LANCZOS)


def selection(c,t):
    k = c.winner
    p = Page(600,"正向网络初筛与仿真复核","M2 推理　·　开发目标 0　·　波长 0.800 μm")
    p.text(220,110,"64 个候选",28)
    p.paste(grid(c),36,140)
    n = min(13,int(13*ease((t-.3)/2.9)))
    # 入围顺序由正向模型确定，右侧只读这 13 个结构的 RCWA 误差。
    for slot in range(round(64*ease((t-2.85)/.91))):
        if slot not in c.keep:
            x,y = 36+slot%8*46,140+slot//8*46
            p.rect(x+2,y+2,42,42,255)
            p.disc(x+23,y+23,2.4)
    for slot in c.keep[:n]:
        x,y = 36+int(slot%8)*46,140+int(slot//8)*46
        p.rect(x,y,46,46,stroke=4)
    p.text(738,110,"入围候选的相对 L1 误差",27)
    p.line((503,157),(503,423),(1048,423),width=1.7)
    def ordinate(value):
        return 423-259*(value-.4)
    for value in (.4,.6,.8,1.,1.2,1.4):
        y = ordinate(value)
        p.line((494,y),(503,y))
        p.text(485,y,f"{value:.0%}",23,"roman","rm")
    p.disc(607,489,7,outline=1.7)
    p.text(630,489,"预测",25,anchor="lm")
    p.disc(802,489,7)
    p.text(822,489,"仿真",25,anchor="lm")
    m = min(13,max(0,int((t-3.5)*2)))
    for j,slot in enumerate(c.keep):
        x = 528+41*j
        y, end = ordinate(c.estimated[slot]),ordinate(c.measured[slot])
        p.text(x,446,f"{slot:02d}",24,"bold" if slot==k else "roman")
        if j<n:
            p.disc(x-6,y,6.25,outline=1.7)
        if j<m:
            p.line((x-6,y),(x+6,end),width=1.25)
            p.disc(x+6,end,6.25)
    if m==13:
        p.disc(534,ordinate(c.measured[k]),13,outline=1.7)
    p.line((1075,99),(1075,502),width=1.2)
    reveal = ease((t-10)/.84)
    if m<13:
        p.text(1247,110,"预测误差最低" if t<3.5 else "正在复核",29)
        index = c.keep[m]
        p.cell(c.masks[index],1119,159,256)
        p.text(1247,458,f"编号 {index}　·　预测第 {m+1} 名",25)
        p.text(1247,495,f"E = {c.estimated[index]:.3%}",28,"roman")
    else:
        p.text(1247,110,f"最终结构　#{k}",29)
        p.cell(c.masks[k],1119,159,256)
        p.text(1247,458,f"h = {c.height[k]:.6f} μm",28,"roman")
        p.text(1247,495,f"E = {c.measured[k]:.3%}",29,"bold")
        p.rect(1102,140,290*reveal,3)
    if n<13:
        status = f"按预测误差升序选出候选　{n} / 13"
    elif m<13:
        status = f"逐一复核入围结构　{m} / 13"
    else:
        status = f"{k} 号的仿真误差最低，仍高于 10% 的达标阈值"
    p.note(status,"横轴为候选编号，按预测误差排列")
    return p


# 各环节保留独立的观察时间。将结束处的完整图放在首帧，循环时连续播放。
CHAPTERS = (
    ("01-centers", centers, 8),
    ("02-alignment", alignment, 8),
    ("03-noise", noise, 9),
    ("04-denoising", denoising, 10),
    ("05-loss", loss, 11),
    ("06-candidates", candidates, 10),
    ("07-power", power, 12),
    ("08-rewards", rewards, 13),
    ("09-selection", selection, 13),
)


def encode(c, name, draw, seconds, destination):
    height = draw(c,0).height
    web_height = round(height*WEB_WIDTH/W)
    # 二值图形在放大两倍的画布上绘制，灰阶仅用于边缘抗锯齿。
    graph = (f"[0:v]scale={WEB_WIDTH}:{web_height}:flags=lanczos[web];"
             "[web][1:v]paletteuse=dither=none:diff_mode=rectangle[loop]")
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y",
               "-f","rawvideo","-pix_fmt","gray","-s",f"{W*S}x{height*S}","-r",str(FPS),
               "-i","pipe:0","-i","palette.png","-filter_complex_threads","2",
               "-filter_complex",graph,"-map","[loop]","-an","-gifflags","+transdiff+offsetting",
               "-loop","0","-map_metadata","-1",f"{name}.gif"]
    with subprocess.Popen(command, cwd=destination, stdin=subprocess.PIPE) as encoder:
        for n in range(seconds*FPS):
            t = (n/FPS-.75)%seconds
            encoder.stdin.write(draw(c,t).im.tobytes())
        encoder.stdin.close()
        status = encoder.wait()
        if status:
            raise subprocess.CalledProcessError(status,command)
    file = destination/f"{name}.gif"
    with Image.open(file) as animation:
        assert animation.size==(WEB_WIDTH,web_height) and animation.info["loop"]==0
        assert animation.n_frames==seconds*FPS
    print(file.name,seconds,"s",file.stat().st_size,"bytes",flush=True)


def render(destination, numbers):
    destination.mkdir(exist_ok=True,parents=True)
    palette = np.repeat(np.rint(np.linspace(0,255,64)).astype("u1"),4).reshape(16,16)
    Image.fromarray(palette).convert("RGB").save(destination/"palette.png")
    records = Records()
    for number in numbers:
        encode(records,*CHAPTERS[number-1],destination)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Render the nine B2 architecture animations")
    parser.add_argument("--out",type=Path,default=ROOT/".work"/"replay")
    parser.add_argument("--stages",nargs="+",type=int,choices=range(1,10),default=range(1,10))
    args = parser.parse_args()
    render(args.out.resolve(),args.stages)
