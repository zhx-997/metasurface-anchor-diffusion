import argparse
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess

import cv2
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw

from render import HERE, ROOT, S, W, Sheet, mask
from system import Example, HEIGHT, progress


SIZE=(1920,1080)
FPS=24
DURATION=74
BG=12
WHITE=247
GREY=211
ONLINE=(960,540)
FALLBACK=(640,360)
STEPS=("聚类","配对","加噪","去噪","监督","候选","仿真","奖励","筛选")
cv2.setNumThreads(2)


class Sequence(Example):
    def __init__(self):
        super().__init__()
        with np.load(HERE/"story.npz",allow_pickle=False) as source:
            self.members=source["members"].astype(float)/16
            self.shifted=source["shifted"].astype(float)/4
            self.e_train=source["teacher_noise"]
        with np.load(HERE.parent/"figures/case.npz",allow_pickle=False) as source:
            np.testing.assert_array_equal(self.shifted[[0,-1]],source["coverage"]/4)
        self.center=self.a.reshape(32,2,32,2).mean((1,3))
        np.testing.assert_allclose(self.members.mean(0),self.a.reshape(16,4,16,4).mean((1,3)),atol=2e-6)
        assert len(self.members)==33 and self.e_train.shape==self.a.shape
        self.training_input=self.a+.25*self.e_train
        self.peak_group=max(self.goal.max(),self.sim.max())
        self.order=int(np.argmax(np.abs(self.target-self.power[self.winner])))
        assert self.order==36 and self.winner==38 and np.flatnonzero(self.adv>0).tolist()==[0,3]


class Frame(Sheet):
    def __init__(self):
        self.im=Image.new("L",(W*S,HEIGHT*S),BG)
        self.pen=ImageDraw.Draw(self.im)

    def label(self,x,y,text,size=30,style="title",anchor="mm",ink=WHITE):
        self.text(x,y,text,size,style,anchor,ink)

    def title(self,title,context,stage,other=None):
        self.label(52,63,title,43,anchor="lm")
        self.label(1388,65,context,27,"song","rm",GREY)
        self.line((52,119),(1388,119),width=1.25,ink=120)
        self.line((52,704),(1388,704),width=1.25,ink=120)
        for i,word in enumerate(STEPS,1):
            x=87+(i-1)*153
            active=i in (stage,other)
            ink=WHITE if active else 165
            self.disc(x,756,20,ink,outline=0 if active else 1.4)
            self.label(x,756,i,27,"bold",ink=BG if active else ink)
            self.label(x+34,755,word,26,"title" if active else "song","lm",ink)
        return self

    def cell(self,values,x,y,w,outline=True):
        # x,y 为图案中心，描边放在网格之外。
        self.paste(mask(values,w),x-w/2,y-w/2)
        if outline:
            self.rect(x-w/2-6,y-w/2-6,w+12,w+12,ink=156,stroke=1.3)

    def area(self,a,x,y,w):
        self.rect(x-w/2,y-w/2,w,w,ink=WHITE)
        pitch=w/len(a)
        for (i,j),d in np.ndenumerate(np.rint(np.sqrt(a)*pitch*S)/S):
            if d>=1/S:
                self.rect(x-w/2+(j+.5)*pitch-d/2,y-w/2+(i+.5)*pitch-d/2,d-1/S,d-1/S)

    def matrix(self,values,x,y,w,peak,cut=1.,mark=-1):
        d=w/7
        left=x-w/2
        top=y-w/2
        for i in range(8):
            self.line((left+d*i,top),(left+d*i,top+w),ink=108,width=1)
            self.line((left,top+d*i),(left+w,top+d*i),ink=108,width=1)
        for i,value in enumerate(values):
            row,col=divmod(i,7)
            if row+.5<=cut*7 and value>0:
                self.disc(left+(col+.5)*d,top+(row+.5)*d,.448*d*np.sqrt(value/peak),WHITE)
        if 0<cut<1:
            self.line((left-5,top+w*cut),(left+w+5,top+w*cut),ink=WHITE,width=2.6)
        if mark>=0:
            row,col=divmod(mark,7)
            self.rect(left+d*col,top+d*row,d,d,ink=WHITE,stroke=3)

    def route(self,points,part,dashed=False):
        coords=np.asarray(points,dtype=float)
        lengths=np.linalg.norm(np.diff(coords,axis=0),axis=1)
        distance=part*sum(lengths)
        for a,b,length in zip(coords[:-1],coords[1:],lengths,strict=True):
            u=(b-a)/length
            normal=np.array([-u[1],u[0]])
            if dashed:
                for k in np.arange(0,length,19):
                    self.line(a+k*u,a+min(length,k+10)*u,ink=WHITE if k<distance else 126,
                              width=3.7 if k<distance else 1.6)
            else:
                self.line(a,b,ink=124,width=1.6)
                if distance>0:
                    self.line(a,a+min(length,distance)*u,ink=WHITE,width=3.3)
            if 0<distance<=length and part<1:
                end=a+distance*u
                self.disc(*end,7,WHITE)
            distance-=length
        self.poly([b,b-16*u+7*normal,b-12*u,b-16*u-7*normal],WHITE if part>.9 else 204)

    def network(self,y,forward,backward,freeze):
        self.rect(513,y-111,414,222,ink=WHITE,stroke=2.)
        self.label(720,y-73,"SongUNet",38,"bold")
        self.label(720,y+79,"条件输入层冻结" if freeze else "条件输入层参与训练",24,"song")
        for j in range(3):
            self.line((569+50*j,y-27+20*j),(871-50*j,y-27+20*j),ink=146,width=1.3)
        for j in range(7):
            level=min(j,6-j)
            x=570+j*50
            z=y-9+level*15
            h=(63,48,34,21)[level]
            if j<6:
                self.line((x,z),(x+50,y-9+min(j+1,5-j)*15),ink=WHITE,width=2.)
            on=7-j<=7*backward if backward>0 else j+1<=forward*7
            self.rect(x-15,z-h/2,30,h,ink=WHITE if on else BG)
            self.rect(x-15,z-h/2,30,h,ink=WHITE,stroke=1.8)

    def finish(self):
        return cv2.resize(np.asarray(self.im),SIZE,interpolation=cv2.INTER_AREA)


def switch(left,right,fraction):
    return cv2.addWeighted(left,1.-fraction,right,fraction,0.)


def reveal(p,a,b,x,y,w,amount):
    # 分界线只切换两个真实状态，不补造中间网络预测。
    n=round(64*amount)
    view=a.copy()
    view[:,:n]=b[:,:n]
    p.cell(view,x,y,w)
    if 0<n<64:
        px=x-w/2+n*w/64
        p.line((px,y-w/2),(px,y+w/2),ink=0,width=6)
        p.line((px,y-w/2-10),(px,y+w/2+10),ink=WHITE,width=2.5)
        p.poly([(px-7,y-w/2-19),(px+7,y-w/2-19),(px,y-w/2-9)],WHITE)


def clusters(c,t):
    p=Frame().title("建立几何锚点库","训练阶段    2,000 条记录  ·  1,988 种图案",1)
    f=progress(t,5.7,8.8)
    n=1+round(32*f)
    p.label(215,184,"38 号簇的样本",30)
    for k,j in enumerate((0,8,16,32)):
        p.area(c.members[j],137+156*(k%2),330+156*(k//2),136)
    p.label(215,629,"共 33 种，图示 4 种",25,"song",ink=GREY)
    p.route(((390,410),(467,410)),f)
    p.area(c.members[:n].mean(0),644,407,292)
    p.label(644,184,"逐点平均",30)
    p.label(644,605,f"{n} / 33",32,"roman")
    p.line((498,639),(790,639),ink=106,width=2)
    p.line((498,639),(498+292*n/33,639),ink=WHITE,width=5)
    p.route(((820,410),(920,410)),progress(t,7.6,9.05))
    p.label(1157,173,"64 个连续中心",30)
    for i,a in enumerate(c.centers):
        x=982+i%8*50
        y=235+i//8*50
        if i<round(64*progress(t,5.75,8.05)):
            p.cell(a,x,y,40,False)
        else:
            p.rect(x-20,y-20,40,40,ink=94,stroke=1.)
    if t>7.45:
        p.rect(1253,406,58,58,ink=WHITE,stroke=4)
    p.label(1157,650,"按 0.5 阈值显示",25,"song",ink=GREY)
    return p.finish()


def pairing(c,t):
    p=Frame().title("将参考图案对齐到锚点","监督训练    第 31 步",2)
    j=round(43*progress(t,9.95,12.62))
    dy=round(10*j/43)
    for x,values,name in ((230,c.shifted[0],"参考图案"),(720,c.shifted[j],"周期平移"),
                          (1210,c.center,"38 号锚点")):
        p.label(x,190,name,32)
        p.area(values,x,405,312)
    p.route(((408,405),(542,405)),j/43)
    p.route(((898,405),(1032,405)),progress(t,12.1,12.95))
    p.label(230,625,"原始位置",27,"song",ink=GREY)
    p.label(720,625,f"下移 {dy} 行  ·  右移 {j} 列",29)
    p.label(1210,625,"均方误差  0.1967" if j==43 else "比较 64 个中心",27,"song")
    return p.finish()


def training_noise(c,t):
    p=Frame().title("给几何起点加噪","监督训练    第 31 步  ·  38 号锚点",3)
    sigma=.25*progress(t,13.75,15.55)
    p.cell(c.a>=.5,262,400,348)
    p.cell(c.a+sigma*c.e_train>=.5,1178,400,348)
    p.label(262,169,"起始图案",32)
    p.label(1178,169,"带噪输入",32)
    p.label(720,305,"x = A + σ ε",50,"italic")
    p.route(((478,400),(962,400)),sigma*4)
    p.label(720,485,f"σ = {sigma:.3f}",42,"italic")
    p.label(720,617,"本次训练取 σ = 0.25，网络读取连续值",29,"song",ink=GREY)
    return p.finish()


def supervised(c,t):
    back=t>=18.65
    title="几何监督传回生成器" if back else "由目标功率和波长约束去噪"
    p=Frame().title(title,"监督训练    第 31 步  ·  38 号匹配分支",5 if back else 4,4 if t>=20 else None)
    p.label(213,183,"输入状态",31)
    p.cell(c.training_input>=.5,213,356,226)
    p.label(213,526,"σ = 0.25",30,"italic",ink=GREY)
    p.route(((352,356),(513,356)),progress(t,16.,16.87))
    p.network(356,progress(t,16.66,18.1) if t<20.3 else 0,progress(t,20.3,21.5),False)
    if t>=20.28:
        p.label(720,183,"250 次更新得到 M1",28)
    p.matrix(c.supervised_target,435,574,130,c.supervised_target.max(),progress(t,16.,16.6))
    p.label(435,670,"49 项功率与波长",25,"song",ink=GREY)
    p.route(((509,574),(598,574),(598,470)),progress(t,16.55,17.3))
    p.route(((927,356),(1052,356)),progress(t,17.83,18.65))
    p.label(1213,180,"监督损失",31)
    for i,key in enumerate(("图案重建","高度重建","几何分类")):
        y=260+82*i
        p.label(1065,y,key,27,"song","lm")
        p.line((1065,y+28),(1361,y+28),ink=90,width=1.)
        amount=progress(t,18.13+.20*i,18.72+.20*i)
        if amount>0:
            p.label(1361,y,f"{c.losses[i]:.5f}",29,"roman","rm")
            p.rect(1065,y+24,296*amount*c.losses[i]/c.losses[3],7,WHITE)
    if t>=19.09:
        p.label(1213,514,f"合计  {c.losses[3]:.5f}",30)
    p.route(((1213,551),(1213,618),(765,618),(765,470)),progress(t,19.11,20.52),True)
    p.label(992,582,"反馈一   监督梯度",28,ink=WHITE if back else GREY)
    return p.finish()


def rollout(c,t):
    testing=t>=25.5
    label="比较候选与目标的透射功率" if testing else "从同一锚点独立采样四次"
    p=Frame().title(label,"从 M1 继续训练    首轮  ·  38 号锚点",7 if testing else 6)
    p.label(174,180,"训练目标",28)
    p.matrix(c.goal,174,363,191,c.peak_group)
    p.label(174,541,"λ = 0.800 μm",28,"roman",ink=GREY)
    p.line((319,164),(319,636),width=1.1,ink=102)
    for j in range(4):
        x=461+263*j
        p.label(x,180,f"轨迹 {j+1}",30)
        if not testing:
            phase=int(t>=23.3)+int(t>=24.34)
            begin=(22.27,23.30,24.34)[phase]
            first=c.a>=.5 if phase==0 else c.paths[phase-1,j]
            reveal(p,first,c.paths[phase,j],x,367,214,progress(t,begin,begin+.86))
            if t>=begin+.86:
                p.label(x,534,f"h = {c.rl_h[phase,j]:.4f} μm",25,"roman",ink=GREY)
        else:
            f=progress(t,25.5,25.98)
            p.cell(c.paths[2,j],x,367-97*f,214-112*f)
            if t>=25.98:
                p.matrix(c.sim[j],x,453,191,c.peak_group,progress(t,26.+.15*j,27.25+.15*j))
            if t>27.36+.15*j:
                p.label(x,594,f"E = {c.errors[j]:.4f}",29,"roman")
    if testing:
        p.label(848,665,"RCWA 复核 256 个结构，圆面积表示透射功率",26,"song",ink=GREY)
    else:
        p.label(848,631,("初始加噪","第一次更新","第二次更新")[phase]+"    ·    64 组，每组 4 条",29)
    return p.finish()


def rewards(c,t):
    p=Frame().title("电磁奖励参与参数更新","强化学习    首轮  ·  冻结条件输入层",8,4 if t>=32.4 else None)
    p.label(223,184,"同组轨迹",31)
    p.label(199,242,"误差",25,"song",ink=GREY)
    p.label(345,242,"权重",25,"song",ink=GREY)
    for i in range(4):
        y=305+i*76
        p.label(63,y,i+1,26,"bold")
        p.cell(c.paths[2,i],111,y,48,False)
        p.label(207,y,f"{c.errors[i]:.4f}",27,"roman")
        if t>=29.9+.24*i:
            if c.adv[i]>0:
                p.rect(288,y-24,114,48,WHITE)
            p.label(345,y,f"{c.adv[i]:.3f}",29,"bold",ink=0 if c.adv[i]>0 else GREY)
    p.network(356,0,progress(t,32.20,33.30),True)
    if t>=32.12:
        p.label(720,183,"五轮更新得到 M2",28)
    p.label(1192,218,"本轮辅助监督",32)
    for j,name in enumerate(("图案重建","高度重建","几何分类")):
        p.label(1046,302+73*j,name,27,"song","lm")
        p.label(1335,302+73*j,f"{c.auxiliary[j]:.5f}",30,"roman","rm")
    p.route(((224,569),(224,636),(693,636)),progress(t,30.88,31.76),True)
    p.route(((1192,506),(1192,636),(747,636)),progress(t,30.88,31.76),True)
    p.disc(720,636,25,WHITE,outline=0 if t>=31.76 else 2)
    for a,b in (((706,636),(734,636)),((720,622),(720,650))):
        p.line(a,b,ink=BG if t>=31.76 else WHITE,width=3)
    p.label(472,590,"策略梯度",28)
    p.label(970,590,"0.1 倍监督梯度",28)
    p.route(((720,611),(720,469)),progress(t,31.83,32.56),True)
    p.label(757,535,"反馈二",27,anchor="lm")
    return p.finish()


def inference(c,t):
    step=int(t>=37.4)+int(t>=39.14)
    p=Frame().title(("初始化带噪状态","第一次去噪","第二次去噪")[step],
                    "固定 M2 参数    目标 0  ·  38 号分支",3 if step==0 else 4)
    p.label(187,206,"目标透射功率",31)
    p.matrix(c.target,187,391,241,c.peak,1.,c.order)
    p.label(187,567,"λ = 0.800 μm",29,"roman")
    if step==0:
        p.label(187,624,"去噪时使用",25,"song",ink=GREY)
        p.label(570,174,"38 号锚点",31)
        sigma=.5*progress(t,35.63,37.06)
        values=c.a+sigma*c.e
        p.label(570,336,"A + σ ε",41,"italic")
        p.label(570,422,f"σ = {sigma:.3f}",36,"italic")
        p.cell(values>=.5,1078,385,392)
        flips=np.count_nonzero((values>=.5)!=(c.a>=.5))
        p.label(1078,638,f"相对起点翻转 {flips:,} 个像素",27,"song")
        p.label(570,534,"固定噪声，改变幅度",25,"song",ink=GREY)
    else:
        p.route(((315,390),(402,390)),progress(t,37.40 if step==1 else 39.14,37.91 if step==1 else 39.65))
        p.label(570,174,"条件去噪",31)
        p.label(570,245,"SongUNet",36,"bold")
        a,b=c.binary[step-1],c.binary[step]
        begin=37.42 if step==1 else 39.16
        part=progress(t,begin,begin+1.23)
        reveal(p,a,b,1078,385,392,part)
        p.label(570,339,f"σ = {(.50,.25)[step-1]:.2f}",37,"italic")
        p.label(570,438,"输入与估计取均值" if step==1 else "直接输出结构估计",27)
        p.label(570,536,"网络传递连续状态",25,"song",ink=GREY)
        if part==1:
            p.label(1078,638,f"h = {c.h[step]:.6f} μm",30,"roman")
        else:
            n=round(part*64)
            p.label(1078,638,f"扫描线左侧已显示 {np.count_nonzero(a[:,:n]!=b[:,:n]):,} 处变化",26,"song")
    p.route(((721,390),(844,390)),progress(t,(35.8,37.45,39.19)[step],(37.,38.55,40.3)[step]))
    return p.finish()


def ranking(c,t):
    p=Frame().title("正向网络初筛与电磁复核","固定 M2 参数    开发目标 0",6 if t<42.18 else 9)
    p.label(231,175,"64 个候选",31)
    p.label(710,175,"13 个入围结构",31)
    p.label(1198,175,"最低仿真误差",31)
    n=round(13*progress(t,41.72,43.02))
    reveal_count=round(64*progress(t,41.,41.85))
    for j in range(64):
        x=68+46*(j%8)
        y=243+46*(j//8)
        if j in c.keep[:n]:
            p.rect(x-22,y-22,44,44,ink=WHITE,stroke=3.)
        if j<reveal_count and not (n==13 and j not in c.keep):
            p.cell(c.masks[j],x,y,36,False)
        else:
            p.disc(x,y,2.,128)
    p.label(231,638,"每个锚点生成一个结构",25,"song",ink=GREY)
    p.route(((429,405),(497,405)),progress(t,41.74,42.22))
    for j,slot in enumerate(c.keep):
        row,col=divmod(j,5)
        x=552+81*col+(81 if row==2 else 0)
        y=263+119*row
        if j<n:
            p.cell(c.masks[slot],x,y,64,False)
            p.label(x,y+56,f"#{slot}",23,"roman")
            if slot==c.winner and t>=43.13:
                p.rect(x-38,y-38,76,76,ink=WHITE,stroke=3.)
        else:
            p.rect(x-32,y-32,64,64,ink=96,stroke=1.)
    p.label(710,638,"按预测误差从小到大排列",25,"song",ink=GREY)
    p.route(((940,405),(1016,405)),progress(t,43.0,43.42))
    if t<43.43:
        p.label(1198,362,"RCWA",42,"bold")
        p.label(1198,428,"复核入围候选",26,"song")
    else:
        p.label(1198,614,f"38 号    E = {c.measured[c.winner]:.3%}",29)
        p.label(1198,659,"高于 10% 达标阈值",24,"song",ink=GREY)
    if t>=43.9:
        move=progress(t,44.7,45.72)
        dim=progress(t,44.55,45.07)
        p.im=p.im.point(lambda v:round(v*(1-dim)+BG*dim))
        p.pen=ImageDraw.Draw(p.im)
        p.cell(c.masks[c.winner],1198-478*move,390+15*move,305+127*move,False)
        if t>=45.07:
            ink=round(BG+(WHITE-BG)*progress(t,45.07,45.4))
            p.label(720,118,"38 号周期单元",36,ink=ink)
            p.label(720,691,f"P = 2.86 μm       h = {c.height[c.winner]:.6f} μm",32,"roman",ink=ink)
    return p.finish()


def screen_geometry(c,index):
    # 与正对观察屏的 Blender 机位相同。屏面原点是零级，行号向下增加。
    row,col=divmod(index,7)
    u=(col-3)*c.wave/2.86
    v=(row-3)*c.wave/2.86
    z=np.sqrt(1-u*u-v*v)
    k=W*46/(36*543)
    return (W/2+45*k*u/z,HEIGHT/2+k*(45*v/z-12))


def ambient(image):
    hot=cv2.subtract(image,212)
    low=cv2.resize(hot,(480,270),interpolation=cv2.INTER_AREA)
    glow=cv2.GaussianBlur(low,(0,0),3.6)
    return cv2.addWeighted(image,1.,cv2.resize(glow,SIZE),.68,0.)


def opening(c,t,target,returning=False):
    p=Frame()
    p.im.paste(0,(0,0,W*S,HEIGHT*S))
    p.label(51,134,"给定目标光斑" if not returning else "回到目标光斑",45,anchor="lm")
    p.label(51,204,"开发目标 0",29,"song","lm")
    p.line((51,251),(324,251),ink=184)
    p.label(51,312,"λ = 800 nm",37,"roman","lm")
    p.label(51,372,"TE 偏振  ·  法向入射",27,"song","lm")
    p.label(1239,139,"目标透射功率",31)
    cut=1. if returning else progress(t,.15,2.27)
    marked=c.order if returning or t>=3.45 else int(c.target.argmax())
    p.matrix(c.target,1239,335,260,c.peak,cut,marked if cut==1 else -1)
    p.label(1239,518,"49 项功率  +  波长",26,"song")
    if returning:
        p.label(1239,581,"M2 推理",32)
    elif cut==1:
        m,n=divmod(marked,7)
        detail=f"({m-3}, {n-3})    {c.target[marked]:.2%}".replace("-","−")
        p.label(1239,568,detail,30,"roman")
    base=target.copy()
    if cut==1.:
        x,y=screen_geometry(c,marked)
        d=25+8*(1-progress(t,3.45,3.9)) if marked==c.order and not returning else 26
        p.rect(x-d,y-d,2*d,2*d,ink=WHITE,stroke=2.)
    overlay=p.finish()
    return cv2.max(base,overlay)


def print_mask(c,plate,t):
    # 二值图案与俯视时中央单元的顶面投影使用同一个 576 × 576 像素区间。
    template=ranking(c,45.99)
    x,y,w=672,252,576
    cleared=switch(template,np.full_like(template,BG),progress(t,46.,46.24))
    dark=switch(cleared,plate,progress(t,46.14,46.87))
    cut=round(w*progress(t,46.15,46.98))
    dark[y:y+w,x+cut:x+w]=template[y:y+w,x+cut:x+w]
    if 0<cut<w:
        cv2.line(dark,(x+cut,y-10),(x+cut,y+w+10),255,3)
    return dark


@lru_cache(maxsize=8)
def caption(name):
    p=Frame()
    p.im.paste(0,(0,0,W*S,HEIGHT*S))
    title,subtitle={
        "bridge":("38 号二氧化硅超表面","周期 2.86 μm  ·  高度 1.0105 μm"),
        "bench":("近红外分光","800 nm  ·  TE 偏振  ·  三维示意"),
        "mount":("法向入射","从基底侧照明"),
        "split":("透射方向","标出功率最高的五个级次"),
        "orders":("仿真光斑","37 个传播级次"),
    }[name]
    p.label(49,63,title,38,anchor="lm")
    p.label(49,112,subtitle,25,"title","lm",ink=245)
    w=428 if name=="orders" else 938
    x,y=np.meshgrid(np.arange(w)/w,np.arange(312)/312.)
    shade=.82*(1.-(np.maximum(x-.55,0)/.45)**2)**2*(1.-y*y)**2
    text=p.finish()[:312,:w].astype(float)
    return text,shade+(1-shade)*(text/255.)


def optics(photo,shot,opacity):
    out=ambient(photo)
    text,shade=caption(shot)
    zone=out[:text.shape[0],:text.shape[1]]
    zone[:]=np.clip(zone*(1.-opacity*shade)+opacity*text,0,255).astype("u1")
    return out


def comparison(c,target,actual,t):
    p=Frame()
    p.label(52,61,"同一观察面上的光斑对照",42,anchor="lm")
    p.label(1388,64,"开发目标 0    800 nm  ·  TE 偏振",26,"song","rm",GREY)
    p.line((52,116),(1388,116),ink=120)
    p.label(720,193,"38 号结构",32)
    p.cell(c.masks[c.winner],720,390,244)
    p.label(720,585,"周期 2.86 μm",26,"song",ink=GREY)
    p.label(720,631,"高度 1.0105 μm",26,"song",ink=GREY)
    p.route(((485,389),(565,389)),progress(t,68.47,69.46))
    p.route(((875,389),(955,389)),progress(t,69.38,70.14))
    xmark,ymark=screen_geometry(c,c.order)
    for center,name,image,power in ((265,"目标光斑",target,c.target[c.order]),
                                    (1175,"仿真光斑",actual,c.power[c.winner,c.order])):
        p.label(center,174,name,31)
        # 按同一机位裁出观察屏，两个视窗使用相同的几何缩放和光强标尺。
        patch=image[67:903,542:1378]
        p.paste(Image.fromarray(cv2.resize(patch,(400*S,400*S),interpolation=cv2.INTER_AREA)),
                center-200,215)
        p.rect(center-200,215,400,400,ink=138,stroke=1.5)
        if t>=69.44:
            x=center+(xmark*SIZE[0]/W-960)*400/836
            y=415+(ymark*SIZE[0]/W-485)*400/836
            d=16+8*(1-progress(t,69.44,70.16))
            p.rect(x-d,y-d,d*2,d*2,ink=WHITE,stroke=2.)
            p.label(center,659,f"(2, −2)     {power:.2%}",31,"roman")
    p.line((52,707),(1388,707),ink=120)
    p.label(52,755,"49 个级次按同一目标复核",27,"song","lm",GREY)
    p.label(1388,755,f"相对 L1 误差   {c.measured[c.winner]:.3%}     ·     达标阈值   10%",28,anchor="rm")
    return p.finish()


def footage(path):
    raw=ff.read_frames(str(path),pix_fmt="gray",bits_per_pixel=8,input_params=["-threads","2"])
    info=next(raw)
    if info["size"]!=SIZE or info["fps"]!=FPS:
        raise ValueError((path.name,info["size"],info["fps"]))
    for pixels in raw:
        yield np.frombuffer(pixels,"u1").reshape(SIZE[::-1])


def drawings(c,target):
    scenes=((0,5.5,opening),(5.5,9.5,clusters),(9.5,13.5,pairing),(13.5,16,training_noise),
            (16,22,supervised),(22,29.5,rollout),(29.5,33.5,rewards),
            (33.5,35.5,opening),(35.5,41,inference),(41,46,ranking))
    last=None
    for start,end,draw in scenes:
        old=last
        for n in range(round(start*FPS),round(end*FPS)):
            t=n/FPS
            if draw is opening:
                pic=opening(c,t,target,returning=start>0)
            else:
                pic=draw(c,t)
            if old is not None and t-start<.24:
                pic=switch(old,pic,progress(t,start-.04,start+.24))
            yield pic
            last=pic


def sequence(c,shots,out):
    with Image.open(shots/"target.png") as front:
        assert front.mode=="L" and front.size==SIZE
        target=ambient(np.asarray(front))
    yield from drawings(c,target)
    # 单元顶面与二值图案在画面中的位置完全重合。保持机位一秒，随后再转动相机。
    bridge=footage(shots/"bridge.mp4")
    first=next(bridge)
    plate=ambient(first)
    for n in range(FPS):
        yield print_mask(c,plate,46+n/FPS)
    yield plate
    count=1
    for n,pixels in enumerate(bridge,1):
        yield optics(pixels,"bridge",progress(n,3,14))
        count+=1
    assert count==72
    # 依次沿用同一候选的微结构、光源、样片、主透射方向和屏面读出。
    # 微结构镜头第 0 帧与上一镜头的末帧相同，从第 1 帧接续。
    for shot,start,stop in (("relief",1,73),("bench",0,96),("mount",12,84),
                            ("split",12,84),("orders",0,120)):
        count=0
        for i,pixels in enumerate(footage(shots/f"{shot}.mp4")):
            if i<start:
                continue
            if i>=stop:
                break
            fade=min(1.,(i-start+1)/8.,(stop-1-i)/9.)
            if shot=="relief":
                fade=min(1.,(stop-1-i)/9.)
            last=optics(pixels,"bridge" if shot=="relief" else shot,fade)
            count+=1
            yield last
        assert count==stop-start
    # 对照图和收尾帧共用开场目标，保证重新循环时图案不跳变。
    poster=comparison(c,target,last,71.)
    Image.fromarray(poster).save(out/"design.png",optimize=True)
    cover=opening(c,0,target)
    for n in range(6*FPS):
        t=68+n/FPS
        view=comparison(c,target,last,t) if t<70.2 else poster
        if t<68.48:
            view=switch(last,view,progress(t,68,68.48))
        if t>=73.14:
            view=switch(view,cover,progress(t,73.14,73.91))
        yield view


def encoder(out,kind):
    rate={"mp4":FPS,"gif":8}[kind]
    args=[ff.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo","-pix_fmt","gray",
          "-s","1920x1080","-r",str(rate),"-i","pipe:0"]
    if kind=="gif":
        values=np.rint(255*np.linspace(0,1,64)**1.25).astype("u1")
        palette=Image.fromarray(np.repeat(values,4).reshape(16,16)).convert("RGB")
        palette.save(out/"palette.png")
        graph=(f"[0:v]scale={FALLBACK[0]}:{FALLBACK[1]}:flags=lanczos[small];"
               "[small][1:v]paletteuse=dither=none:diff_mode=rectangle[loop]")
        args+=["-i",str(out/"palette.png"),"-filter_complex_threads","2","-filter_complex",graph,
               "-map","[loop]","-an","-gifflags","+transdiff+offsetting","-loop","0","-final_delay","12",
               "-map_metadata","-1",str(out/"design.gif")]
    else:
        args+=["-an","-c:v","libx264","-threads","4","-preset","slow","-crf","16",
               "-pix_fmt","yuv420p","-movflags","+faststart","-map_metadata","-1",str(out/"design.mp4")]
    return subprocess.Popen(args,stdin=subprocess.PIPE)


def encode_web(frames,delays,out,mux):
    # 箭头、文字等局部变化用无损透明图层覆盖。运镜时刷新整帧，保留弱光斑的边缘。
    folder=out/"layers"
    folder.mkdir(exist_ok=True)
    previous=None
    args=[mux]
    for i,(image,ms) in enumerate(zip(frames,delays,strict=True)):
        a=np.asarray(image)
        x=y=0
        sparse=False
        if previous is not None:
            changed=cv2.compare(a,previous,cv2.CMP_NE)
            sparse=cv2.countNonZero(changed)<a.size*.15
        part=folder/f"{i:04d}.webp"
        if sparse:
            x,y,w,h=cv2.boundingRect(changed)
            # WebP 规定帧偏移是偶数像素，扩展边界时保持原有的右下角。
            box=(x-x%2,y-y%2,x+w,y+h)
            x,y=box[:2]
            patch=image.crop(box).convert("RGBA")
            patch.putalpha(Image.fromarray(changed).crop(box))
            patch.save(part,lossless=True,method=4)
        else:
            image.save(part,quality=82,method=4)
        previous=a
        blend="+b" if sparse else "-b"
        args.extend(["-frame",part.name,f"+{ms}+{x}+{y}+0{blend}"])
    subprocess.run([*args,"-loop","0","-o",str(out/"design.webp")],cwd=folder,check=True)


def assemble(shots,out,mux):
    out.mkdir(exist_ok=True,parents=True)
    c=Sequence()
    frames=[]
    delays=[]
    count=0
    with encoder(out,"mp4") as cinema,encoder(out,"gif") as gif:
        for i,pic in enumerate(sequence(c,shots,out)):
            assert pic.shape==SIZE[::-1] and pic.dtype==np.uint8
            cinema.stdin.write(pic.tobytes())
            if i%3==0:
                gif.stdin.write(pic.tobytes())
            if i%2==0:
                # 合并静止画面，时间戳仍取自原始时间轴。
                duration=round((i+2)*1000/FPS)-round(i*1000/FPS)
                small=cv2.resize(pic,ONLINE,interpolation=cv2.INTER_AREA)
                if frames and np.array_equal(previous,small):
                    delays[-1]+=duration
                else:
                    frames.append(Image.fromarray(small))
                    delays.append(duration)
                    previous=small
            count=i+1
            if count%(2*FPS)==0:
                print("Film",count//FPS,"s",flush=True)
        for pipe in (cinema,gif):
            pipe.stdin.close()
            status=pipe.wait()
            if status:
                raise subprocess.CalledProcessError(status,pipe.args)
    assert count==DURATION*FPS and sum(delays)==DURATION*1000
    encode_web(frames,delays,out,mux)
    actual,seconds=ff.count_frames_and_secs(str(out/"design.mp4"))
    assert actual==count and seconds==DURATION
    for ext,dimensions in (("webp",ONLINE),("gif",FALLBACK)):
        with Image.open(out/f"design.{ext}") as movie:
            assert movie.is_animated and movie.info["loop"]==0 and movie.size==dimensions
            total=0
            for i in range(movie.n_frames):
                movie.seek(i)
                movie.load()
                total+=movie.info["duration"]
            assert total==DURATION*1000
            print(ext,movie.n_frames,total,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Target, nine stages, fabrication geometry and simulated diffraction")
    parser.add_argument("--blender",type=Path,help="Generate all seven optical sources before editing")
    parser.add_argument("--webpmux",default="webpmux",help="WebP command-line multiplexer")
    parser.add_argument("--shots",type=Path,default=ROOT/".work"/"optics")
    parser.add_argument("--out",type=Path,default=ROOT/".work"/"story")
    options=parser.parse_args()
    mux=shutil.which(options.webpmux)
    if mux is None:
        raise FileNotFoundError(options.webpmux)
    if options.blender is not None:
        subprocess.run([str(options.blender),"--background","--factory-startup","--disable-autoexec",
                        "--python-exit-code","1","--python",str(HERE.parent/"optics/scene.py"),
                        "--","--out",str(options.shots.resolve()),"--ffmpeg",ff.get_ffmpeg_exe(),
                        "--size","1920","--samples","56","--shots","bench","mount","relief",
                        "split","orders","target","bridge"],check=True)
    assemble(options.shots.resolve(),options.out.resolve(),str(Path(mux).resolve()))
