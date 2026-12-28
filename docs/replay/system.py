import argparse
from functools import lru_cache
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import pymupdf

from render import HERE, ROOT, S, W, Sheet, ease, field, mask
from stages import Records


HEIGHT = 810
SECONDS = 32
FPS = 30
WEB_SIZE = (1280,720)


class Example(Records):
    def __init__(self):
        super().__init__()
        with np.load(HERE.parent/"figures/case.npz",allow_pickle=False) as records:
            self.auxiliary = records["auxiliary"]
            self.supervised_target = records["condition"]
            np.testing.assert_allclose(records["loss"][30],self.losses[3])
        np.testing.assert_allclose(sum(self.auxiliary[:3]),self.auxiliary[3],atol=2.e-7)


# 线段端点与 system.tex 的各条连线一致，方向按数据或梯度传播顺序排列。
FLOWS = {
    "reference": ((182,154),(219,154)),
    "match": ((120,346),(120,269),(310,269),(310,209)),
    "label": ((400,154),(519,154)),
    "anchors": ((208,404),(267,404)),
    "noisy": ((452,404),(519,404)),
    "condition": ((142,655),(344,655),(344,520),(543,520),(543,483)),
    "estimate": ((710,326),(710,209)),
    "candidates": ((768,404),(835,404)),
    "actions": ((866,462),(866,518),(744,518),(744,599)),
    "cells": ((985,462),(985,599)),
    "error": ((836,654),(769,654)),
    "select": ((1020,404),(1081,404)),
    "output": ((1260,404),(1301,404)),
}
GRADIENTS = {
    "supervised": ((564,208),(564,325)),
    "policy": ((590,600),(590,566)),
    "auxiliary": ((376,547),(571,547)),
    "combined": ((590,529),(590,483)),
}
MODULES = {
    1:(32,346,208,462), 2:(220,100,400,208), 3:(268,346,452,462),
    4:(520,326,768,482), 5:(520,100,768,208), 6:(836,346,1020,462),
    7:(836,600,1020,708), 8:(520,600,768,708), 9:(1082,346,1260,462),
}


def typeset(out):
    subprocess.run(["xelatex","-no-shell-escape","-halt-on-error","-interaction=nonstopmode",
                    str(HERE/"system.tex")],cwd=out,check=True,
                   env=dict(os.environ,TEMP=str(out),TMP=str(out)))
    log = (out/"system.log").read_bytes()
    if any(issue in log for issue in (b"Missing character:",b"Overfull",b"LaTeX Font Warning:")):
        raise RuntimeError("Check the fonts and dimensions in system.log")


def drawing(out):
    with pymupdf.open(out/"system.pdf") as doc:
        assert len(doc)==1 and not doc[0].get_images()
        plate = doc[0].get_pixmap(matrix=pymupdf.Matrix(3*S,3*S),
                                  colorspace=pymupdf.csGRAY,alpha=False)
        assert (plate.width,plate.height)==(W*S,HEIGHT*S)
        return Image.frombytes("L",(plate.width,plate.height),plate.samples)


def progress(t,start,end):
    return ease((t-start)/(end-start))


def pulse(t,start,end):
    return start<=t<end


@lru_cache(maxsize=None)
def segments(name):
    points = np.asarray(FLOWS[name],dtype=float)
    lengths = np.linalg.norm(np.diff(points,axis=0),axis=1)
    return points,np.r_[0,np.cumsum(lengths)]


class Diagram(Sheet):
    def __init__(self,base):
        self.im = base.copy()
        self.pen = ImageDraw.Draw(self.im)

    def reverse(self,left,top,right,bottom):
        region = (left*S,top*S,right*S,bottom*S)
        self.im.paste(ImageOps.invert(self.im.crop(region)),region)

    def light(self,index):
        x,y,u,v = MODULES[index]
        self.reverse(x,y,u,y+54)
        self.rect(x,y,u-x,v-y,stroke=3.5)

    def inactive(self,*regions):
        # 未参与当前计算的支路保留原位，用浅墨区分。
        for x,y,u,v in regions:
            bounds = (x*S,y*S,u*S,v*S)
            self.im.paste(self.im.crop(bounds).point(lambda n:110+n*145/255),bounds)

    def data(self,name,fraction):
        if not 0<fraction<1:
            return
        points, stops = segments(name)
        length = stops[-1]
        distance = fraction*length
        edge = np.searchsorted(stops,distance)-1
        direction = (points[edge+1]-points[edge])/(stops[edge+1]-stops[edge])
        tip = points[edge]+direction*(distance-stops[edge])
        self.line(*points[:edge+1],tip,width=3.4)
        self.disc(*tip,10,255)
        self.disc(*tip,7.5)

    def gradient(self,name,fraction):
        if fraction<=0:
            return
        a,b = np.array(GRADIENTS[name],dtype=float)
        length = np.linalg.norm(b-a)
        unit = (b-a)/length
        normal = np.array([-unit[1],unit[0]])
        # 保持虚线的空隙，方向由移动的实心箭头表示。
        for start in np.arange(0,(length-9)*fraction,16.5):
            self.line(a+start*unit,a+min(start+9.6,length-9)*unit,width=4.2)
        tip = a+unit*(13+(length-13)*fraction)
        self.poly([tip,tip-15*unit+8*normal,tip-12*unit,tip-15*unit-8*normal])

    def generator(self,forward,backward):
        self.text(644,398,"SongUNet",29,"bold")
        for i in range(3):
            self.line((553+i*30,430+i*10),(735-i*30,430+i*10),width=1.1)
        for i in range(7):
            level = min(i,6-i)
            x = 554+i*30
            y = 440+level*7
            height = (38,29,21,14)[level]
            if i<6:
                self.line((x,y),(x+30,440+7*min(i+1,5-i)),width=1.5)
            # 正向调用从编码器到解码器。两种参数更新都在这组图元上反向显示。
            active = i+1<=7*forward if backward==0 else 7-i<=7*backward
            self.rect(x-8,y-height/2,16,height,0 if active else 255)
            self.rect(x-8,y-height/2,16,height,stroke=1.7)

    def sample(self,values,x,y,w):
        self.paste(mask(values,w),x,y)
        self.rect(x-2,y-2,w+3.5,w+3.5,stroke=1.3)


def heading(p,t):
    if 1<=t<10.5:
        title, detail = "监督训练", "从参考结构学习几何重建与锚点匹配"
    elif 10.5<=t<22:
        title, detail = "强化学习", "从 M1 继续训练，按组比较电磁响应"
    elif 22<=t<30.8:
        title, detail = "固定参数推理", "用 M2 生成结构，按仿真误差选优"
    else:
        title, detail = "系统架构", "监督训练、强化学习与固定参数推理"
    p.text(32,38,title,34,anchor="lm")
    p.text(32+len(title)*34+38,39,detail,26,"song","lm")


def supervision(p,c,t):
    aux = 10.5<=t<22
    losses = c.auxiliary if aux else c.losses
    p.text(864,114,"首轮强化学习的辅助监督" if aux else "监督训练第 31 步",25,anchor="lm")
    p.text(1408,114,f"总损失  {losses[3]:.5f}",26,"song","rm")
    for j,label in enumerate(("图案重建","高度重建","几何分类")):
        x = 866+191*j
        p.text(x,160,label,24,"song","lm")
        p.text(x,198,f"{losses[j]:.5f}",28,"roman","lm")
        start = (16.35 if aux else 5.12)+.34*j
        amount = progress(t,start,start+.65) if 1<=t<22 else 1
        p.line((x,224),(x+147,224),width=1)
        if amount>0:
            p.rect(x,221,147*amount*losses[j]/losses[3],6)


def group(p,c,t):
    moving = 10.5<=t<22
    if moving and t<14.8:
        title = "38 号锚点的四条轨迹"
    elif moving and t<16.8:
        title = "四个候选的仿真误差"
    else:
        title = "38 号锚点的组内权重"
    p.text(1249,552,title,25)
    for j in range(4):
        x = 1121+j*81
        a = c.paths[-1,j]
        if moving and t<14.8:
            a = c.a>=.5
            for i,start in enumerate((11.1,12.42,13.45)):
                n = round(64*progress(t,start,start+.85))
                a[:,:n] = c.paths[i,j,:,:n]
        p.sample(a,x-31,590,62)
        if moving and t<14.8:
            p.text(x,689,f"{j+1}",26,"bold")
        elif moving and t<16.8:
            p.text(x,689,f"{c.errors[j]:.3f}",25,"roman")
        else:
            active = moving and c.adv[j]>0
            if active:
                p.rect(x-37,668,74,39)
            p.text(x,689,f"{c.adv[j]:.3f}",25,"bold" if active else "roman",ink=255 if active else 0)


def inference(p,c,t):
    p.text(864,114,"开发目标 0　·　38 号分支",25,anchor="lm")
    p.text(1408,114,f"λ = {c.wave:.3f} μm",27,"roman","rm")
    for i,(x,start,label) in enumerate(((901,22.6,"加噪"),(1126,24.4,"第一次更新"),(1351,25.6,"第二次更新"))):
        part = progress(t,start,start+.86)
        if i==0:
            p.sample(c.a+.5*part*c.e>=.5,x-43,153,86)
        elif t>=start:
            n = round(64*part)
            a = c.binary[i-1].copy()
            a[:,:n] = c.binary[i,:,:n]
            p.sample(a,x-43,153,86)
        else:
            p.rect(x-45,151,89.5,89.5,stroke=1.3)
            p.text(x,196,("0.50","0.25")[i-1],25,"italic")
        p.text(x,267,label,23,"song")
        if x<1351:
            p.arrow(x+64,196,x+161)
    p.text(1247,558,"仿真结果",26)
    p.text(1247,613,f"h = {c.height[c.winner]:.6f} μm",29,"roman")
    p.text(1247,661,f"E = {c.measured[c.winner]:.3%}",30,"bold")


def state(p,c,t):
    p.text(120,426,"K = 64",31,"italic")
    p.text(928,426,"每组 4 条" if 10.5<=t<22 else "两步去噪",25,"song")
    p.sample(c.masks[c.winner],1304,352,104)
    if 22<=t<30.8:
        inference(p,c,t)
    else:
        supervision(p,c,t)
        group(p,c,t)
    if 1<=t<10.5:
        field(p,c.supervised_target,34,601,106,c.supervised_target.max(),1.)
        layer = "条件输入层参与更新"
    elif 10.5<=t<22:
        field(p,c.goal,34,601,106,c.goal.max(),1.)
        layer = "条件输入层冻结"
    else:
        field(p,c.target,34,601,106,c.target.max(),1.)
        layer = "50 维电磁条件"
    p.text(185,554,layer,25)


def path(p,t):
    for name,start,end in (
        ("match",1.4,2.68),("reference",2.08,2.68),("label",2.75,3.61),
        ("anchors",3.15,3.62),("noisy",3.82,4.43),("condition",3.18,4.43),
        ("estimate",5.,5.78),("anchors",10.82,11.34),("noisy",11.62,12.22),
        ("condition",10.86,12.22),("candidates",13.98,14.68),("cells",14.7,15.62),
        ("actions",14.7,16.69),("error",15.92,16.69),
        ("anchors",22.12,22.73),("noisy",23.43,24.19),("condition",22.85,24.19),
        ("candidates",26.24,26.94),("select",27.11,27.88),("output",28.53,29.28)):
        p.data(name,progress(t,start,end))
    for index,start,end in (
        (1,1.,2.42),(2,2.42,3.48),(3,3.48,4.33),(4,4.33,5.55),(5,5.55,8.5),
        (4,7.78,10.12),(1,10.5,11.16),(3,11.16,12.17),(4,12.17,14.45),
        (6,14.45,15.39),(7,15.39,16.5),(8,16.5,20.1),(4,19.2,21.7),
        (1,22.,22.62),(3,22.62,24.12),(4,24.12,26.78),(6,26.78,27.68),
        (9,27.68,29.56)):
        if pulse(t,start,end):
            p.light(index)
    if t<1 or t>=30.8:
        p.reverse(404,224,524,269)
        p.reverse(606,490,720,534)
    if 6.45<=t<10.12:
        p.reverse(404,224,524,269)
        p.gradient("supervised",progress(t,6.55,8.04))
    if 17.35<=t<21.7:
        p.reverse(606,490,720,534)
        p.gradient("auxiliary",progress(t,17.35,18.57))
        p.gradient("policy",progress(t,17.85,18.57))
        if t>=18.57:
            p.disc(590,547,18)
            p.line((580,547),(600,547),width=2.8,ink=255)
            p.line((590,537),(590,557),width=2.8,ink=255)
        p.gradient("combined",progress(t,18.81,19.72))
    forward = max(progress(t,a,b) if t<b+.2 else 0 for a,b in (
        (4.3,5.1),(12.2,13.03),(13.24,14.08),(24.13,25.14),(25.38,26.35)))
    backward = max(progress(t,a,b) if t<b+.9 else 0 for a,b in ((8.04,9.05),(19.72,20.76)))
    p.generator(forward,backward)
    if 1<=t<30.8:
        if t>=10.5:
            p.inactive((18,80,813,321),(100,321,142,345))
        if t<22:
            p.inactive((1021,280,1424,508))
        if t<10.5 or t>=22:
            p.inactive((565,484,1074,721),(351,534,565,721))
        if t<10.5:
            p.inactive((771,321,1021,484),(1089,521,1416,719))


CAPTIONS = (
    (0.,  "⑤从上方传回监督梯度，⑧从下方传回合并后的梯度", "两种训练反馈"),
    (1.,  "训练图案去重后聚成 64 簇，每个簇的均值作为一个锚点", "建立锚点库"),
    (2.42,"参考图案循环平移后与锚点配对，得到对齐图案和匹配标签", "周期配对"),
    (3.48,"给全部锚点加噪，目标功率和波长从④进入网络", "条件去噪"),
    (5.17,"匹配分支重建图案与高度，全部 64 个分支参与分类", "计算监督损失"),
    (6.55,"三项损失的梯度从⑤传回④，同时更新条件输入层", "反馈一　几何监督"),
    (9.12,"完成 250 次监督更新，得到生成器 M1", "监督训练结束"),
    (10.5,"从 M1 出发，每个锚点独立采样四次", "组内采样"),
    (12.25,"每条轨迹调用两次生成器，每步都保留连续动作和对数概率", "两步采样"),
    (14.54,"⑥保存动作记录，⑦对 256 个候选逐一仿真", "电磁仿真"),
    (16.5,"⑧在组内比较奖励，正优势轨迹通过动作概率提供策略梯度", "计算策略梯度"),
    (18., "策略梯度与本轮 0.1 倍监督梯度相加，传回④", "反馈二　电磁奖励"),
    (20.16,"条件输入层保持冻结，五轮更新后得到生成器 M2", "强化学习结束"),
    (22., "读取锚点库，按 σ = 0.5 加噪", "固定模型参数"),
    (24.12,"两次去噪共用同一个生成器，第二步接收第一步更新后的状态", "生成候选"),
    (26.72,"每个锚点生成一个候选，⑥直接将 64 个结构交给⑨", "候选初筛"),
    (28., "按预测误差取前 13 名，经 RCWA 复核后选出 38 号结构", "最终筛选"),
    (30.8,"⑤从上方传回监督梯度，⑧从下方传回合并后的梯度", "两种训练反馈"),
)


def frame(base,c,t):
    p = Diagram(base)
    heading(p,t)
    state(p,c,t)
    path(p,t)
    _,message,label = next(item for item in reversed(CAPTIONS) if t>=item[0])
    p.text(32,772,label,29,anchor="lm")
    p.text(1408,772,message,26,"song","rm")
    return p.im


def render(out):
    out.mkdir(exist_ok=True,parents=True)
    typeset(out)
    base,c = drawing(out),Example()
    palette = np.repeat(np.rint(np.linspace(0,255,64)).astype("u1"),4).reshape(16,16)
    Image.fromarray(palette).convert("RGB").save(out/"palette.png")
    graph = ("[0:v]split[full][small];"
             "[full]scale=1920:1080:flags=lanczos,format=yuv420p[hd];"
             f"[small]fps=15,scale={WEB_SIZE[0]}:{WEB_SIZE[1]}:flags=lanczos[web];"
             "[web][1:v]paletteuse=dither=none:diff_mode=rectangle[loop]")
    command = [imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y",
               "-f","rawvideo","-pix_fmt","gray","-s",f"{W*S}x{HEIGHT*S}","-r",str(FPS),
               "-i","pipe:0","-i","palette.png","-filter_complex_threads","2",
               "-filter_complex",graph,"-map","[hd]","-an","-c:v","libx264","-threads","3",
               "-preset","fast","-crf","14","-movflags","+faststart","-map_metadata","-1","system.mp4",
               "-map","[loop]","-an","-gifflags","+transdiff+offsetting",
               "-loop","0","-map_metadata","-1","system.gif"]
    with subprocess.Popen(command,cwd=out,stdin=subprocess.PIPE) as encoder:
        for number in range(SECONDS*FPS):
            encoder.stdin.write(frame(base,c,number/FPS).tobytes())
        encoder.stdin.close()
        code = encoder.wait()
        if code:
            raise subprocess.CalledProcessError(code,command)
    with Image.open(out/"system.gif") as movie:
        assert movie.size==WEB_SIZE and movie.n_frames==15*SECONDS and movie.info["loop"]==0
    print("system.gif and system.mp4",SECONDS,"s")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Render the B2 architecture and its training gradients")
    parser.add_argument("--out",type=Path,default=ROOT/".work"/"replay"/"system")
    args = parser.parse_args()
    render(args.out.resolve())
