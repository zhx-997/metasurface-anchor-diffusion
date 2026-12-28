import argparse
from functools import lru_cache
import math
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W, H = 1440, 756
S = 2
PERIOD = 2.86
CYCLE = 22
STOPS = (0, 4.4, 9.2, 15.8, CYCLE)
INTRO = 2.35
CHAPTERS = ("锚点加噪", "条件去噪", "候选筛选", "结构复核")
TYPE = {"song": "simsun.ttc", "title": "STZHONGS.TTF", "roman": "times.ttf",
        "bold": "timesbd.ttf", "italic": "timesi.ttf"}


def ease(x):
    x = min(1., max(0., x))
    return x*x*(3-2*x)


def coordinates(points):
    return [(round(S*x), round(S*y)) for x, y in points]


@lru_cache(maxsize=80)
def font(style, size):
    return ImageFont.truetype(TYPE[style], round(S*size))


class Sheet:
    def __init__(self):
        self.im = Image.new("L",(W*S,H*S),255)
        self.pen = ImageDraw.Draw(self.im)

    def text(self, x,y,value,size=28,style="title",anchor="mm",ink=0):
        self.pen.text((round(x*S),round(y*S)),str(value),font=font(style,size),
                      fill=ink,anchor=anchor)

    def line(self, *points, width=1.5,ink=0):
        self.pen.line(coordinates(points),fill=ink,width=round(S*width),joint="curve")

    def rect(self,x,y,w,h,ink=0,stroke=0):
        a,b = coordinates([(x,y),(x+w,y+h)])
        self.pen.rectangle([a,b], fill=None if stroke else ink,
                           outline=ink if stroke else None,width=max(1,round(S*stroke)))

    def poly(self,points,ink=0):
        self.pen.polygon(coordinates(points),fill=ink)

    def disc(self,x,y,r,ink=0,outline=0):
        self.pen.ellipse(coordinates([(x-r,y-r),(x+r,y+r)]),
                         fill=None if outline else ink,outline=ink if outline else None,
                         width=max(1,round(S*outline)))

    def arrow(self, x,y,end):
        self.line((x,y),(end,y),width=1.9)
        self.poly([(end,y),(end-15,y-6.5),(end-11,y),(end-15,y+6.5)])

    def ticks(self,x,y,w,gap=9,length=15):
        for cx,dx in ((x,-1),(x+w,1)):
            for cy,dy in ((y,-1),(y+w,1)):
                self.line((cx+dx*length,cy+dy*gap),(cx+dx*gap,cy+dy*gap),
                          (cx+dx*gap,cy+dy*length),width=2)

    def paste(self, image,x,y):
        self.im.paste(image,(round(x*S),round(y*S)))


def mask(a,w):
    # 每个材料像素按原网格等比例显示，保留独立像素和孔洞。
    return Image.fromarray(np.where(a,0,255).astype("u1")).resize((round(S*w),)*2,Image.Resampling.NEAREST)


class Case:
    def __init__(self):
        with np.load(ROOT/"results/b2.npz",allow_pickle=False) as d:
            self.target = d["condition"][0,:49].astype(float)
            self.wave = float(d["condition"][0,49])
            self.power = d["power"][2,0].astype(float)
            self.prediction = d["predicted_power"][2,0].astype(float)
            self.masks = np.unpackbits(d["bits"][2,0],axis=-1).reshape(64,64,64)
            self.height = d["height"][2,0]
            self.winner = int(d["best_slot"][2,0])
            assert self.winner==38 and int(d["seed"][0])==4242
        with np.load(HERE/"states.npz",allow_pickle=False) as states:
            self.centers = np.unpackbits(states["centers"],axis=-1).reshape(64,64,64)
            self.a, self.e = states["anchor"], states["noise"]
            self.steps, self.h = states["steps"], states["height"]
        np.testing.assert_array_equal(self.steps[0], self.a+.5*self.e)
        np.testing.assert_array_equal(self.steps[-1]>=.5,self.masks[self.winner])
        np.testing.assert_array_equal(self.a>=.5,self.centers[self.winner])
        np.testing.assert_equal(self.h[-1],self.height[self.winner])
        self.estimated = self.error(self.prediction)
        self.measured = self.error(self.power)
        self.keep = np.argsort(self.estimated, kind="stable")[:13]
        self.ranked = self.keep[np.argsort(self.measured[self.keep],kind="stable")]
        assert self.ranked[0]==self.winner
        self.peak = max(self.power[self.winner].max(),self.target.max())
        cell = self.masks[self.winner]
        self.faces = cube_faces(cell)
        self.runs = []
        for y,row in enumerate(cell):
            edges = np.flatnonzero(np.diff(np.pad(row.astype(int),1)))
            self.runs.extend((y,left,right) for left,right in edges.reshape(-1,2))
        assert sum(b-a for y,a,b in self.runs) == cell.sum()

    def error(self, p):
        return np.abs(p-self.target).sum(-1)/self.target.sum()

    @lru_cache(maxsize=2)
    def bank(self, start):
        data = self.centers if start else self.masks
        width, pitch = 43, 53
        result = Image.new("L",(pitch*8*S,)*2,255)
        pen = ImageDraw.Draw(result)
        for i, a in enumerate(data):
            x,y = (i%8)*pitch+5,(i//8)*pitch+5
            result.paste(mask(a,width),(x*S,y*S))
            pen.rectangle(coordinates([(x,y),(x+width,y+width)]),outline=0,width=S)
        return result


def cube_faces(cell):
    # 正交投影。视点在 x、y 均为正的象限，只绘制朝向视点的外壁和顶面。
    faces=[]
    y,x = np.nonzero(cell)
    for i in np.argsort(x+y,kind="stable"):
        u,v = int(x[i]),int(y[i])
        if u==63 or not cell[v,u+1]:
            faces.append((1,[(u+1,v,0),(u+1,v+1,0),(u+1,v+1,1),(u+1,v,1)]))
        if v==63 or not cell[v+1,u]:
            faces.append((2,[(u,v+1,0),(u+1,v+1,0),(u+1,v+1,1),(u,v+1,1)]))
    # 连续墙体仅描外轮廓，避免把相邻材料像素误画成一排独立立柱。
    boundaries = {(kind, *edge[0][:2]) for kind, edge in faces}
    walls = []
    for kind, edge in faces:
        a, b = edge[0][:2], edge[1][:2]
        left = (kind, 2*a[0] - b[0], 2*a[1] - b[1]) not in boundaries
        right = (kind, *b) not in boundaries
        walls.append((kind, edge, left, right))
    return walls


def render_cell(s,case,t):
    # 相机从俯视转向斜视。按同一个比例缩放水平和竖直方向，保持结构纵横比。
    cx,cy = 342,362
    k = case.winner
    tilt = math.radians(89.5 - 57.5*ease((t-.35)/2.45))
    # 首尾帧在同一正交视角短暂停留，之后平滑转向下一侧。
    seam = CYCLE - INTRO - STOPS[-2]
    turn_in = ease((t - .35) / (seam - .47))
    turn_out = ease((t - seam - .12) / (INTRO - .35))
    angle = math.radians(1 + 40*turn_in + 15*turn_out)
    rise=64*float(case.height[k])/PERIOD
    co,si=math.cos(angle),math.sin(angle)
    pitch = min(6.1, 188/(32*(co+si)*math.sin(tilt)+.5*rise*math.cos(tilt)))
    axis_x = pitch*np.array([co,si*math.sin(tilt)])
    axis_y = pitch*np.array([-si,co*math.sin(tilt)])
    axis_z = pitch*np.array([0,-rise*math.cos(tilt)])
    origin=np.array([cx,cy])-32*(axis_x+axis_y)-axis_z/2
    def point(x,y,z=0):
        return origin+x*axis_x+y*axis_y+z*axis_z
    base=[point(0,0),point(64,0),point(64,64),point(0,64)]
    s.line(*base,base[0],width=1.7)
    for q in range(8,64,8):
        s.line(point(q,0),point(q,64),width=.6)
        s.line(point(0,q),point(64,q),width=.6)
    # 竖直基准线和底面轮廓，基底厚度不参与参数化。
    for ix,iy in ((0,0),(64,0),(0,64),(64,64)):
        foot=point(ix,iy)
        for delta in np.arange(0,-axis_z[1]-6,11):
            s.line(foot-(0,delta),foot-(0,delta+5),width=1)
    top=[p+axis_z for p in base]
    grid=np.indices((65,65)).transpose(1,2,0)
    plane=origin + grid[:,:,0,None]*axis_y + grid[:,:,1,None]*axis_x
    coords=np.round(S*np.stack([plane,plane+axis_z])).astype(int)
    for kind,face,left,right in case.faces:
        pts = [tuple(coords[z,y,x]) for x,y,z in face]
        s.pen.polygon(pts,fill=255)
        s.pen.line(pts[:2],0,width=2)
        if left or (kind==2 and face[0][0] % 2 == 0):
            s.pen.line([pts[0],pts[3]],0,width=3 if left else 2)
        if right:
            s.pen.line([pts[1],pts[2]],0,width=3)
    # 所有顶面位于同一平面；投影后使用精确的 64 × 64 网格范围。
    for row, first,last in case.runs:
        poly = [tuple(coords[1,y,x]) for x,y in ((first,row),(last,row),(last,row+1),(first,row+1))]
        s.pen.polygon(poly,fill=0)
        s.pen.line([*poly,poly[0]],0,width=1)
    offset = np.array([-axis_x[1],axis_x[0]])
    offset=offset/np.linalg.norm(offset)*26
    a,b=base[3]+offset,base[2]+offset
    midpoint = (a+b)/2
    margin = axis_x * 21/np.linalg.norm(axis_x)
    s.line(a,midpoint-margin,width=1.5)
    s.line(midpoint+margin,b,width=1.5)
    for p in (a,b):
        s.line(p-offset*.8,p+offset*.21,width=1.2)
    s.text(*midpoint,"P",30,"italic")
    # 高度标注沿周期单元外侧的垂线。
    if -axis_z[1] > 30:
        a,b=base[1]+(25,0),top[1]+(25,0)
        s.line(a,b,width=1.5)
        for p in (a,b):
            s.line(p-(19,0),p+(5,0),width=1.2)
        s.text(a[0]+14,(a[1]+b[1])/2,"h",32,"italic")
    s.text(340,612,f"P = {PERIOD:.2f} μm       h = {case.height[k]:.4f} μm",30,"roman")


def top(s,case,title,sub):
    s.text(43,48,title,40,"title","lm")
    s.text(1397,48,f"MetaGen B2     /     M2     /     λ = {case.wave:.3f} μm",30,"roman","rm")
    s.line((44,91),(1396,91),width=2.3)
    s.line((44,98),(1396,98),width=1)
    s.text(1396,648,sub,23,"song","rm")


def bottom(s,index,t):
    for j, chapter in enumerate(CHAPTERS):
        left = 44 + j*340
        right = left+330
        s.line((left,680),(right,680),width=1.2)
        if j == index:
            s.rect(left,676,(right-left)*min(1,t),7)
        s.text(left+165,718,chapter,26,"title" if j==index else "song")
        if j==index:
            s.disc(left+86,718,4.5)


def field(s, values, x,y,w,peak,cut):
    step=w/7
    for i in range(1,7):
        s.line((x+step*i,y),(x+step*i,y+w),width=.65)
        s.line((x,y+i*step),(x+w,y+i*step),width=.65)
    for n,p in enumerate(values):
        i,j=divmod(n,7)
        if p>0 and j+.5<=cut*7:
            s.disc(x+(j+.5)*step,y+(i+.5)*step,.454*step*math.sqrt(p/peak))
    if 0<cut<1:
        s.line((x+cut*w,y-5),(x+cut*w,y+w+5),width=2.3)
    s.rect(x,y,w,w,stroke=1.7)


def result(case,t):
    s=Sheet()
    k=case.winner
    top(s,case,"周期单元与透射功率","圆面积表示透射功率，两图共用同一比例。")
    fraction=ease((t-.30)/1.45)
    s.line((676,137),(676,624),width=1.1)
    s.text(340,128,f"候选 {k}   ·   二氧化硅",28)
    render_cell(s,case,t)
    for i,arr in enumerate((case.target,case.power[k])):
        x=728+i*363
        if i:
            s.text(x+103,163,"RCWA",31,"bold")
            s.text(x+206,163,"仿真",30)
        else:
            s.text(x+142,163,"目标功率",30)
        field(s,arr,x,208,284,case.peak,fraction if i else 1.)
    s.line((728,526),(1375,526),width=1)
    s.text(728,577,"相对",27,"title","lm")
    s.text(791,577,"L1",30,"roman","lm")
    s.text(835,577,"误差",27,"title","lm")
    if fraction>=1:
        s.text(933,576,f"{case.measured[k]:.3%}",52,"bold","lm")
        s.text(1303,560,"达标" if case.measured[k]<=.1 else "未达标",27)
        s.text(1303,597,"阈值 10%",23,"song")
    else:
        s.text(1042,577,"逐级次比对",26,"song")
        s.text(1303,577,"阈值 10%",23,"song")
    s.line((1207,544),(1207,613),width=1.2)
    return s


def tile(s, array, x, y, w, part=1.0):
    s.rect(x,y,w,w,stroke=1.2)
    count = round(part*64)
    if count:
        display = mask(array,w)
        visible = round(count*w*S/64)
        s.paste(display.crop((0,0,visible,round(w*S))),x,y)
    s.rect(x,y,w,w,stroke=1.4)
    if 0<count<64:
        pos=x+count*w/64
        s.line((pos,y-8),(pos,y+w+8),width=3.5)
        s.poly([(pos-6,y-15),(pos+6,y-15),(pos,y-7)])
    s.ticks(x,y,w,6,17)


def noise(case,t):
    s=Sheet()
    top(s,case,"几何锚点与前向加噪","固定同一份噪声，仅改变强度。中间图案按 0.5 阈值显示。")
    s.paste(case.bank(True),41,159)
    s.text(253,615,"64 个几何锚点",28)
    k=case.winner
    x,y=41+53*(k%8),159+53*(k//8)
    s.rect(x,y,53,53,stroke=4.0)
    s.arrow(x+53,y,536)
    s.text(497,345,f"#{k}",25,"bold")
    s.text(717,151,"初始图案",29)
    tile(s,case.centers[k],557,206,320)
    s.text(717,578,"A",38,"italic")
    s.text(739,592,str(k),24,"roman")
    val=round(500*ease((t-.55)/2.8))/1000
    s.arrow(905,368,1030)
    s.text(967,335,"+ σ ε",35,"italic")
    s.text(1215,151,"带噪状态",29)
    tile(s,case.a+val*case.e>=.5,1055,206,320)
    s.text(1215,577,f"σ = {val:.3f}",33,"roman")
    s.line((1055,610),(1375,610),width=1.2)
    s.rect(1055,607,640*val,6)
    return s


def denoise(case,t):
    s=Sheet()
    top(s,case,"两步条件去噪","38 号分支。下方数值为不低于 0.5 的像素数与总像素数。")
    for i,(cx,stage) in enumerate(zip((234,720,1206),("初始带噪状态","第一次更新","第二次更新"))):
        a = case.steps[i]>=.5
        start=(0,.94,2.62)[i]
        visible = 1. if i==0 else ease((t-start)/.81)
        s.text(cx,155,stage,30)
        tile(s,a,cx-168,201,336,visible)
        if visible>=1.:
            s.text(cx,585,f"{np.count_nonzero(a):,}  /  4,096",31,"roman")
        if i:
            s.arrow(cx-296,369,cx-190)
            advance = ease((t-start+.46)/.46)
            if 0<advance<1:
                s.disc(cx-296+100*advance,369,6)
            s.text(cx-243,326,"SongUNet",26,"bold")
            s.text(cx-243,403,"σ = 0.5" if i==1 else "σ = 0.25",25,"roman")
    return s


def rank(case,t):
    s=Sheet()
    top(s,case,"候选排序与电磁复核","两列按误差升序排列，连线表示同一候选的排名变化。")
    s.paste(case.bank(False),41,160)
    s.text(253,132,"候选结构",27)
    s.line((506,124),(506,612),width=1.2)
    s.text(652,136,"正向网络预测",28)
    s.text(1178,136,"RCWA",29,"bold")
    s.text(1271,136,"仿真",28)
    s.line((546,162),(779,162),width=1.2)
    s.line((1099,162),(1345,162),width=1.2)
    n = int(64*ease((t-.32)/1.95))
    selected=set(case.keep.tolist())
    for j in range(n):
        x,y = 41+53*(j%8),160+53*(j//8)
        if j in selected:
            s.rect(x,y,53,53,stroke=3)
        else:
            s.rect(x+3,y+3,47,47,255)
            s.disc(x+26,y+26,2)
    if 0<n<64:
        s.rect(41+53*(n%8),160+53*(n//8),53,53,stroke=3)
    if n<64:
        s.text(253,615,"按预测误差筛选",25)
    else:
        s.text(253,615,"13 个候选入围",27)
    # 按候选编号连接排序前后的位置，不在两套误差之间插值。
    for r,k in enumerate(case.keep):
        show = ease((t-.58-.14*r)/.33)
        if show==0:
            continue
        y=187+34*r
        weight="bold" if k==case.winner else "roman"
        x=554-15*(1-show)
        s.paste(mask(case.masks[k],23),x,y-12)
        s.text(x+42,y,f"#{k:02d}",25,weight,"lm")
        s.text(770,y,f"{case.estimated[k]:.2%}",25,weight,"rm")
        rank_after=int(np.flatnonzero(case.ranked==k)[0])
        end_y=187+34*rank_after
        fraction = ease((t-2.78-.105*r)/1.04)
        if fraction<=0:
            continue
        coords=[(793+292*u,y+(end_y-y)*ease((u-.08)/.84)) for u in np.linspace(0.,fraction,44)]
        s.line(*coords,width=3.5 if k==case.winner else 1.35)
        s.disc(793,y,3.25)
        s.disc(*coords[-1],3.25)
        if fraction==1.:
            s.text(1108,end_y,f"#{k:02d}",25,weight,"lm")
            s.text(1335,end_y,f"{case.measured[k]:.2%}",25,weight,"rm")
    if t>=4.4:
        span=242*ease((t-4.4)/.46)
        s.line((1099,204),(1099+span,204),width=3.2)
        s.disc(1099+span,204,3.5)
    return s


def scene(case, index, t):
    page=(noise,denoise,rank,result)[index](case,t)
    bottom(page,index,t/(STOPS[index+1]-STOPS[index]))
    return page.im


def frame(case,t):
    # 循环接点位于结构展示段中，封面与末帧使用连续的观察角。
    now=(t-INTRO)%CYCLE
    index=next(i for i in range(4) if now<STOPS[i+1])
    local=now-STOPS[index]
    picture=scene(case,index,local)
    # 章节切换时保持时间轴和页眉稳定。两个实验阶段的数据不叠加。
    distance = min(local, STOPS[index+1]-now)
    if distance<.22:
        region = (0, S*103, S*W, S*668)
        amount = 0.84*(1-ease(distance/.22))
        lut = [round(level + (255-level)*amount) for level in range(256)]
        picture.paste(picture.crop(region).point(lut),region)
    return picture


def render(destination):
    case = Case()
    destination.mkdir(exist_ok=True, parents=True)
    fps = 30
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # 同一帧序列同时编码无声高清视频和灰度 GIF，避免二次有损压缩。
    palette = np.repeat(np.rint(np.linspace(0,255,64)).astype("u1"),4).reshape(16,16)
    Image.fromarray(palette).convert("RGB").save(destination/"palette.png")
    graph = (
        "[0:v]split[full][small];"
        "[full]scale=1920:1008:flags=lanczos,pad=1920:1080:0:36:white,format=yuv420p[hd];"
        "[small]fps=15,scale=1120:588:flags=lanczos[web];"
        "[web][1:v]paletteuse=dither=none:diff_mode=rectangle[loop]"
    )
    command = [ffmpeg,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","gray",
               "-s",f"{S*W}x{S*H}","-r",str(fps),"-i","pipe:0","-i","palette.png",
               "-filter_complex_threads","2","-filter_complex",graph,
               "-map","[hd]","-an","-c:v","libx264","-threads","3","-preset","fast",
               "-crf","14","-movflags","+faststart","-map_metadata","-1","b2.mp4",
               "-map","[loop]","-an","-gifflags","+transdiff+offsetting",
               "-loop","0","-map_metadata","-1","b2.gif"]
    with subprocess.Popen(command,cwd=destination,stdin=subprocess.PIPE) as encoder:
        for number in range(CYCLE*fps):
            encoder.stdin.write(frame(case,number/fps).tobytes())
            if number%90==0:
                print(f"{number}/{CYCLE*fps}",flush=True)
        encoder.stdin.close()
        status = encoder.wait()
        if status:
            raise subprocess.CalledProcessError(status,command)
    with Image.open(destination/"b2.gif") as animation:
        assert animation.size==(1120,588) and animation.info["loop"]==0
        assert animation.n_frames==15*CYCLE
    print("M2, target 0, selected slot",case.winner,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Render the B2 inference replay")
    parser.add_argument("--out",type=Path,default=ROOT/".work"/"replay")
    args = parser.parse_args()
    render(args.out.resolve())
