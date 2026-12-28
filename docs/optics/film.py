import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT=Path(__file__).resolve().parents[2]
WIDTH,HEIGHT,FPS=1920,1080,24
WEB=(1056,594)
PREVIEW=(736,414)
# 镜头名、总帧数、首页节选的起点和长度，单位均为原片帧。
CUTS=(
    ("bench",120,27,48),
    ("mount",96,46,36),
    ("relief",144,39,48),
    ("split",96,32,36),
    ("orders",120,72,48),
)
LABELS={
    "bench":("近红外分光", "800 nm  ·  TE 偏振  ·  光路示意"),
    "mount":("38 号候选结构", "二氧化硅超表面  ·  法向入射"),
    "relief":("周期单元放大", "周期 2.86 μm  ·  高度 1.0105 μm"),
    "split":("透射方向", "标出功率最高的五个级次"),
    "orders":("屏上光斑", "37 个传播级次"),
}
cv2.setNumThreads(2)


@lru_cache(maxsize=5)
def title(shot):
    # 保留单独的标题层，底图和观察屏上的出射方向由 Blender 相机直接渲染。
    w,h=(465 if shot=="orders" else 1040),348
    x,y=np.meshgrid(np.arange(w)/w,np.arange(h)/h)
    dx=np.maximum(0,x-.55)/.45
    opacity=.78*(1-dx**2)**2*(1-y*y)**2
    layer=Image.fromarray(np.round(255*opacity).astype("u1"))
    ink=Image.new("L",layer.size)
    pen=ImageDraw.Draw(ink)
    left=66
    if shot=="relief":
        with np.load(ROOT/"results/b2.npz",allow_pickle=False) as data:
            binary=np.unpackbits(data["bits"][2,0,38]).reshape(64,64)
        actual=Image.fromarray((255*(1-binary)).astype("u1")).resize((128,128),Image.Resampling.NEAREST)
        ink.paste(actual,(left,48))
        ImageDraw.Draw(layer).rectangle((left,48,left+127,175),fill=255)
        pen.rectangle((left-2,46,left+129,177),outline=255,width=2)
        left+=166
    name,details=LABELS[shot]
    pen.text((left,83),name,font=ImageFont.truetype("STZHONGS.TTF",49),anchor="lm",fill=255)
    pen.text((left,149),details,font=ImageFont.truetype("STZHONGS.TTF",32),anchor="lm",fill=252)
    signal=np.asarray(ink,dtype=np.float32)
    alpha=np.asarray(layer,dtype=np.float32)/255.
    alpha+=(1-alpha)*(signal/255.)
    return alpha,signal


def finish(scene,shot,fade=1.):
    # 微弱的高光扩散用于显示细小光路，保留观察屏的原始峰位。
    hot=cv2.subtract(scene,212)
    small=cv2.resize(hot,(WIDTH//4,HEIGHT//4),interpolation=cv2.INTER_AREA)
    glow=cv2.GaussianBlur(small,(0,0),3.6)
    bloom=cv2.resize(glow,(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR)
    frame=cv2.addWeighted(scene,1.,bloom,.68,0.)
    alpha,signal=title(shot)
    region=frame[:alpha.shape[0],:alpha.shape[1]]
    region[:]=np.clip(region*(1.-fade*alpha)+signal*fade,0,255).astype("u1")
    return frame


def read(path):
    stream=ff.read_frames(str(path),pix_fmt="gray",bits_per_pixel=8,
                          input_params=["-threads","2"])
    meta=next(stream)
    if meta["size"]!=(WIDTH,HEIGHT) or meta["fps"]!=FPS:
        raise ValueError(meta["size"],meta["fps"])
    for data in stream:
        yield np.frombuffer(data,"u1").reshape(HEIGHT,WIDTH)


def encoder(out,kind):
    exe=ff.get_ffmpeg_exe()
    params=[exe,"-loglevel","error","-y","-f","rawvideo","-pix_fmt","gray",
            "-s",f"{WIDTH}x{HEIGHT}","-r",str(FPS if kind=="mp4" else FPS//2),"-i","pipe:0"]
    if kind=="gif":
        levels=np.rint(255*np.linspace(0,1,64)**1.32).astype("u1")
        Image.fromarray(np.repeat(levels,4).reshape(16,16)).convert("RGB").save(out/"palette.png")
        graph=(f"[0:v]scale={PREVIEW[0]}:{PREVIEW[1]}:flags=lanczos[web];"
               "[web][1:v]paletteuse=dither=none:diff_mode=rectangle[gif]")
        params+=["-i",str(out/"palette.png"),"-filter_complex_threads","2","-filter_complex",graph,
                 "-map","[gif]","-an","-gifflags","+offsetting+transdiff","-loop","0",
                 "-map_metadata","-1",str(out/"bench.gif")]
    elif kind=="mp4":
        params+=["-an","-c:v","libx264","-threads","4","-crf","16","-preset","slow","-pix_fmt","yuv420p",
                 "-movflags","+faststart","-map_metadata","-1",str(out/"bench.mp4")]
    else:
        raise ValueError(kind)
    return subprocess.Popen(params,stdin=subprocess.PIPE)


def web_animation(frames,out):
    # 先在单通道图上缩放，再独立编码各帧。用相邻时间戳之差分配整毫秒时长。
    times=[round(i*2000/FPS) for i in range(len(frames)+1)]
    durations=[b-a for a,b in zip(times,times[1:])]
    frames[0].save(out/"bench.webp",save_all=True,append_images=frames[1:],loop=0,
                   duration=durations,quality=81,method=5,kmin=0,kmax=1)


def assemble(directory,out):
    out.mkdir(exist_ok=True,parents=True)
    online_frames=[]
    with encoder(out,"mp4") as movie, encoder(out,"gif") as gif:
        for shot,expected,start,length in CUTS:
            count=0
            for i,pixels in enumerate(read(directory/(shot+".mp4"))):
                opacity=min(1.,(i+1)/9,(expected-i)/8)
                finished=finish(pixels,shot,opacity)
                movie.stdin.write(finished.tobytes())
                if i%2==0:
                    reduced=cv2.resize(finished,WEB,interpolation=cv2.INTER_AREA)
                    online_frames.append(Image.fromarray(reduced))
                if start<=i<start+length and (i-start)%2==0:
                    still=finish(pixels,shot) if opacity<1 else finished
                    gif.stdin.write(still.tobytes())
                if shot=="bench" and i==start+6:
                    Image.fromarray(finished).save(out/"bench.png",optimize=True)
                count+=1
            if count!=expected:
                raise ValueError((shot,count,expected))
            print(shot,count,flush=True)
        for target in (movie,gif):
            target.stdin.close()
            status=target.wait()
            if status:
                raise subprocess.CalledProcessError(status,target.args)
    web_animation(online_frames,out)
    with Image.open(out/"bench.gif") as preview:
        assert preview.size==PREVIEW and preview.info["loop"]==0
        assert preview.n_frames==sum(row[3] for row in CUTS)//2
    frames,seconds=ff.count_frames_and_secs(str(out/"bench.mp4"))
    assert frames==sum(row[1] for row in CUTS) and seconds==frames/FPS
    with Image.open(out/"bench.webp") as online:
        assert online.size==WEB and online.n_frames==frames//2 and online.info["loop"]==0
    print("Film",seconds,"s",frames,"frames")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Compose the monochrome optical demonstration")
    parser.add_argument("--blender",type=Path,help="Render the five source shots with Blender before encoding")
    parser.add_argument("--shots",type=Path,default=ROOT/".work"/"optics")
    parser.add_argument("--out",type=Path,default=ROOT/".work"/"optics"/"web")
    args=parser.parse_args()
    if args.blender is not None:
        subprocess.run([str(args.blender),"--background","--factory-startup","--disable-autoexec",
                        "--python-exit-code","1","--python",str(Path(__file__).with_name("scene.py")),
                        "--","--out",str(args.shots.resolve()),"--ffmpeg",ff.get_ffmpeg_exe(),
                        "--size",str(WIDTH),"--samples","56"],check=True)
    assemble(args.shots.resolve(),args.out.resolve())
