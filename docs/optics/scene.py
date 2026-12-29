import argparse
import math
from pathlib import Path
import subprocess
import sys
import time

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FPS = 24
PERIOD = 2.86
IOR = 1.45354694
Z = 114.
DISTANCE = 45.
SIDE = 176.
MM = .01
SHOTS = {"bench":5, "mount":4, "relief":6, "split":4, "orders":5}
STORY_SHOTS = {"target":0, "bridge":3}


class Sample:
    def __init__(self):
        with np.load(ROOT/"results/b2.npz",allow_pickle=False) as data:
            k = int(data["best_slot"][2,0])
            assert k==38 and data["seed"][0]==4242
            self.cell = np.unpackbits(data["bits"][2,0,k]).reshape(64,64).astype(bool)
            self.h = float(data["height"][2,0,k])
            self.wave = float(data["condition"][0,49])
            self.power = data["power"][2,0,k].astype(float).reshape(7,7)
            self.target = data["condition"][0,:49].astype(float).reshape(7,7)
        assert self.cell.sum()==2006 and abs(self.h-1.0105255)<1e-7
        assert abs(self.wave-.8)<1e-6
        # 矩阵第一维沿屏幕向下，第二维从探测器背面看向右。
        m,n = np.meshgrid(np.arange(-3,4),np.arange(-3,4),indexing="ij")
        u,v = n*self.wave/PERIOD,-m*self.wave/PERIOD
        good = (u*u+v*v)<1.
        assert good.sum()==37 and np.all(self.power[~good]==0.)
        normal = np.sqrt(1-u[good]**2-v[good]**2)
        self.offsets = DISTANCE*np.stack((u[good],v[good]),axis=1)/normal[:,None]
        self.indices = np.flatnonzero(good)
        assert np.abs(self.offsets).max()<SIDE/2
        self.p = self.power[good]
        self.relative = self.p/self.p.max()
        self.desired = self.target[good]/self.p.max()


def smooth(t):
    x=min(1.,max(0.,t))
    return x*x*(3-2*x)


def xyz(v):
    return MM*Vector(v)


def rgb(n):
    return (n,n,n,1.)


def surface(name, value, metal=0., rough=.35, texture=0., transmission=0.):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value=rgb(value)
    bsdf.inputs["Metallic"].default_value=metal
    bsdf.inputs["Roughness"].default_value=rough
    bsdf.inputs["Transmission Weight"].default_value=transmission
    bsdf.inputs["IOR"].default_value=IOR
    if texture:
        coord=tree.nodes.new("ShaderNodeTexCoord")
        noise=tree.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value=texture
        noise.inputs["Detail"].default_value=2
        noise.inputs["Roughness"].default_value=.54
        tree.links.new(coord.outputs["Object"],noise.inputs["Vector"])
        bump=tree.nodes.new("ShaderNodeBump")
        bump.inputs["Distance"].default_value=.22/texture
        bump.inputs["Strength"].default_value=.22
        tree.links.new(noise.outputs["Fac"],bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"],bsdf.inputs["Normal"])
    return mat


def luminous(name, intensity):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    tree=mat.node_tree
    node=tree.nodes.new("ShaderNodeEmission")
    node.inputs["Color"].default_value=rgb(1.)
    node.inputs["Strength"].default_value=intensity
    tree.links.new(node.outputs[0],tree.nodes["Material Output"].inputs["Surface"])
    return mat,node.inputs["Strength"]


def link(name,mesh,position,mat):
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    obj.location=xyz(position)
    if mat is not None:
        mesh.materials.append(mat)
    return obj


def geometry(name,verts,faces,position,mat):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(verts,[],faces)
    mesh.update()
    return link(name,mesh,position,mat)


def bevel(obj,width,steps=3):
    if width:
        edge=obj.modifiers.new("Machined edge","BEVEL")
        edge.width=width*MM
        edge.segments=steps
        edge.limit_method='ANGLE'
        edge.harden_normals=True
        obj.modifiers.new("Face normals","WEIGHTED_NORMAL")
    return obj


def block(name,loc,dims,mat,edge=.4):
    bm=bmesh.new()
    bmesh.ops.create_cube(bm,size=1.)
    bm.transform(Matrix.Diagonal((*xyz(dims),1.)))
    mesh=bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return bevel(link(name,mesh,loc,mat),edge)


def orient(obj,axis):
    obj.rotation_mode="QUATERNION"
    obj.rotation_quaternion=Vector((0,0,1)).rotation_difference(Vector(axis).normalized())
    return obj


X=(1,0,0)
Y=(0,1,0)
UP=(0,0,1)


def cylinder(name,loc,radius,length,mat,axis=UP,edge=.15,count=64):
    bm=bmesh.new()
    bmesh.ops.create_cone(bm,cap_ends=True,cap_tris=False,segments=count,
                          radius1=radius*MM,radius2=radius*MM,depth=length*MM)
    mesh=bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for face in mesh.polygons:
        face.use_smooth=len(face.vertices)==4
    obj=link(name,mesh,loc,mat)
    return orient(bevel(obj,edge),axis)


def between(name,p,q,r,mat,edge=0.,count=24):
    a,b=Vector(p),Vector(q)
    return cylinder(name,(a+b)/2,r,(a-b).length,mat,b-a,edge,count)


def lathe(name,loc,profile,mat,axis=UP,count=96,closed=True,teeth=0.):
    verts,faces=[],[]
    for i in range(count):
        t=i*math.tau/count
        for j,(r,z) in enumerate(profile):
            radius=r+(teeth if i%2==0 and j in (2,3) else 0)
            verts.append(xyz((radius*math.cos(t),radius*math.sin(t),z)))
    n=len(profile)
    for i in range(count):
        for j in range(n if closed else n-1):
            p,q=i*n,((i+1)%count)*n
            a=(j+1)%n
            faces.append((p+j,q+j,q+a,p+a))
    obj=geometry(name,verts,faces,loc,mat)
    for face in obj.data.polygons:
        j=face.index%(n if closed else n-1)
        face.use_smooth=not teeth and profile[j][0]==profile[(j+1)%n][0]
    return orient(obj,axis)


def ring(name,loc,inner,outer,depth,mat,axis=X,knurl=0.,edge=.24):
    d=depth/2
    b=min(edge,(outer-inner)*.3,d*.55)
    profile=((inner,-d),(outer-b,-d),(outer,-d+b),(outer,d-b),(outer-b,d),(inner,d))
    return lathe(name,loc,profile,mat,axis,240 if knurl else 96,teeth=knurl)


def light(name,loc,target,power,width,height):
    lamp=bpy.data.lights.new(name,"AREA")
    lamp.energy=power
    lamp.shape='RECTANGLE'
    lamp.size=width*MM
    lamp.size_y=height*MM
    obj=link(name,lamp,loc,None)
    obj.rotation_euler=xyz(Vector(target)-Vector(loc)).to_track_quat('-Z','Y').to_euler()
    return obj


def lettering(content,loc,size,mat,orientation='front'):
    curve=bpy.data.curves.new("Laser etching","FONT")
    curve.body=content
    curve.align_x='CENTER'
    curve.align_y='CENTER'
    curve.size=size*MM
    curve.space_character=1.08
    curve.resolution_u=6
    obj=link("Engraving",curve,loc,mat)
    if orientation=='front':
        obj.rotation_euler=(math.pi/2,0,0)
    elif orientation=='exit':
        obj.rotation_euler=(math.pi/2,0,math.pi/2)
    elif orientation=='entry':
        obj.rotation_euler=(math.pi/2,0,-math.pi/2)
    return obj


def cable(points,radius,mat):
    path=bpy.data.curves.new("Flexible lead","CURVE")
    path.dimensions='3D'
    path.resolution_u=18
    path.bevel_depth=radius*MM
    path.bevel_resolution=4
    spline=path.splines.new("BEZIER")
    spline.bezier_points.add(len(points)-1)
    for point,co in zip(spline.bezier_points,points,strict=True):
        point.co=xyz(co)
        point.handle_left_type=point.handle_right_type='AUTO'
    return link("Lead",path,(0,0,0),mat)


def breadboard(m):
    # 一个 25 mm 孔距的方形面元，内壁和斜切边均有真实几何。
    count=40
    vertices,faces=[],[]
    for i in range(count):
        angle=math.tau*i/count
        x,y=math.cos(angle),math.sin(angle)
        outer=12.5/max(abs(x),abs(y))
        for radius,z in ((2.63,-5),(2.63,-.66),(3.29,0),(outer,0)):
            vertices.append(xyz((radius*x,radius*y,z)))
        j=(i+1)%count
        for k in range(3):
            faces.append((4*i+k,4*i+k+1,4*j+k+1,4*j+k))
    board=geometry("Optical table",vertices,faces,(-650,-400,0),m["plate"])
    board.data.materials.append(m["black"])
    for f in board.data.polygons:
        f.material_index=int(f.index%3==0)
    for vector,count in (((25,0,0),48),((0,25,0),34)):
        modifier=board.modifiers.new("Thread pitch","ARRAY")
        modifier.count=count
        modifier.use_relative_offset=False
        modifier.use_constant_offset=True
        modifier.constant_offset_displace=xyz(vector)
    block("Damped base",(-62.5,12.5,-24),(1200,850,39),m["black"],1.8)


def screw(m,point,axis=UP,r=3.2):
    point=Vector(point)
    v=Vector(axis)
    cylinder("Cap screw",point+v*.48*r,r,r,m["steel"],axis,.15,36)
    cylinder("Hex socket",point+v*.988*r,r*.54,.08,m["void"],axis,.018,6)
    ring("Washer",point+v*.12,r*1.01,r*1.18,.28,m["metal"],axis)


def mount(m,x,y,top,rotate=0):
    block("Post base",(x,y,3.6),(32,72,7.2),m["anodized"],1.2)
    for sign in (-1,1):
        block("Slot",(x,y+sign*24,7.19),(9.4,16,.12),m["void"],.05)
        screw(m,(x,y+sign*25,7.24),r=4.55)
    cylinder("Foot",(x,y,9.6),15,5,m["black"],edge=.5)
    collar=top*.57
    cylinder("Post holder",(x,y,(collar+11)/2),12.5,collar-11,m["anodized"],edge=.65)
    ring("Clamp",(x,y,collar),6.42,12.5,7,m["black"],UP,.23)
    cylinder("Ground post",(x,y,(collar+top)/2),6.35,top-collar,m["steel"],edge=.12)
    for z,r,d in ((14,12.56,.65),(collar-5.1,12.59,.5),(collar+3.6,8,.6)):
        cylinder("Band",(x,y,z),r,d,m["metal"],edge=.12)
    axis=Vector((math.sin(rotate),-math.cos(rotate),0))
    loc=Vector((x,y,collar-11))
    cylinder("Clamp screw",loc+axis*14,3,9,m["steel"],axis)
    ring("Thumb screw",loc+axis*21,1.6,6,8,m["black"],axis,.24)
    cylinder("Thumb face",loc+axis*25,4.3,.3,m["anodized"],axis,.12)


def collimator(m):
    mount(m,-250,0,Z-23,.28)
    block("Source cradle",(-250,0,Z-19.7),(47,32,9),m["anodized"],1)
    cylinder("Laser head",(-250,0,Z),19,78,m["anodized"],X,.65)
    for j in range(12):
        cylinder("Heat sink",(-282+3*j,0,Z),22,1.65,m["black"],X,.27)
    ring("Focusing ring",(-224,0,Z),18.95,20.4,15,m["black"],X,.34)
    for x,r,width,kind in ((-290,19.3,4,"black"),(-241,19.37,1,"metal"),
                           (-212,19.4,2,"steel"),(-207,17.1,8,"black"),
                           (-199,15,11,"anodized"),(-191,14.6,7,"black")):
        ring("Barrel",(x,0,Z),min(10,r*.65),r,width,m[kind])
    for x in (-202,-199,-196):
        ring("Threads",(x,0,Z),14.89,15.35,1,m["black"])
    cylinder("Exit window",(-191,0,Z),9.9,1.8,m["lens"],X,.2)
    cylinder("Ferrule",(-297,0,Z),5,14,m["steel"],X)
    for i in range(6):
        cylinder("Strain relief",(-305-2*i,0,Z),5.6-.19*i,1.9,m["black"],X)
    cable([(-315,0,Z),(-343,2,111),(-361,16,79),(-368,57,10),
           (-400,108,3),(-467,112,3),(-579,85,3)],2.7,m["rubber"])
    lettering("800 nm",(-233,-19.5,Z),3.35,m["mark"])
    mount(m,-100,0,Z-25,-.46)
    block("Rotation mount",(-100,0,Z-24),(14,21,6),m["black"],.6)
    ring("Polarizer mount",(-100,0,Z),15,25,14,m["anodized"])
    ring("Retaining ring",(-108.6,0,Z),13,20,4.6,m["black"],X,.27)
    ring("Aperture",(-91.8,0,Z),13,18.5,4.4,m["black"])
    cylinder("Polarizer",(-100,0,Z),15,1.4,m["lens"],X,.18)
    for j in range(72):
        t=math.tau*j/72
        d=3.12 if j%6==0 else 1.62
        tick=block("Scale",(-107.04,(24-d/2)*math.sin(t),Z+(24-d/2)*math.cos(t)),
                   (.08,.23,d),m["mark"],0.)
        tick.rotation_euler[0]=-t
    ring("Index ring",(-107.15,0,Z),24.35,24.8,.4,m["steel"])
    between("Rotation arm",(-108,-12,Z+14),(-108,-23,Z+29),1.5,m["steel"])
    between("Grip",(-108,-21,Z+26),(-108,-28,Z+35),2.85,m["black"],.26)


def holder(m):
    mount(m,0,0,Z-27,.45)
    # 第一面为基底，面向观察屏的一面为图案面。出光孔位于前表面。
    for sign in (-1,1):
        block("Sample carrier",(-8.2,sign*17.5,Z),(14,19,54),m["anodized"],.92)
        block("Sample carrier",(-8.2,0,Z+sign*17.5),(14,16.2,19),m["anodized"],.65)
    for j in (-1,1):
        for k in (-1,1):
            screw(m,(-1.2,j*20,Z+k*20),X,2.55)
            screw(m,(-15.2,j*20,Z+k*20),(-1,0,0),2.55)
    ring("Retainer",(-1.04,0,Z),9.5,15,.9,m["black"])
    block("Fused silica",(-.48,0,Z),(.96,20,20),m["lens"],.13)
    block("Patterned area",(.013,0,Z),(.024,7.5,7.5),m["frost"],0)
    for y in (-4.04,4.04):
        for z in (-4.04,4.04):
            block("Alignment mark",(.012,y,Z+z-np.sign(z)*.45),(.02,.055,.95),m["mark"],0)
            block("Alignment mark",(.012,y-np.sign(y)*.45,Z+z),(.02,.95,.055),m["mark"],0)
    lettering("B2   /   38",(.035,0,Z-6.4),1.07,m["mark"],"exit")
    for sign in (-1,1):
        block("Spring plate",(-.12,sign*10.7,Z),(.42,4.9,9.4),m["metal"],.15)
        screw(m,(.09,sign*11.25,Z),X,1.22)
    lettering("B2    /    38",(-1.13,0,Z-21.75),2.68,m["mark"],"exit")
    lettering("SiO2",(-1.13,0,Z+21.85),2.78,m["mark"],"exit")
    for y in (-15,15):
        cylinder("Adjuster",(-8,y,Z+30),2.45,8,m["steel"])
        ring("Knurled adjuster",(-8,y,Z+36),.55,5,8,m["black"],UP,.27)
        cylinder("Knob face",(-8,y,Z+40.1),3.6,.3,m["metal"],edge=.1)
    cylinder("Fine screw",(-8,-30,Z),2.65,12,m["steel"],Y)
    ring("Focus wheel",(-8,-38,Z),.8,6.2,11,m["black"],Y,.23)


def sensor_pattern(sample,display_target):
    # 只为显示正入射、空气侧出射的各级次。光斑半径为观察屏的绘图参数。
    size=2048
    screen=np.zeros((size,size),np.float32)
    pos=((sample.offsets/SIDE)+.5)*size-.5
    spread=size/SIDE
    levels=sample.desired if display_target else sample.relative
    for (cx,cy),power in zip(pos,levels,strict=True):
        row=slice(max(0,int(cy)-256),min(size,int(cy)+257))
        col=slice(max(0,int(cx)-256),min(size,int(cx)+257))
        y,x=np.ogrid[row,col]
        r2=((x-cx)**2+(y-cy)**2)/spread**2
        # 保留亮度次序。主斑和外晕共用同一组对数压缩后的功率。
        level=np.log1p(40*power)/np.log(41.)
        screen[row,col]+=level*(np.exp(-r2/.82)+.091*np.exp(-r2/4.6)+.007*np.exp(-r2/27))
    pixels=np.ones((size,size,4),np.float32)
    pixels[:,:,:3]=screen[:,:,None]
    image=bpy.data.images.new("Transmitted orders",width=size,height=size,float_buffer=True)
    image.colorspace_settings.name='Non-Color'
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    return image


def screen(m,sample,levels,display_target):
    for sign in (-1,1):
        block("Screen rail",(DISTANCE+.5,sign*92,Z),(8,8,192),m["black"],.88)
        block("Screen rail",(DISTANCE+.5,0,Z+sign*92),(8,176,8),m["anodized"],.75)
        block("Pedestal",(DISTANCE+5,sign*75,10),(32,20,20),m["black"],1)
        for height in (-91.6,91.6):
            screw(m,(DISTANCE-3.5,sign*92,Z+height),(-1,0,0),1.85)
            screw(m,(DISTANCE+4.5,sign*92,Z+height),X,1.85)
        ring("Connector",(DISTANCE+7,sign*75,10),.6,4.3,10,m["metal"])
    cable([(DISTANCE+15,75,9),(DISTANCE+32,75,9),(DISTANCE+81,119,3.5),
           (DISTANCE+176,128,3.5),(DISTANCE+238,112,3.5)],2.5,m["rubber"])
    for edge in (-1,1):
        for j in range(-8,9):
            wide=3.4 if j%5==0 else 1.8
            block("Screen scale",(DISTANCE+4.55,10*j,Z+edge*(88.5+wide/2)),(.06,.32,wide),m["mark"],0)
            block("Screen scale",(DISTANCE+4.55,edge*(88.5+wide/2),Z+10*j),(.06,wide,.32),m["mark"],0)
    lettering("NIR    /    800 nm",(DISTANCE+4.58,0,Z+94.12),2.4,m["mark"],"exit")
    # 屏面只显示仿真结果，避免工作灯在读出区域形成额外的亮斑。
    mat,drive=luminous("NIR readout",7.)
    tree=mat.node_tree
    texture=tree.nodes.new("ShaderNodeTexImage")
    texture.image=sensor_pattern(sample,display_target)
    texture.interpolation='Linear'
    tree.links.new(texture.outputs["Color"],drive.node.inputs["Color"])
    levels.append((drive,7.))
    u=SIDE*.5
    corners=[xyz((0,y,z)) for y,z in ((-u,-u),(u,-u),(u,u),(-u,u))]
    detector=geometry("IR viewing screen",corners,[(0,1,2,3)],(DISTANCE,0,Z),mat)
    uv=detector.data.uv_layers.new()
    for pixel,coord in zip(uv.data,((0,0),(1,0),(1,1),(0,1)),strict=True):
        pixel.uv=coord


def visible_paths(sample,levels):
    def segment(a,b,r,power):
        mat,control=luminous("Optical path",power)
        levels.append((control,power))
        line=between("IR path guide",a,b,r,mat)
        line.visible_diffuse=False
        line.visible_glossy=False
        line.visible_shadow=False
        line.visible_transmission=False
        line.visible_volume_scatter=False
    for a,b in ((-190.,-101.),(-99.,-.96)):
        segment((a,0,Z),(b,0,Z),.29,5.)
    # 空间中的细线标注最强的五个方向，屏上仍显示全部传播级次。
    for index in np.argsort(-sample.relative,kind="stable")[:5]:
        y,z=sample.offsets[index]
        segment((.03,0,Z),(DISTANCE,y,Z+z),.055,.7+2.6*math.sqrt(sample.relative[index]))
    mat,control=luminous("Incident spot",22.)
    levels.append((control,22.))
    cylinder("Incident spot",(.04,0,Z),.31,.03,mat,X,0)


def build_bench(sample,levels,display_target=False):
    m={
        "anodized":surface("Anodized alloy",.04,.77,.34,520),
        "black":surface("Black oxide",.019,.68,.29,380),
        "steel":surface("Ground steel",.62,.94,.21,510),
        "metal":surface("Aluminium",.44,.87,.30,405),
        "plate":surface("Brushed optical table",.145,.86,.48,720),
        "mark":surface("White engraving",.86,.1,.44),
        "void":surface("Recess",.002,.05,.8),
        "lens":surface("Clear optics",.98,0.,.037,0,.93),
        "frost":surface("Patterned glass",.19,.16,.23,640,.57),
        "rubber":surface("Cable insulation",.022,.04,.56,390)
    }
    breadboard(m)
    collimator(m)
    holder(m)
    screen(m,sample,levels,display_target)
    visible_paths(sample,levels)
    block("Dark wall",(0,431,254),(1460,5,780),m["void"],0)
    block("Side wall",(-666,0,254),(5,890,780),m["void"],0)
    for x in (-478,-304,-192,191,277,330):
        block("Baffle",(x,388,216),(9,10,464),m["black"],.5)
    light("Strip",(-80,88,348),(-85,0,75),225,475,57)
    light("Front fill",(-124,-310,254),(-70,0,98),142,430,178)
    light("Left edge",(-360,164,168),(-73,0,Z),215,50,264)
    light("Rim",(207,77,264),(-30,0,Z),265,86,298)
    light("Sample light",(36,-47,210),(-3,0,Z),7,12,67)
    light("Low reflector",(-16,142,64),(-16,0,120),36,325,13)


def build_relief(sample):
    # 微观镜头以 1 个场景单位表示 1 μm，保持横纵尺寸和高度的比例。
    n=5
    repeated=np.tile(sample.cell,(n,n))
    pitch=PERIOD/64
    span=repeated.shape[0]
    vertices=[]
    faces=[]
    index={}
    def point(i,j,layer):
        key=(i,j,layer)
        if key not in index:
            index[key]=len(vertices)
            vertices.append(((j-span/2)*pitch,(span/2-i)*pitch,layer*sample.h))
        return index[key]
    def side(i,j,k,l):
        faces.append((point(i,j,0),point(k,l,0),point(k,l,1),point(i,j,1)))
    for i in range(span):
        for j in range(span):
            high=int(repeated[i,j])
            faces.append((point(i,j,high),point(i+1,j,high),point(i+1,j+1,high),point(i,j+1,high)))
            if high:
                if i==0 or not repeated[i-1,j]:
                    side(i,j+1,i,j)
                if j==0 or not repeated[i,j-1]:
                    side(i,j,i+1,j)
                if i==span-1 or not repeated[i+1,j]:
                    side(i+1,j,i+1,j+1)
                if j==span-1 or not repeated[i,j+1]:
                    side(i+1,j+1,i,j+1)
    assert int(repeated.sum())==n*n*int(sample.cell.sum())
    mat=surface("Etched silica",.96,0,.137,0,.965)
    # 基底延伸到视场以外。下表面与图案面属于同一块材料。
    span_um=n*PERIOD
    half=span_um/2
    for i in range(4):
        a=i*math.pi/2
        radius=half/math.cos(math.pi/4)
        for angle in (a+math.pi/4,a+3*math.pi/4):
            vertices.extend([(radius*math.cos(angle),radius*math.sin(angle),h) for h in (-1.8,0)])
        j=len(vertices)-4
        faces.append((j,j+2,j+3,j+1))
    faces.append(tuple(len(vertices)-4*i-4 for i in range(4)))
    geometry("Five by five cells",vertices,faces,(0,0,0),mat)
    block("Underlay",(0,0,-229),(2700,2700,3),surface("Dark field",.009,.34,.27),.2)
    light("Narrow softbox",(-130,-282,492),(0,0,0),318,570,32)
    light("Grazing light",(280,215,91),(0,0,60),225,37,510)
    light("Left rim",(-372,238,167),(0,0,30),212,270,88)
    light("Long strip",(-30,468,480),(0,0,80),263,840,52)
    light("Dark-field edge",(74,166,-164),(0,0,50),74,360,30)


def aim(camera,position,at,lens,stop):
    camera.location=xyz(position)
    vector=xyz(at)-camera.location
    camera.rotation_euler=vector.to_track_quat('-Z','Y').to_euler()
    camera.data.lens=lens
    camera.data.dof.focus_distance=vector.length
    camera.data.dof.aperture_fstop=stop


def bridge_view(camera,sample,t):
    # 首帧俯视中央单元，顶面宽度等于全片画幅的 30%。末帧与微结构镜头共用机位。
    f=smooth(t)
    radius=11.
    angle=math.radians(-90+29*f)
    tilt=math.atan2(radius,7.45-.64)*f
    focus=Vector((-.95*f,.18*f,sample.h*(1-f)+.64*f))
    camera.data.lens=60+4*f
    distance=(1-f)*60*PERIOD/(.30*36)+f*math.hypot(radius,7.45-.64)
    ray=Vector((math.sin(tilt)*math.cos(angle),math.sin(tilt)*math.sin(angle),math.cos(tilt)))
    camera.location=focus+distance*ray
    camera.rotation_euler=(tilt,0.,angle+math.pi/2)
    camera.data.dof.focus_distance=distance
    camera.data.dof.aperture_fstop=2.6-1.48*f


def view(camera,shot,t,levels):
    f=t*.42+smooth(t)*.58
    power=1.
    if shot=="bench":
        aim(camera,(-364+150*f,-551+90*f,276-89*f),(-92+32*f,0,98),43+2*f,1.52)
        power=.006+.994*smooth((t-.065)/.20)
    elif shot=="mount":
        aim(camera,(30+11*f,-90+49*f,149-22*f),(4-2*f,0,Z-.7),50+14*f,3.6)
    elif shot=="relief":
        angle=math.radians(-61+47*f)
        radius=1100-502*f
        aiming=(-95+143*f,18-53*f,64)
        aim(camera,(aiming[0]+radius*math.cos(angle),aiming[1]+radius*math.sin(angle),
                    745+235*f),aiming,64+9*f,1.12)
    elif shot=="split":
        aim(camera,(21-12*f,-119+33*f,151-51*f),(21+4*f,0,Z),43+5*f,3.25)
    elif shot=="orders":
        aim(camera,(350+238*f,162*(1-f),198-96*f),(DISTANCE,0,Z-12*f),41+5*f,2.)
    else:
        raise ValueError(shot)
    for strength,peak in levels:
        strength.default_value=power*peak


def project_tracks(directory):
    # 直接复用渲染机位和原始三维坐标。坐标以画面左上角为原点，按宽、高分别归一化。
    bpy.ops.wm.read_factory_settings(use_empty=True)
    stage=bpy.context.scene
    stage.render.resolution_x=1920
    stage.render.resolution_y=1080
    stage.camera=link("Projection",bpy.data.cameras.new("Projection"),(0,0,0),None)
    camera=stage.camera
    sample=Sample()
    half=PERIOD/2
    corners=[Vector((x,y,z)) for z in (sample.h,0.) for x,y in (
        (-half,half),(half,half),(half,-half),(-half,-half))]
    spots=[xyz((DISTANCE,dy,Z+dz)) for dy,dz in sample.offsets]
    axis=[xyz((0,0,Z)),xyz((-100,0,Z)),xyz((-190,0,Z))]
    tracks={"indices":sample.indices}
    for name,points in (("bridge",corners),("relief",corners),("split",spots),
                        ("orders",spots),("bench",axis)):
        count=FPS*(SHOTS | STORY_SHOTS)[name]
        xy=np.empty((count,len(points),2),dtype="f4")
        for j in range(count):
            if name=="bridge":
                bridge_view(camera,sample,j/(count-1))
            else:
                view(camera,name,j/(count-1),[])
            bpy.context.view_layer.update()
            for k,point in enumerate(points):
                u,v,d=world_to_camera_view(stage,camera,point)
                assert d>0
                xy[j,k]=u,1-v
        tracks[name]=xy
    np.testing.assert_allclose(tracks["bridge"][-1],tracks["relief"][0],atol=1.e-5)
    np.testing.assert_allclose(tracks["bridge"][0,:4]*[1920,1080],
                               [[672,252],[1248,252],[1248,828],[672,828]],atol=.01)
    directory.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(directory/"tracks.npz",**tracks)
    print("Camera paths",[(k,v.shape) for k,v in tracks.items()])


def scene_setup(size,samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine='CYCLES'
    prefs=bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type='OPTIX'
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use=device.type=='OPTIX'
    if not any(device.use for device in prefs.devices):
        raise RuntimeError("An enabled OptiX device is required")
    scene.cycles.device='GPU'
    scene.cycles.samples=samples
    scene.cycles.use_adaptive_sampling=True
    scene.cycles.adaptive_threshold=.03
    scene.cycles.use_denoising=True
    scene.cycles.denoiser='OPENIMAGEDENOISE'
    scene.cycles.denoising_use_gpu=True
    scene.cycles.max_bounces=8
    scene.cycles.diffuse_bounces=2
    scene.cycles.glossy_bounces=4
    scene.cycles.transmission_bounces=8
    scene.cycles.caustics_reflective=False
    scene.cycles.caustics_refractive=False
    scene.cycles.sample_clamp_indirect=4.
    scene.render.resolution_x=size
    scene.render.resolution_y=size*9//16
    scene.render.resolution_percentage=100
    scene.render.use_persistent_data=True
    scene.render.fps=FPS
    scene.render.image_settings.file_format='PNG'
    scene.render.image_settings.color_mode='BW'
    scene.render.image_settings.color_depth='8'
    scene.render.image_settings.compression=12
    scene.render.use_stamp=False
    scene.view_settings.view_transform='AgX'
    scene.view_settings.look='AgX - Medium High Contrast'
    world=bpy.data.worlds.new("Studio")
    world.use_nodes=True
    world.node_tree.nodes['Background'].inputs[0].default_value=rgb(.038)
    scene.world=world
    camera=bpy.data.cameras.new("Cinema")
    camera.clip_start=.001
    camera.dof.use_dof=True
    camera.dof.aperture_blades=9
    scene.camera=link("Camera",camera,(0,0,0),None)
    return scene


def shoot(shot,args):
    t0=time.monotonic()
    sample=Sample()
    levels=[]
    scene=scene_setup(args.size,args.samples)
    if shot in ("relief","bridge"):
        build_relief(sample)
    else:
        build_bench(sample,levels,display_target=shot=="target")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    def frame(seconds,file):
        if shot=="bridge":
            bridge_view(scene.camera,sample,seconds)
        else:
            view(scene.camera,"orders" if shot=="target" else shot,seconds,levels)
        scene.render.filepath=str(file)
        bpy.ops.render.render(write_still=True)
    if shot=="target":
        frame(1.,out/"target.png")
        return
    if args.stills:
        for t in args.stills:
            assert 0<=t<=1
            frame(t,out/f"{shot}-{round(t*100):03}.png")
            print("STILL",shot,t,round(time.monotonic()-t0,2),flush=True)
        return
    count=FPS*(SHOTS | STORY_SHOTS)[shot]
    command=[str(args.ffmpeg),"-y","-loglevel","error","-f","image2pipe","-framerate",str(FPS),
             "-vcodec","png","-i","pipe:0","-an","-c:v","libx264","-pix_fmt","yuv420p",
             "-crf","12","-threads","4","-preset","fast","-g",str(FPS),
             "-movflags","+frag_keyframe+empty_moov+default_base_moof",
             "-map_metadata","-1",str(out/f"{shot}.mp4")]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as encoder:
        for i in range(count):
            file=out/f"{shot}.png"
            frame(i/(count-1),file)
            encoder.stdin.write(file.read_bytes())
            if i%12==0 or i==count-1:
                print("RENDER",shot,i+1,count,round(time.monotonic()-t0,2),flush=True)
        encoder.stdin.close()
        status=encoder.wait()
        if status:
            raise subprocess.CalledProcessError(status,command)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/".work"/"optics")
    parser.add_argument("--ffmpeg",default="ffmpeg")
    parser.add_argument("--size",type=int,default=1920)
    parser.add_argument("--samples",type=int,default=32)
    parser.add_argument("--stills",type=float,nargs="+")
    parser.add_argument("--tracks-only",action="store_true",help="Project the existing camera paths without rendering")
    parser.add_argument("--shots",nargs="+",choices=SHOTS | STORY_SHOTS,default=list(SHOTS))
    opts=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    if opts.tracks_only or "bridge" in opts.shots:
        project_tracks(opts.out.resolve())
    if not opts.tracks_only:
        for shot in opts.shots:
            shoot(shot,opts)
