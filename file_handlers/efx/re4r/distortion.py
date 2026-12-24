"""Read one immutable scene snapshot, then distort it using original RE4R particle geometry."""
from pathlib import Path
import ctypes as C,math,functools,json
import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage,QImageReader
from . import re4_ribbon as ribbon
root=Path(__file__).resolve().parents[3]
@functools.cache
def backend():
    f=C.CDLL(str(root/'build/re4r/re4_distort12.dll')).distort
    p,i=C.c_void_p,C.c_int
    f.restype=i
    f.argtypes=[p,p,i,i,p,i,i,p,i,p,i,p,p]
    return f

def read_scene(path,crop=None):
    reader=QImageReader(str(path))
    reader.setAutoTransform(True)
    sz=reader.size()
    if not sz.isValid() or sz.width()*sz.height()>36000000:raise ValueError('背景图片尺寸无效')
    img=reader.read()
    if img.isNull():raise ValueError(reader.errorString())
    if crop:
        l,t,w,h=crop
        img=img.copy(round(l*img.width()),round(t*img.height()),round(w*img.width()),round(h*img.height()))
    return img
@functools.lru_cache(1)
def default_scene():
    try:
        opt=json.loads((root/'workbench/scene.json').read_text(encoding='utf-8-sig'))
        return read_scene(opt['path'],opt.get('crop'))
    except (OSError,ValueError,KeyError,TypeError):return QImage()

def background(p,img,w,h):
    sw,sh=img.width(),img.height()
    ratio=min(sw/w,sh/h)
    p.drawImage(QRectF(0,0,w,h),img,QRectF((sw-w*ratio)/2,(sh-h*ratio)/2,w*ratio,h*ratio))

def settings(layer):
    d=layer['items']['Distortion']
    s=np.array([d['distortionType'],d['influence'],d['specularPower'],d['specularIntensity'],
        *(d['specularColor.'+k]/255 for k in 'rgba'),d['fadeScreenEdge'],layer['bb'].get('textureRepeatFlag',0)],np.float32)
    if s[0] not in (0,1,2) or not np.isfinite(s).all():raise ValueError('扭曲类型或参数无效')
    backend()
    return s

quad=np.array([0,1,2,3],np.uint16)
def billboard(row,project):
    x,y,q,_=project(*row[1:4])
    cr,sr=math.cos(row[6]),math.sin(row[6])
    left,top,right,bottom=row[12:16]
    if left>right:left,right=right,left
    if top>bottom:top,bottom=bottom,top
    sx=row[4]*q*.5*(-1 if row[12]>row[14] else 1)
    sy=row[5]*q*.5*(-1 if row[13]>row[15] else 1)
    return np.array([(x+dx*cr+dy*sr,y+dy*cr-dx*sr,q,u,v,*row[7:10],row[10]*row[11]/255)
             for dx,u in ((-sx,left),(sx,right)) for dy,v in ((-sy,top),(sy,bottom))],np.float32)

def apply(scene,img,frame,project,angles):
    sim=scene.sim
    jobs=[]
    for row in sim.frames[frame]:
        i=int(row[0])
        if i in scene.distortions and scene.visible(i) and row[10]*row[11] and row[4]*row[5]:
            mapped=(lambda x,y,z:scene.screen_position(img.width(),img.height(),x,y,z)) if i in scene.flat else project
            jobs.append((i,billboard(row,mapped),quad,1))
    if scene.ribbons or scene.polygons:
        for i,(data,ix,num) in sim.strips[frame].items():
            if i in scene.distortions and scene.visible(i):
                jobs.append((i,ribbon.project_strip(data,project,*angles),ix,num))
    if not jobs:return img,0
    out=img.copy()
    a=np.frombuffer(img.constBits(),np.uint8)
    b=np.frombuffer(out.bits(),np.uint8)
    count=0
    for i,vs,ix,n in sorted(jobs,key=lambda job:job[0]):
        if not np.isfinite(vs).all():continue
        tex=scene.rgba[scene.layer[i][0]]
        cfg=scene.distortions[i]
        pixels=backend()(b.ctypes.data,a.ctypes.data,img.width(),img.height(),tex.ctypes.data,tex.shape[1],tex.shape[0],
                    vs.ctypes.data,len(vs),ix.ctypes.data,len(ix),cfg.ctypes.data,
                    scene.depth.ctypes.data if getattr(scene,"depth",None) is not None and i not in scene.flat else None)
        if pixels<0:raise ValueError('扭曲采样尺寸或索引无效')
        scene.refracted+=pixels
        count+=n
    return out,count
