"""Hardware preview for the three tested RE4 GPU item types. REasy owns the life clock."""
import ctypes as C
import functools
import threading
from pathlib import Path
import numpy as np
from PySide6.QtGui import QImage,QPainter
from PySide6.QtCore import QRectF
from .models import Model

KINDS=('TypeGpuBillboard','TypeGpuRibbonFollow','TypeGpuMesh','TypeGpuRibbonLength','TypeGpuPolygon')
PREFIX=('blendTypeParameter.','blendTypeParams.','','blendTypeParams.','blendTypeParams.')
lock=threading.RLock()
@functools.cache
def backend():
    dll=C.CDLL(str(Path(__file__).resolve().parents[3]/'build/re4r/re4_gpu12.dll'))
    P,I=C.c_void_p,C.c_int
    dll.gpu_adapter.restype=dll.gpu_error.restype=C.c_char_p
    dll.gpu_init.argtypes=[C.c_char_p]
    dll.gpu_start.argtypes=[I,I,P,I,I]
    dll.gpu_layer.argtypes=[P,P,I,I,P,I,I,P,I,I,P,I,P,I]
    dll.gpu_finish.argtypes=[P]
    if not dll.gpu_init(Path(__file__).with_name('particles.hlsl').read_bytes()):
        raise ValueError(dll.gpu_error().decode(errors='replace'))
    return dll

def capture(g,births,index,frame):
    if g is None or not hasattr(g,'alive'):return None
    if index not in births:births[index]=np.zeros(len(g.alive),np.int32)
    start=births[index]
    start[g.born]=frame
    ids=np.flatnonzero(g.alive)
    if not len(ids):return None
    if len(ids)>65536:raise ValueError('单层 GPU 超过 65536 个活动粒子')
    life=g.life
    stages=life.stage[ids]
    rate=life.left[ids].astype(np.float32)/np.maximum(1,life.length[ids])
    alpha=np.where(stages==1,1-rate,np.where(stages==6,rate,1.))
    data=np.zeros((len(ids),4),np.uint16)
    data[:,0]=g.serials[ids]
    data[:,1]=frame-start[ids]
    data[:,2]=np.rint(np.clip(alpha,0,1)*65535)
    seq=getattr(g,'sequence',None)
    if hasattr(seq,'pattern'):data[:,3]=np.minimum(seq.pattern[ids],65535)
    return data

def pair(f,key,default=0.):
    return f.get(key,(default,0.))
def xyz(obj,key,default=0.):
    return [obj.get(key+'.'+axis,default) for axis in 'xyz']

class Layer:
    def __init__(self,sim,i,l,decode):
        self.kind=kind=KINDS.index(l['kind'])
        self.owners=sim.gpu_owners
        self.number=i
        items=l['items']
        b=l['bb']
        t=items.get('Transform3D',{})
        q=items.get('EmitterShape3D',{})
        v=items.get('Velocity3D',{})
        sc=items.get('ScaleAnim',{})
        mod=items.get('Transform3DModifier',{})
        pre=PREFIX[kind]
        self.add=int(b.get(pre+'blendType',0) in (1,2))
        self.model=None
        self.cfg=a=np.zeros((288,4),np.float32)
        a[2,1:3]=kind,((sim.sample_id+1)*977+i*227)%65536
        a[3,:3]=t.get('localPosition',(0,0,0))
        a[4,:3]=t.get('localRotation',(0,0,0))
        a[5,:3]=t.get('localScale',(1,1,1))
        a[6]=*[q.get('range'+j+'.s',0) for j in 'XYZ'],q.get('shapeType',0)
        a[7,:3]=[q.get('range'+j+'.r',0) for j in 'XYZ']
        a[7,:3]-=a[6,:3]
        if q.get('useExtension') and a[6,3]==2:
            a[3,3],a[5,3]=q.get('cylinderScale.s',1),q.get('cylinderScale.r',0)
        else:a[3,3]=1
        a[8]=*[pair(v,'directionVector'+j)[0] for j in 'XYZ'],v.get('velocityType',0)
        a[9]=*[pair(v,'directionVector'+j)[1] for j in 'XYZ'],pair(v,'gravityRate')[1]
        a[4,3]=pair(v,'speedCoef',1)[1]
        a[10]=*pair(v,'speed'),pair(v,'speedCoef',1)[0],pair(v,'gravityRate')[0]
        a[11]=*pair(b,'sizeScalar',1),*pair(sc,'sizeScalarAdd')
        for j,axis in enumerate('XYZ'):
            a[12,j],a[13,j]=pair(b,f'size[{j}]' if kind==2 else 'size'+axis,1.)
            if kind==2:a[14,j],a[15,j]=pair(b,f'rotation[{j}]')
            a[23,j]=pair(mod,'rotate'+axis)[0]
        a[12,3]=pair(sc,'sizeScalarCoef',1)[0]
        if kind==3:
            a[12,:2]=pair(b,'width',1)[0],pair(b,'length',1)[0]
            a[13,:2]=pair(b,'width',1)[1],pair(b,'length',1)[1]
        if kind==4:
            for j,dim in enumerate(('width','height')):
                a[12,j],a[13,j]=pair(b,dim,1.)
            for j in range(3):a[14,j],a[15,j]=pair(b,f'rotation[{j}]')
        if kind==0:a[14,0],a[15,0]=pair(b,'rotation')
        for j,name in enumerate(('color','colorRange')):
            a[16+j]=[b.get(pre+name+'.'+k,255)/255. for k in 'rgba']
        if not b.get(pre+'enableColorRange'):a[17]=a[16]
        plane=items.get('PlaneCollider',{})
        a[18]=b.get(pre+'colorRate',1),b.get(pre+'alphaRate',0),pair(plane,'bounceRate')[0],pair(plane,'bounceNum')[1]
        a[25,3]=plane.get('position',(0.,0.,0.))[1]
        vf=items.get('VectorFieldParameter',{})
        if vf:
            freq,strength,_=vf.get('parameter',(0,0,0))
            a[19]=freq,vf.get('gain',0),vf.get('blend',0),strength*vf.get('blend',1)*pair(vf,'coefficient',1)[0]
        a[20]=*pair(b,'stretchDistance'),b.get('segmentNum',0),0
        a[22,:3]=xyz(q,'localRotation')
        region=items.get('VanishArea3D')
        if region:
            a[24]=*xyz(region,'areaPosition'),1
            a[25,:3]=xyz(region,'areaScale')
        a[21]=1,0,1,0
        if kind==2:
            self.model=Model(sim.assets,b,decode)
            self.tex,self.normal=self.model.alb,self.model.nrm
            a[21,2]=len(self.model.parts)
            if not 1<=len(self.model.parts)<=64:raise ValueError('GPU Mesh 分组数量超出预览范围')
            self.info=self.model.info()
        else:
            if kind==1:
                steps=b.get('segmentNum',0)
                if not (1<=steps<=5 and b.get('controlPointNum')==steps+1):
                    raise ValueError('GPU Ribbon 的段数或控制点数量超出范围')
            u=sim.assets.uv(l['path'])
            if not u or not u.sequences or len(u.textures)!=1:raise ValueError('GPU 图集缺失或非单图集')
            seq=items['UVSequence']
            frames=u.sequences[int(pair(seq,'sequenceNo')[0])].patterns
            if not frames:raise ValueError('GPU 图集为空')
            if len(frames)>256:raise ValueError('单序列超过 256 格')
            a[21,0]=len(frames)
            for j,cell in enumerate(frames):a[26+j]=cell.left,cell.top,cell.right,cell.bottom
            self.path=u.textures[0].path
            self.tex=sim.assets.models.texture(self.path,decode)
            self.normal=np.zeros((1,1,4),np.uint8)
            self.info=f'图集 {len(frames)} 格\n'+l['path']+'\n'+u.textures[0].path
        if not np.isfinite(a).all():raise ValueError('GPU 参数无效')
        with lock:self.adapter=backend().gpu_adapter().decode()
    def prepare(self,scene,w,h,packed,scale,frame):
        cfg=self.cfg.copy()
        if getattr(scene,'world_view',False) and scene.sim.ground_y is not None and cfg[18,3]>0:
            cfg[25,3]=scene.sim.ground_y
        owner=self.owners.get((self.number,frame))
        if owner is not None:
            matrix=np.asarray(owner,np.float32).reshape(4,4)
            cfg[282:286]=matrix
        cfg[286]=scene.pivot_x,scene.pivot_z,getattr(scene,"roll",0),(-1 if getattr(scene,"reverse",False) else 1)*(scale if getattr(scene,"depth",None) is not None else .25)
        cfg[0]=w,h,scene.dx*scale,scene.dy*scale
        cfg[1]=scene.yaw,scene.pitch,scene.center,scene.span
        cfg[2,0]=scene.zoom
        cfg[2,3]=len(packed)
        cfg[21,3]=2 if scene.points else int(not scene.materials)
        states=np.zeros((len(packed),4),np.float32)
        states[:,:3]=packed[:,:3]
        if packed.shape[1]>3:states[:,3]=packed[:,3]%int(cfg[21,0])
        states[:,2]/=65535
        return cfg,states
    def draw(self,g,scene,w,h,packed,scale,frame):
        cfg,states=self.prepare(scene,w,h,packed,scale,frame)
        tex,nrm=self.tex,self.normal
        def issue(v=None,ix=None):
            if not g.gpu_layer(cfg.ctypes.data,states.ctypes.data,len(states),self.add,
                    tex.ctypes.data,tex.shape[1],tex.shape[0],nrm.ctypes.data,nrm.shape[1],nrm.shape[0],
                    v.ctypes.data if v is not None else None,len(v) if v is not None else 0,
                    ix.ctypes.data if ix is not None else None,len(ix) if ix is not None else 0):
                raise ValueError(g.gpu_error().decode(errors='replace') or 'GPU 绘制失败')
        if self.model:
            for j,group in enumerate(self.model.parts):
                cfg[21,1]=j
                for v,ix,_ in group:issue(v,ix)
        else:issue()

def visible(scene,frame):
    if not scene.show_gpu or not scene.gpu_layers or scene.focus is not None:return {}
    batches=scene.sim.gpu_frames[max(0,min(int(frame),scene.last))]
    return {i:b for i,b in batches.items() if i in scene.gpu_layers and scene.visible(i)
            and (scene.show_mesh or scene.gpu_layers[i].kind!=2)
            and (scene.ribbons or scene.gpu_layers[i].kind not in (1,3))}

def overlay(scene,p,w,h,frame):
    submitted=scene.fx_drawn|getattr(scene,'mesh_submitted',set())
    batches={i:b for i,b in visible(scene,frame).items() if i not in submitted}
    native=sum(len(b) for i,b in visible(scene,frame).items() if i in submitted)
    if not batches or w*h<=0:return native
    with lock:
        g=backend()
        for add in (0,1):
            ids=sorted((i for i in batches if scene.gpu_layers[i].add==add),key=lambda i:-scene.gpu_layers[i].kind)
            if not ids:continue
            scale=2 if add and w*h<2500000 else 1
            W,H=w*scale,h*scale
            depth=getattr(scene,'depth',None)
            if not g.gpu_start(W,H,depth.ctypes.data if depth is not None else None,w,h):raise ValueError(g.gpu_error().decode(errors='replace') or 'GPU 视口超出范围')
            for i in ids:scene.gpu_layers[i].draw(g,scene,W,H,batches[i],scale,frame)
            rgba=np.empty((H,W,4),np.uint8)
            if not g.gpu_finish(rgba.ctypes.data):raise ValueError(g.gpu_error().decode(errors='replace'))
            img=QImage(rgba.data,W,H,4*W,QImage.Format_ARGB32_Premultiplied)
            p.save()
            if add:p.setCompositionMode(QPainter.CompositionMode_Plus)
            p.drawImage(QRectF(0,0,w,h),img)
            p.restore()
    return native+sum(map(len,batches.values()))
