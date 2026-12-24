"""Read the strip vertex stream from the upstream simulator, expand width in view space."""
import ctypes as C
from pathlib import Path
import math
import numpy as np
from PySide6.QtGui import QImage, QPainter, QColor, QPen
from PySide6.QtCore import QPointF
from file_handlers.efx.motion.words import passes
from file_handlers.efx.motion.draws import _strips

POLYS=('TypePolygon','TypePolygonTrail')
KINDS=('TypeRibbonFollow','TypeRibbonLength','TypeRibbonChain','TypeRibbonFixEnd','TypeStrainRibbon','TypeRibbonTrail',*POLYS)
def prefix(kind):
    if kind=='TypePolygon':return 'belndTypeParams.'
    return 'blendTypeParams.' if kind in KINDS else 'blendParam.'

# fastparticles.cpp::put_vertex
VERT=np.dtype(dict(names=['slot','pos','color','uv','width','oct'],
                   formats=['<u4','3<f4','4u1','2<f2','<f2','2<f2'],
                   offsets=[0,4,16,20,28,44],itemsize=48))
def append_strip(old,new):
    if old is None:return new
    v,ix,n=old
    w,j,m=new
    if len(v)+len(w)>=65535:raise ValueError('合并条带超出索引范围')
    return np.vstack((v,w)),np.concatenate((ix,np.array([65535],np.uint16),np.where(j==65535,j,j+len(v)).astype(np.uint16))),n+m
def swing(frame):
    """Preview-only rigid transform in metres. A stationary tail allows history to expire."""
    t=max(0,min(1,frame/16))
    a=(t*t*(3-2*t)-.5)*2.57
    x,y=math.sin(a),math.cos(a)
    tilt=.33
    c,s=math.cos(tilt),math.sin(tilt)
    return (c*y,-x,-s*y,0, c*x,y,-s*x,0, s,0,c,0, .66*c*x,.66*y-.40,-.66*s*x,1)

def polygon(e):
    # Read the engine's placed quaternion from the first light sample of each
    # oriented instance, without requesting shader or lighting resources.
    slots=[j for j,p in enumerate(e.particles) if p.alive]
    if not slots:return
    args=(0,0,1.,1.,1.,0,0,0.,0.,0,0.,0.,0.,0.)
    inst,lights=e.motion.engine.billboards(slots,[e.particles[j].alpha for j in slots],8,args)
    if not inst:return
    a=np.frombuffer(inst,'<u4').reshape(-1,7)
    n=len(a)
    if n*4>=65535:raise ValueError('面片超出索引范围')
    lit=np.frombuffer(lights,'<f4').reshape(n,20)
    center=a[:,1:4].view('<f4')
    x,y,z,w=lit[:,8:12].T
    U=np.stack((1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)),1)*lit[:,4:5]
    V=np.stack((2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)),1)*lit[:,5:6]
    vs=np.zeros((n,4,13),np.float32)
    vs[:,:,:3]=np.stack((center-U+V,center-U-V,center+U+V,center+U-V),axis=1)
    vs[:,:,9:]=np.frombuffer(inst,np.uint8).reshape(n,28)[:,None,16:20]
    rect=e.sequence.tail(a[:,0].tolist(),False)[0] if e.sequence else np.tile([0.,0.,1.,1.],(n,1))
    vs[:,:,7]=rect[:,[0,0,2,2]]
    vs[:,:,8]=rect[:,[1,3,1,3]]
    indices=np.full((n,5),65535,np.uint16)
    indices[:,:4]=np.arange(4*n,dtype=np.uint16).reshape(-1,4)
    if np.isfinite(vs).all():return vs.reshape(-1,13),indices.ravel(),n

def geometry(e,rule,quad,kind,capture=None):
    if kind=='TypePolygon':return polygon(e)
    m=e.motion
    opts=rule['ribbons']
    flags=sum(passes(test,{},m.words)<<bit for bit,test in opts['flags']) | (int(bool(quad))<<4)
    steps=[m.keys.index(name) if name in m.keys else -1 for name in opts['steps']]
    if m.worded and e.sequence is None:return
    args=_strips(e)
    slots=args[0]
    if not slots:return
    trail=kind=='TypePolygonTrail'
    if trail:
        tr=rule['trails']
        flags=sum(passes(test,m.constant.inputs,m.words)<<bit for bit,test in tr['flags'])
        scroll=m.keys.index(tr['scroll']) if tr['scroll'] in m.keys else -1
        v,ix,_,drawn,_,_=m.engine.trails(*args,flags,None,scroll,0)
    else:
        lit=None
        if capture is not None and m.constant.items.get('ShaderSettings',{}).get('enableLighting'):
            from .native_fx import light_args
            lit=light_args(m,True)
        v,ix,lights,drawn,_,_=m.engine.ribbons(*args,flags,lit,*steps,opts['basing'],0)
    if not v:return
    if capture is not None and kind in ('TypeRibbonLength','TypeRibbonFollow'):
        capture.extend([np.frombuffer(drawn,'<u4').tolist(),(v,ix,lights)])
    vs=np.frombuffer(v,np.dtype(dict(names=['slot','pos','color','uv'],formats=['<u4','3<f4','4u1','2<f2'],
                                     offsets=[0,4,16,20],itemsize=36)) if trail else VERT)
    ids=np.frombuffer(ix,'<u2')
    if len(vs)>=65535 or len(ids)==0:raise ValueError('条带超出索引范围')
    for k in np.frombuffer(drawn,'<u4'):e.particles[int(k)].fresh=False
    uv=vs['uv'].astype(np.float32)
    if e.sequence is not None:
        cells=e.sequence.tail(slots,False)[0]
        table=np.zeros((len(e.particles),4),np.float32)
        table[slots]=cells
        rect=table[vs['slot']]
        uv=rect[:,:2]+uv*(rect[:,2:]-rect[:,:2])
    if trail:
        data=np.column_stack((vs['pos'],np.zeros((len(vs),4)),uv,vs['color'])).astype(np.float32)
        if np.isfinite(data).all():return data,ids,len(drawn)//4
        return
    if kind=='TypeRibbonChain' and not np.isfinite(vs['oct']).all():
        # Some emitters have no world-space span on a stationary host. Use
        # the local chain simulated by fastparticles, transformed by its basis.
        vs=vs.copy()
        for slot in np.unique(vs['slot']):
            idx=np.flatnonzero(vs['slot']==slot)
            j=m.engine.ribbon(int(slot))['joints']
            if not j or len(idx)!=len(j)*2:continue
            record=m.engine.record(int(slot))
            basis=np.asarray(record['transform']).reshape(4,4)[:3,:3]
            positions=np.array([q[0] for q in j])
            if np.max(np.ptp(positions,axis=0))<1e-7:
                positions=positions[0]+np.array([q[1] for q in j])@basis
            vs['pos'][idx]=np.repeat(positions,2,axis=0)
            lo,hi=(rect[idx[0],1],rect[idx[0],3]) if e.sequence else (0.,1.)
            uv[idx,1]=np.repeat(np.linspace(lo,hi,len(j)),2)
    # Decode octahedral 3D tangent. A pair of vertices shares one anchor but opposite offsets.
    octa=vs['oct'].astype(np.float32)
    z=1-np.abs(octa).sum(axis=1)
    fold=np.maximum(-z,0)[:,None]
    tangent=np.column_stack((octa+np.where(octa>=0,-fold,fold),z))
    tangent[~np.isfinite(tangent).all(axis=1)]=0
    data=np.column_stack((vs['pos'],tangent,vs['width'],uv,vs['color'])).astype(np.float32)
    if not np.isfinite(data).all():return
    return data,ids,len(drawn)//4

raster=C.CDLL(str(Path(__file__).resolve().parents[3]/'build/re4r/re4_strip12.dll')).strips
P,I,F=C.c_void_p,C.c_int,C.c_float
raster.argtypes=[P,I,I,P,I,I,P,I,P,I,F,F,I,I,P]
raster.restype=I

def project_strip(data,project,cy,sy,cp,sp):
    x,y,scale,z=project(*data[:,:3].T)
    if not data[:,6].any():
        return np.ascontiguousarray(np.column_stack((x,y,scale,data[:,7:])),np.float32)
    tx,ty,tz=data[:,3:6].T
    a,b=tx*cy+tz*sy,ty*cp-(tz*cy-tx*sy)*sp
    norm=np.hypot(a,b)
    # At a sample with no tangent use the neighbouring anchor instead.
    if (norm<1e-6).any() and len(data)>=4:
        mask=norm<1e-6
        a=np.where(mask,np.gradient(x),a)
        b=np.where(mask,-np.gradient(y),b)
        norm=np.hypot(a,b)
    width=data[:,6]*scale/np.maximum(norm,1e-7)
    return np.ascontiguousarray(np.column_stack((x+b*width,y+a*width,scale,data[:,7:])),np.float32)

def overlay(scene,p,w,h,frame,project,angles):
    if not scene.sim.strips:return 0
    batches=scene.sim.strips[min(frame,len(scene.sim.strips)-1)]
    count=0
    for i,(data,ix,num) in batches.items():
        if i in getattr(scene,"fx_drawn",()):continue
        if i in scene.distortions and not (scene.points and scene.distort):continue
        if i not in scene.layer or not scene.visible(i):continue
        path,mode,rate,alpha=scene.layer[i]
        vs=project_strip(data,project,*angles)
        if not np.isfinite(vs).all():continue
        count+=num
        if scene.points:
            p.save()
            p.setPen(QPen(QColor('#74ebda'),1))
            prev=[]
            for j in ix.tolist():
                if j==65535:
                    prev.clear()
                    continue
                for start in prev[-2:]:
                    p.drawLine(QPointF(*vs[start,:2]),QPointF(*vs[j,:2]))
                prev.append(j)
            p.restore()
            continue
        # Restrict the temporary surface to the on-screen strip bounds.
        x,y=np.clip(np.floor(vs[:,:2].min(0)-1),0,(w,h)).astype(int).tolist()
        right,bottom=np.clip(np.ceil(vs[:,:2].max(0)+1),0,(w,h)).astype(int).tolist()
        if right<=x or bottom<=y:continue
        vs[:,0]-=x;vs[:,1]-=y
        if (bottom-y)*(right-x)>16000000:continue
        msaa=np.zeros((bottom-y,right-x,4,4),np.uint8)
        pixels=msaa.reshape(-1,4)[:(bottom-y)*(right-x)].reshape(bottom-y,right-x,4)
        tex=scene.rgba[path]
        add=mode in (1,2)
        repeat=bool(scene.sim.layers[i]['bb'].get('textureRepeatFlag'))
        if not math.isfinite(rate) or not math.isfinite(alpha):continue
        depth=getattr(scene,'depth',None)
        if depth is not None:depth=np.ascontiguousarray(depth[y:bottom,x:right])
        made=raster(pixels.ctypes.data,right-x,bottom-y,tex.ctypes.data,tex.shape[1],tex.shape[0],
                    vs.ctypes.data,len(vs),ix.ctypes.data,len(ix),min(1000,max(0,rate))*scene.gain,
                    1+max(0,alpha),2 if mode==1 and scene.physical else add,repeat,depth.ctypes.data if depth is not None else None)
        if made<=0:continue
        img=QImage(pixels.data,right-x,bottom-y,4*(right-x),QImage.Format_ARGB32_Premultiplied)
        p.save()
        if mode==1 and scene.physical:p.setCompositionMode(QPainter.CompositionMode_Screen)
        elif add:p.setCompositionMode(QPainter.CompositionMode_Plus)
        elif mode==4:p.setCompositionMode(QPainter.CompositionMode_Multiply)
        p.drawImage(x,y,img)
        p.restore()
    return count
