"""Share the Stage collision surface with the EFX viewport and swept blade diagnostic."""
import fastparticles
import math
import numpy as np
from PySide6.QtGui import QColor,QImage,QPen
from PySide6.QtCore import QPointF
from .models import _raster
from .location import room_code

def panel(z):
    face=np.float32([[-.68,.24,z],[.68,.24,z],[.68,1.58,z],[-.68,1.58,z]])
    return face[[0,2,1,0,3,2,0,1,2,0,2,3]]

def combine(solid,z):
    if z is None:return solid
    data=panel(z)
    if solid is not None:data=np.vstack((np.frombuffer(solid.corners(),np.float32).reshape(-1,3),data))
    return fastparticles.Solid(data)

def contact(d,f,height,solid):
    if not d or not d.has_weapon or not d.first<=f<d.stop or f<1:return
    best=2.
    found=None
    for u in np.linspace(1.,.12,9):
        a,b=d.root[f-1:f+1,:3,3]*(1-u)+d.tips[f-1:f+1]*u
        hit=fastparticles.cast(height,a.tolist(),b.tolist(),.002,solid)
        if hit:
            t=np.linalg.norm(hit[0]-a)/max(1.e-7,np.linalg.norm(b-a))
            if t<best:best=t;found=hit
    return found

def scene_geometry(s,p,w,h,f,project):
    sim=s.sim
    solid=sim.collision_solid
    height=sim.ground_y
    if height is None and solid is None:return
    if w*h>12000000:return
    base=s.depth if s.depth is not None else np.zeros((h,w),np.float32)
    if height is not None and not (room_code(s) and s.native_mat and s.depth is not None):
        # Intersect camera rays with y = height in the same reciprocal scale as the actor.
        dist=s.span*3.6
        units=s.zoom*min(h,w*.77)/s.span
        sp,cp=math.sin(s.pitch),math.cos(s.pitch)
        if s.reverse:sp=-sp
        den=height-s.center+dist*sp
        if abs(den)>1.e-6:
            yy=(h*.5+s.dy-.5-np.arange(h,dtype=np.float32))[:,None]
            if s.roll:yy=yy*math.cos(s.roll)-(np.arange(w,dtype=np.float32)+.5-w*.5-s.dx)*math.sin(s.roll)
            q=(yy*cp+units*dist*sp)/den
            np.maximum(base,np.where((q>0)&(q<units/.18),q,0),out=base)
    visible=getattr(sim,"display_solid",solid)
    if visible is not None:
        solid=visible
        if getattr(s,'corners_for',None) is not solid:
            s.corners_for=solid
            s.corners=np.frombuffer(solid.corners(),np.float32).reshape(-1,3)
        pixels=np.zeros((h,w,4),np.uint8)
        mat=np.float32([1,1,1,1,1,1,0,0,1,0])
        tex=np.uint8([66,91,115,0])
        nrm=np.uint8([128,128,255,215])
        for a in range(0,len(s.corners),60000):
            xyz=s.corners[a:a+60000]
            x,y,q,z=project(*xyz.T)
            keep=(np.isfinite(q)&(z>-s.span*2.9)).reshape(-1,3).all(1)
            if not keep.any():continue
            vs=np.zeros((len(xyz),12),np.float32)
            vs[:,0],vs[:,1],vs[:,2]=x,y,q
            vs[:,7],vs[:,8],vs[:,11]=-1,1,1
            ix=np.arange(len(xyz),dtype=np.uint32).reshape(-1,3)[keep].ravel()
            _raster(pixels.ctypes.data,base.ctypes.data,w,h,vs.ctypes.data,len(vs),ix.ctypes.data,len(ix),
                 tex.ctypes.data,1,1,nrm.ctypes.data,1,1,mat.ctypes.data,0)
        p.drawImage(0,0,QImage(pixels.data,w,h,4*w,QImage.Format_ARGB32_Premultiplied))
    if s.occlude:s.depth=base
    s.hit=contact(sim.driver,f,height,sim.collision_solid)
    if s.hit:
        point,normal=s.hit
        p.save()
        p.setPen(QPen(QColor('#ffbd59'),2))
        pos=QPointF(*project(*point)[:2])
        p.drawEllipse(pos,6,6)
        p.drawLine(pos,QPointF(*project(*(np.array(point)+np.array(normal)*.12))[:2]))
        p.restore()
