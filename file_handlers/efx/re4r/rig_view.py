"""Neutral joint-driven mannequin for measuring blade travel. The weapon is read from the local mesh."""
import functools,math
import numpy as np
from PySide6.QtCore import QRectF,QPointF,Qt
from PySide6.QtGui import QImage,QColor,QPen,QPainter
from . import models

@functools.cache
def sphere():
    n,m=16,10
    a,b=np.meshgrid(np.arange(n)*2*np.pi/n,np.linspace(.001,np.pi-.001,m+1))
    xyz=np.stack([np.cos(a)*np.sin(b),np.cos(b),np.sin(a)*np.sin(b)],axis=-1).reshape(-1,3)
    f=np.arange(n*m);g=(f+1)%n+f//n*n
    faces=np.column_stack([f,g,g+n,f,g+n,f+n]).astype(np.uint32).ravel()
    return xyz,faces
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)
def shapes(d,f):
    bones=d.world[f]
    def b(name):return bones[d.index[name],:3,3]
    parts=[[],[],[],[]]
    def link(a,c,rad,style=0,wide=1.,taper=0.,padding=.02,side=None):
        delta=c-a
        ax=unit(delta)
        if side is None:side=[0,0,1] if abs(ax[2])<.92 else [1,0,0]
        front=unit(np.cross(side,ax));cross=unit(np.cross(ax,front))
        parts[style].append(((a+c)*.5,[cross,ax,front],[rad*wide,.5*np.linalg.norm(delta)+padding,rad],taper))
    def ball(center,r,style=0):
        parts[style].append((center,np.eye(3),[r]*3 if np.isscalar(r) else r,0))
    across=b('L_UpperArm')-b('R_UpperArm')
    hip=b('Hip');neck=b('Neck_0');sp=b('Spine_1')
    link(hip,sp,.116,0,1.18,.05,.054,across)
    link(hip-.07*unit(neck-hip),hip+.035*unit(neck-hip),.119,1,1.42,0,.058,across)
    link(sp-.055*unit(neck-sp),neck,.129,1,1.47,.24,.024,across)
    link(neck,b('Head'),.059,0,padding=.035)
    head=b('Head')
    link(head-.052*unit(head-neck),head+.094*unit(head-neck),.107,1,.84,.08,.057,across)
    for side in ['R_','L_']:
        shoulder,elbow,hand,thigh,knee,foot,toe=[b(side+j) for j in ('UpperArm','Forearm','Hand','Thigh','Shin','Foot','Toe')]
        ball(shoulder,.077,1)
        link(shoulder,elbow,.064,1,1,.18,.018)
        ball(elbow,.048,0)
        link(elbow,hand,.051,2 if side=='R_' else 1,1,-.32,.009)
        ball(hand,.037,0)
        center=d.root[f,:3,3] if side=='R_' else b('L_MiddleF1')
        link(hand,center,.044,0,1,.13,.032)
        for finger in ['Thumb','IndexF','MiddleF','RingF','PinkyF']:
            a=b(side+finger+'1');c=b(side+finger+'3')
            link(a,c,.014,1 if side=='R_' else 0,padding=.01)
        link(thigh,knee,.086,1,1,-.24,.044)
        ball(knee,.061)
        link(knee,foot,.063,0,1,-.25,.022)
        ball(foot,.05,0)
        link(foot-.035*unit(toe-foot)-[0,.04,0],toe+[0,.015,0],.055,1,1,0,.05)
    xyz,faces=sphere()
    for part,tint in zip(parts,[(58,77,95),(159,183,194),(225,145,65)]):
        cent,rot,scale,bias=[np.array(v,np.float32) for v in zip(*part)]
        p=xyz[None]*scale[:,None]
        p[:,:,(0,2)]*=1+bias[:,None,None]*xyz[None,:,1:2]
        pos=p@rot+cent[:,None]
        normals=unit((xyz[None]/scale[:,None])@rot)
        vs=np.zeros((pos.shape[0]*pos.shape[1],12),np.float32)
        vs[:,:3]=pos.reshape(-1,3);vs[:,5:8]=normals.reshape(-1,3);vs[:,8]=vs[:,11]=1
        ix=(faces[None]+np.arange(len(part),dtype=np.uint32)[:,None]*len(xyz)).ravel()
        yield vs,ix,tint
def draw(s,p,w,h,f,project,angles):
    d=s.sim.driver
    if not d or not s.rig_visible:return
    cy,sy,cp,sp=angles
    view=np.array([[cy,sy*sp,-sy*cp],[0,cp,sp],[sy,-cy*sp,cy*cp]],np.float32)
    if not d.humanoid:
        p.save()
        p.setPen(QPen(QColor('#8bc8d8'),2.0))
        dots=[QPointF(*project(*xyz)[:2]) for xyz in d.world[f,:,:3,3]]
        for i,parent in enumerate(d.rig.parents):
            if parent>=0:p.drawLine(dots[parent],dots[i])
        p.setBrush(QColor('#f4c177'))
        for dot in dots:p.drawEllipse(dot,2,2)
        p.restore()
        return
    if s.trace:
        p.save()
        a=max(d.first,f-14);b=min(f,d.stop-1)
        for t in range(a,b):
            p.setPen(QPen(QColor(255,184,92,int(205*(t+1-a)/max(1,b-a))),1.7))
            p.drawLine(QPointF(*project(*d.tips[t])[:2]),QPointF(*project(*d.tips[t+1])[:2]))
        p.restore()
    if w*h>12000000:return
    k=2 if w*h<640000 else 1
    W,H=k*w,k*h
    rgba=np.zeros((H,W,4),np.uint8);depth=np.zeros((H,W),np.float32)
    nrm=np.array([127,127,255,163],np.uint8)
    mat=np.array([1,1,1,1,1,1,0,0,1,0],np.float32)
    def emit(v,ix,tint):
        x,y,q,_=project(*v[:,:3].T)
        v[:,0]=x*k;v[:,1]=y*k;v[:,2]=q*k
        v[:,5:8]=v[:,5:8]@view;v[:,8:11]=v[:,8:11]@view
        alb=np.array([*tint,0],np.uint8)
        models._raster(rgba.ctypes.data,depth.ctypes.data,W,H,v.ctypes.data,len(v),ix.ctypes.data,len(ix),
            alb.ctypes.data,1,1,nrm.ctypes.data,1,1,mat.ctypes.data,2 if s.points else 0)
    for v,ix,tint in shapes(d,f):emit(v,ix,tint)
    T=d.blade[f]
    for verts,ix in (d.parts if d.has_weapon else ()):
        v=verts.copy()
        v[:,:3]=verts[:,:3]@T[:3,:3].T+T[:3,3]
        for j in (5,8):v[:,j:j+3]=verts[:,j:j+3]@T[:3,:3].T
        emit(v,ix,(208,239,252))
    p.drawImage(QRectF(0,0,w,h),QImage(rgba.data,W,H,4*W,QImage.Format_ARGB32_Premultiplied))
    if s.trace:
        p.save()
        for xyz,color in [(d.tips[f],'#ffba57'),(d.root[f,:3,3],'#58f7d4')]:
            p.setBrush(QColor(color));p.setPen(QPen(QColor('#182635'),1))
            p.drawEllipse(QPointF(*project(*xyz)[:2]),3.6,3.6)
        p.restore()
