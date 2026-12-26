"""Qt raster stage. All textures originate in the opened local asset tree."""
from .particles import *
from . import distortion,rig_view
from PySide6.QtCore import Qt,QRectF,QPointF,QLineF
from PySide6.QtGui import QPainter,QImage,QColor,QFont,QRadialGradient,QPen,QFontDatabase
# Camera-only correction for the paired reference. Columns are frame, zoom,
# roll in radians and principal-point offsets in the 450 x 254 reference.
QUARRY_CAMERA=np.array([
    [41, 0.882778, 0.100963, -10.3949, 3.1134],
    [46, 0.924512, 0.016705, -13.0673, -7.8693],
    [51, 0.982015, -0.019571, -8.2307, -9.8363],
    [56, 1.0364, -0.003282, -4.5029, -12.3241],
    [60, 1.092415, 0.056004, -14.0999, -11.4722],
    [64, 1.128761, 0.094177, -7.7668, 9.0274],
    [68, 1.138475, 0.11466, -3.964, 17.9003],
    [72, 1.132749, 0.129197, -3.5813, 9.6376],
    [76, 1.115473, 0.127839, -1.2959, 6.299],
],float).T

def fonts():
    for file in ('msyh.ttc','msyhbd.ttc','segoeui.ttf','consola.ttf','msgothic.ttc'):
        QFontDatabase.addApplicationFont('C:/Windows/Fonts/'+file)
def font(size,mono=False,bold=False):
    f=QFont('Consolas' if mono else 'Microsoft YaHei UI')
    f.setPixelSize(int(size))
    f.setBold(bold)
    return f
def decode(raw):
    if not raw or raw[:4]!=b'TEX\0':raise ValueError('缺失 TEX')
    w,h=struct.unpack_from('<HH',raw,8)
    fmt=struct.unpack_from('<I',raw,16)[0]
    off,pitch,size=struct.unpack_from('<QII',raw,40)
    if not(0<w<=8192 and 0<h<=8192 and off+size<=len(raw)):raise ValueError('TEX 数据长度错误')
    codecs={71:1,72:1,77:3,78:3,98:7,99:7}
    if fmt in codecs:
        c=codecs[fmt]
        step=((w+3)//4)*(8 if c==1 else 16)
        if pitch<step or size<pitch*((h+3)//4):raise ValueError('TEX 行跨度异常')
        data=raw[off:off+size] if pitch==step else b''.join(raw[off+y*pitch:off+y*pitch+step] for y in range((h+3)//4))
        return Image.frombytes('RGBA',(w,h),data,'bcn',(c,'BC'+str(c)))
    if fmt in (80,83):
        # BC4 and BC5 use one and two channels respectively.
        block=8 if fmt==80 else 16
        step=((w+3)//4)*block
        if pitch<step or size<pitch*((h+3)//4):raise ValueError('BC 行跨度异常')
        payload=b''.join(raw[off+j*pitch:off+j*pitch+step] for j in range((h+3)//4))
        if fmt==80:return Image.frombytes('L',(w,h),payload,'bcn',(4,'BC4')).convert('RGBA')
        return Image.frombytes('RGB',(w,h),payload,'bcn',(5,'BC5')).convert('RGBA')
    if fmt in (49,61):
        n=2 if fmt==49 else 1
        if pitch<w*n or size<pitch*h:raise ValueError('RG 行跨度异常')
        a=np.ndarray((h,w,n),np.uint8,raw,off,(pitch,n,1))
        return Image.fromarray(a[:,:,0] if n==1 else np.dstack((a,np.zeros((h,w),np.uint8)))).convert('RGBA')
    if fmt==10:
        if pitch<w*8 or size<pitch*h:raise ValueError('TEX RGBA16F 行跨度异常')
        a=np.ndarray((h,w,4),'<f2',raw,off,(pitch,8,2))
        return Image.fromarray((np.clip(np.nan_to_num(a.astype(np.float32)),0,1)*255).astype(np.uint8))
    if fmt in (28,29):return Image.frombytes('RGBA',(w,h),raw[off:off+size],'raw','RGBA',pitch,1)
    raise ValueError(f'暂不支持 DXGI {fmt}')
def smoke_atlas(image,uvs):
    # Some ALPG smoke cells retain alpha at the UV boundary. Feather only the
    # outer texels of regularly tiled smoke flipbooks in the preview copy.
    if not uvs.sequences or not uvs.sequences[0].patterns:return image
    cell=uvs.sequences[0].patterns[0]
    w,h=image.size
    x=round(abs(cell.right-cell.left)*w)
    y=round(abs(cell.bottom-cell.top)*h)
    if min(x,y)<32 or w%x or h%y or x==w or y==h:return image
    def edge(size,step):
        u=np.arange(size,dtype=np.float32)%step
        t=np.minimum(1,np.minimum(u,step-1-u)/min(8,step*.05))
        return t*t*(3-2*t)
    alpha=np.asarray(image.getchannel('A'))*edge(w,x)*edge(h,y)[:,None]
    image.putalpha(Image.fromarray(np.rint(alpha).astype(np.uint8)))
    return image

class Scene:
    def __init__(self,sim,filename):
        self.sim=sim
        self.name=filename
        self.textures={}
        self.sources={}
        self.untextured=set()
        self.omitted={k:v for k,v in sim.skipped.items() if v!='TypeNoDraw'}
        self.layer={}
        self.light=any(k in filename for k in ('smoke_kick','_vanish','blood_knife_slash','liquid_knife_slash'))
        self.distortions={}
        self.rig_visible=True
        self.reverse=bool(getattr(sim.driver,"registered",False))
        self.world_view=False
        self.hit=None
        self.local_lights=self.reflections=True
        self.level=0
        self.native_room=False
        self.calibrated=False
        self.reference_grade=False
        self.post=self.shadows=True
        self.native_fx=False
        self.fx_errors=[]
        self.mesh_submitted=set()
        self.cpu_submitted=set()
        self.fx_drawn=set()
        self.fx_submitted=set()
        self.fx_fallback=set()
        self.native_mat=False
        self.skinned=False
        self.exposure=1.0
        self.key_light=(-.55,.65,-.6)
        self.occlude=True
        self.depth=None
        self.roll=0.
        self.trace=False
        self.follow_hip=False
        self.match_camera=False
        self.camera_track=None
        self.camera_frame=None
        self.camera_world=True
        self.show_effect=True
        self.children=self.polygons=self.overlay2d=True
        self.flat=set()
        self.flat_size=(1920,1080)
        self.distort=True
        self.physical=True
        self.refracted=0
        self.backplate=QImage()
        self.backdrop=False
        self.focus=None
        self.models={}
        self.gpu_layers={}
        self.show_gpu=True
        self.show_mesh=True
        self.materials=True
        self.ribbons=True
        self.rgba={}
        self.grid=True
        self.points=False
        self.solo=None
        self.gain=1.0
        self.reset()
        for i,l in sim.layers.items():
            try:
                if l['shadow'] and l['kind'] not in ('TypeBillboard3D','TypeBillboard2D',*ribbon.KINDS):
                    raise ValueError('未支持的扭曲几何体')
                if l['kind'] in gpu.KINDS:
                    self.gpu_layers[i]=gpu.Layer(sim,i,l,decode)
                    self.layer[i]=None
                    continue
                if l['kind']=='TypeMesh':
                    self.models[i]=models.Model(sim.assets,l['bb'],decode)
                    self.layer[i]=None
                    continue
                if l['kind']=='TypeBillboard2D':
                    self.flat.add(i)
                    pos=l['items'].get('Transform2D',{}).get('localPosition',(0.,0.))
                    if tuple(pos) in ((128.,128.),(256.,256.),(512.,512.)):self.flat_size=tuple(2*x for x in pos)
                if not l['path'] and 'UVSequence' not in l['items']:
                    # A textureless emitter can also be a non-visible event source.
                    self.untextured.add(i)
                    path='@white'
                    self.sources.setdefault(path,Image.new('RGBA',(1,1),'white'))
                else:
                    u=sim.assets.uv(l['path'])
                    if not u:raise ValueError('缺少 UVS · '+l['path'])
                    if len(u.textures)!=1:raise ValueError('多图集')
                    path=u.textures[0].path
                    if path not in self.sources:
                        img=decode(sim.assets.get(path,'143221013'))
                        if 'smoke' in path.lower() and path.lower().endswith('_alpg.tex'):
                            img=smoke_atlas(img,u)
                        self.sources[path]=img
                b=l['bb']
                if l['kind'] in ribbon.KINDS:
                    if path not in self.rgba:self.rgba[path]=np.asarray(self.sources[path],np.uint8)
                    b={k.replace(ribbon.prefix(l['kind']),'blendParam.'):v for k,v in b.items()}
                mode=b['blendParam.blendType']
                if mode not in (0,1,2,3,4):raise ValueError('特殊混合')
                if l['shadow']:
                    self.rgba[path]=np.ascontiguousarray(self.sources[path],np.uint8)
                    self.distortions[i]=distortion.settings(l)
                self.layer[i]=(path,mode,b['blendParam.colorRate'],b['blendParam.alphaRate'])
            except (ValueError,KeyError,IndexError,OSError,struct.error) as ex:self.omitted[i]=str(ex)
        if self.distortions:
            self.backplate=distortion.default_scene()
            self.backdrop=not self.backplate.isNull() and not sim.driver
            self.grid=not self.backdrop
        self.last=max(0,len(sim.frames)-1)
        self.fit_resources()
    def fit_resources(self):
        if self.sim.driver or self.sim.arc or self.flat or self.sim.event_positions:return
        if self.gpu_layers and len(self.gpu_layers)==len(self.layer):
            centers=np.array([g.cfg[3,:3] for g in self.gpu_layers.values()])
            if min(np.linalg.norm(centers,axis=1))>self.span*.7:
                extents=np.stack([np.maximum(abs(g.cfg[6,:3]),abs(g.cfg[6,:3]+g.cfg[7,:3])) for g in self.gpu_layers.values()])
                lo=(centers-extents).min(0)
                hi=(centers+extents).max(0)
                self.pivot_x,self.center,self.pivot_z=map(float,(lo+hi)*.5)
                self.span=max(.25,float((hi-lo).max())*1.05)
                self.pitch=-.16
        if self.models and len(self.models)==len(self.layer):
            for batch in self.sim.meshes:
                for i,instances in batch.items():
                    if not instances or i not in self.models:continue
                    part,matrix,_,_=instances[0]
                    pieces=self.models[i].parts[part]
                    if not pieces:continue
                    v=np.concatenate([p[:,:3] for p,_,_ in pieces])@matrix[:3]+matrix[3]
                    delta=np.ptp(v,axis=0)
                    if delta.max()>0 and delta[1]<1e-4*delta.max():
                        self.pitch=-.75
                        self.span=float(delta.max())*1.2
                        self.pivot_x,self.center,self.pivot_z=map(float,(v.min(0)+v.max(0))*.5)
                    return
    def screen_position(self,w,h,x,y,z):
        dw,dh=self.flat_size
        s=min(w/dw,h/dh)*(self.zoom if self.camera_track is None else 1.)
        return (x-dw/2)*s+w/2+self.dx,(y-dh/2)*s+h/2+self.dy,s,-1e6
    def visible(self,i):
        if not self.children and i in self.sim.parents:return False
        kind=self.sim.layers[i]['kind']
        if kind in (*ribbon.POLYS,'TypeGpuPolygon') and not self.polygons:return False
        if kind in ribbon.KINDS and kind not in ribbon.POLYS and not self.ribbons:return False
        if i in self.flat and not self.overlay2d:return False
        while self.solo not in (None,i):
            if i not in self.sim.parents:return False
            i=self.sim.parents[i]
        return True
    def reset(self):
        self.roll=0.
        self.zoom=1.
        self.yaw=self.pitch=self.dx=self.dy=0.
        self.pivot_x=self.pivot_z=0.
        name=self.name
        if self.sim.driver:
            self.yaw,self.pitch=2.63,-.49
            self.span,self.center=2.07,.88
            d=self.sim.driver
            if not d.humanoid:
                low,hi=np.percentile(d.world[:,:,:3,3].reshape(-1,3),[1,99],axis=0)
                self.span=max(.3,float((hi-low).max())*1.55)
                self.pivot_x,self.center,self.pivot_z=map(float,(low+hi)*.5)
        elif self.sim.arc:self.span,self.center=1.13,.035
        elif 'knife_parry_0000' in name:self.span,self.center=2.85,0.
        elif '334_00_vanish_0001' in name:self.span,self.center=1.65,.55
        elif '334_00_vanish_0002' in name:self.span,self.center=1.85,.6
        elif 'csa145' in name or 'cse020' in name:self.span,self.center=4.25,1.2
        elif 'knife_hit_0004' in name or 'knife_hit_0005' in name:self.span,self.center=.98,.30
        elif 'knife_hit_0002' in name or 'knife_hit_0003' in name:self.span,self.center=1.,-.04
        elif 'blood_knife_slash' in name or 'liquid_knife_slash' in name:self.span,self.center=1.15,.04
        elif 'smoke_kick' in name:self.span,self.center=2.5,.22
        elif 'muzzle' in name:self.span,self.center=3.35,.08
        elif 'knife_hit' in name or 'spark_knife_slash' in name:self.span,self.center=1.02,.015
        else:
            pts=np.asarray([r[1:6] for frame in self.sim.frames for r in frame if r[11]>0 and int(r[0]) not in self.flat])
            self.span,self.center=2.,0.
            if not pts.size:
                geometry=[v[::max(1,len(v)//24),:3] for strips in self.sim.strips for v,_,_ in strips.values()]
                if geometry:
                    pts3=np.vstack(geometry)
                    self.center=float(np.median(pts3[:,1]))
                    self.span=max(.05,float(np.percentile(np.abs(pts3-[0,self.center,0]),98))*2.65)
            if pts.size:
                mins,maxs=np.percentile(pts[:,:3],[2,98],axis=0)
                self.center=float((maxs[1]+mins[1])*.5)
                self.span=max(.1,float(np.max(maxs-mins)+np.percentile(np.abs(pts[:,3:]),75)))
                mid=(maxs+mins)*.5
                if np.hypot(mid[0],mid[2])>self.span*.7:
                    self.pivot_x,self.pivot_z=float(mid[0]),float(mid[2])
        if hasattr(self,'last'):self.fit_resources()
        # An event can take place far from the file origin (e.g. a projectile impact).
        for idx,pt in self.sim.event_positions.items():
            if self.sim.events[idx][4] and np.isfinite(pt).all() and np.linalg.norm(pt)>self.span:
                self.locate(idx)
                break
    def locate(self,index):
        pos=self.sim.event_positions.get(index)
        if pos is None or not np.isfinite(pos).all():return
        self.pivot_x,self.center,self.pivot_z=pos
        self.dx=self.dy=0.
        if abs(self.pivot_z)>self.span and abs(self.yaw)<.01:self.yaw=1.12
    def sprite(self,i,rgb):
        path,mode,rate,alpha=self.layer[i]
        key=(path,rgb,rate,mode,self.gain)
        if key not in self.textures:
            # Preview exposure, no engine lighting. Texture is sRGB, emitter tint is linear.
            base=self.sources[path]
            gain=(max(rate,0)*self.gain)**.4545
            lut=[]
            for col in rgb:
                k=(max(0,col)/255.)**.4545*gain
                lut += [min(255,round(x*k)) for x in range(256)]
            lut+=list(range(256))
            raw=base.point(lut).tobytes()
            img=QImage(raw,*base.size,base.width*4,QImage.Format_RGBA8888).convertToFormat(QImage.Format_ARGB32_Premultiplied)
            if len(self.textures)>=32:self.textures.pop(next(iter(self.textures)))
            self.textures[key]=img
        return self.textures[key]
    def register_camera(self,d,tick,w,h):
        _,_,self.yaw,self.pitch,self.roll,scale,x,y,dist,*_=d.registration
        t=min(1.,max(-1.,(tick-41)*2/19-1))
        ratio=min(w/450,h/254)
        self.dx=(x-225+t*d.registration[14])*ratio
        self.dy=(y-127+t*d.registration[15])*ratio
        if tick>60:
            keys,values=d.pan_keys
            yaw,dx,dy,pitch=[float(np.interp(tick,keys,row)) for row in values]
            self.yaw+=yaw
            self.pitch+=pitch
            self.dx+=dx*ratio
            self.dy+=dy*ratio
        self.span=dist/3.6
        self.zoom=scale*ratio*self.span/min(h,.77*w)
        self.pivot_x,self.center,self.pivot_z=np.array([0.,1.5,-.8])-d.pivot
        if self.level==4 and getattr(self,'quarry_fit',True):
            # Split lens shift and vertical camera travel at the action plane.
            # The previous fit locked the knife but left the distant skyline sliding.
            shift=float(np.interp(tick,[41,44,48,52,56,60,64,68,76],[-6,5,29,46,53,62,9,0,0]))
            up=shift/scale
            self.dy-=shift*ratio
            self.center+=up*math.cos(self.pitch)
            self.pivot_x+=up*math.sin(self.pitch)*math.sin(self.yaw)
            self.pivot_z-=up*math.sin(self.pitch)*math.cos(self.yaw)
            if self.calibrated:
                keys,*curves=QUARRY_CAMERA
                zoom,roll,dx,dy=(float(np.interp(tick,keys,c)) for c in curves)
                weight=max(0.,min(1.,(tick-33)/8,(84-tick)/8))
                self.zoom*=1+(zoom-1)*weight
                self.roll+=roll*weight
                self.dx+=dx*ratio*weight
                self.dy+=dy*ratio*weight
    def draw(self,p,w,h,frame):
        if self.camera_track is not None and w>0 and h>0:
            from .camera_motion import camera_view
            with camera_view(self,frame,w,h):
                return self._draw_view(p,w,h,frame)
        return self._draw_view(p,w,h,frame)

    def _draw_view(self,p,w,h,frame):
        self.actor_mask=None
        screen=getattr(self,'screen',None)
        self.capture_mask=bool(screen and screen.enabled)
        if not self.capture_mask or w*h<=0 or w*h>12000000:
            return self._draw_scene(p,w,h,frame)
        image=QImage(w,h,QImage.Format_RGB32)
        painter=QPainter(image)
        try:count=self._draw_scene(painter,w,h,frame)
        finally:painter.end()
        try:
            image=screen.render(self,image,int(frame))
        except (OSError,ValueError,RuntimeError) as exc:
            screen.issue='屏幕着色器停用 · '+str(exc)[:260]
            screen.clear()
        p.drawImage(0,0,image)
        return count

    def _draw_scene(self,p,w,h,frame):
        self.refracted=0
        if w<=0 or h<=0:return 0
        tick=max(0,min(self.last,int(frame)))
        driver=self.sim.driver
        if driver and getattr(driver,'registered',False) and getattr(self,'match_camera',False):
            self.register_camera(driver,tick,w,h)
        elif self.follow_hip and driver and 'Hip' in driver.index:
            pos=driver.world[tick,driver.index['Hip'],:3,3]
            self.pivot_x,self.pivot_z=float(pos[0]),float(pos[2])
        if not self.show_effect or not self.distortions or not self.distort or self.points or self.focus is not None or not any(self.visible(i) for i in self.distortions):
            return self._render(p,w,h,tick)[0]
        if w>8192 or h>8192 or w*h>16777216:return self._render(p,w,h,tick)[0]
        snapshot=QImage(w,h,QImage.Format_RGB32)
        dst=QPainter(snapshot)
        try:count,project,angles=self._render(dst,w,h,tick)
        finally:dst.end()
        result,n=distortion.apply(self,snapshot,tick,project,angles)
        p.drawImage(0,0,result)
        return count+n

    def _render(self,p,w,h,frame):
        p.save()
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.Antialiasing)
        gradient=QRadialGradient(w*.5,h*.45,max(w,h)*.68)
        gradient.setColorAt(0,QColor('#bbc1c7' if self.light else '#232c38'))
        gradient.setColorAt(1,QColor('#6c7887' if self.light else '#090f19'))
        p.fillRect(QRectF(0,0,w,h),gradient)
        if self.backdrop and not self.backplate.isNull():distortion.background(p,self.backplate,w,h)
        cy,sy,cp,sp=math.cos(self.yaw),math.sin(self.yaw),math.cos(self.pitch),math.sin(self.pitch)
        units=self.zoom*min(h,w*0.77)/self.span
        self.depth=None
        self.mesh_submitted=set()
        self.cpu_submitted=set()
        self.fx_drawn=set()
        self.fx_submitted=set()
        self.fx_fallback=set()
        def project(x,y,z):
            x,z=x-self.pivot_x,z-self.pivot_z
            y=y-self.center
            xx,zz=x*cy+z*sy,z*cy-x*sy
            yy,depth=y*cp-zz*sp,zz*cp+y*sp
            if self.reverse:depth=-depth
            if self.roll:
                c,b=math.cos(self.roll),math.sin(self.roll)
                xx,yy=c*xx-b*yy,b*xx+c*yy
            s=units/(np.maximum(.18,1+depth/(self.span*3.6)))
            return w*.5+self.dx+xx*s,h*.5+self.dy-yy*s,s,depth
        if self.focus is not None:
            n=models.overlay(self,p,w,h,max(0,int(frame)),project,(cy,sy,cp,sp))
            if not n:
                p.setPen(QColor('#273746' if self.light else '#b2cbd6'))
                p.drawText(QRectF(0,0,w,h),Qt.AlignCenter,'当前帧无可见模型，请拖动时间轴或打开 Mesh')
            p.restore()
            return n,project,(cy,sy,cp,sp)
        if self.grid:
            p.setPen(QPen(QColor(30,48,63,24) if self.light else QColor(115,152,178,25),1))
            level=0 if self.sim.driver else self.center-self.span*.28
            if self.world_view and self.sim.ground_y is not None:level=self.sim.ground_y
            def pt(x,z):return QPointF(*project(self.pivot_x+x*self.span,level,self.pivot_z+z*self.span)[:2])
            for n in range(-16,17):
                p.drawLine(pt(n*.12,-1.3),pt(n*.12,2.2))
                if n>=-10:p.drawLine(pt(-2,n*.12),pt(2,n*.12))
        if self.sim.driver:
            if self.skinned and self.sim.driver.humanoid:
                from . import character
                character.draw(self,p,w,h,frame,(cy,sy,cp,sp),project)
            else:rig_view.draw(self,p,w,h,frame,project,(cy,sy,cp,sp))
        self.hit=None
        if self.world_view:
            from .world import scene_geometry
            scene_geometry(self,p,w,h,frame,project)
        if self.sim.driver and not self.show_effect:
            p.restore()
            return 0,project,(cy,sy,cp,sp)
        rows=self.sim.frames[min(self.last,max(0,int(frame)))] if self.sim.frames else []
        count=sum(len(d.instances)//28 if not d.stride else 1 for d in self.sim.fx_stream[frame] if d.track in self.fx_drawn) if self.fx_drawn else 0
        visible=[]
        for r in rows:
            i=int(r[0])
            if i in self.fx_drawn:continue
            if (i in self.distortions and not (self.points and self.distort)) or i not in self.layer or not self.visible(i):continue
            if i in self.flat:
                x,y,s,z=self.screen_position(w,h,*r[1:4])
            else:x,y,s,z=project(*r[1:4])
            visible.append((self.layer[i][1] in (1,2),-z,x,y,s,i,r))
        visible.sort(key=lambda a:a[:2])
        def sprites(screen):
          count=0
          for add,_,x,y,s,i,r in visible:
            if screen!=(i in self.flat):continue
            path,mode,rate,alpha=self.layer[i]
            opacity=r[10]/255*r[11]/255
            if alpha>0:opacity=opacity**(1+alpha)
            if opacity<=0 or not r[4]*r[5]:continue
            count+=1
            if self.points:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor('#e45321' if self.light else '#69f8d7'))
                p.drawEllipse(QPointF(x,y),3,3)
                continue
            tex=self.sprite(i,tuple(r[7:10]))
            u,v,u2,v2=r[12:16]
            src=QRectF(min(u,u2)*tex.width(),min(v,v2)*tex.height(),abs(u2-u)*tex.width(),abs(v2-v)*tex.height())
            if src.width()>3 and src.height()>3:src.adjust(.5,.5,-.5,-.5)
            width,height=r[4]*s,r[5]*s
            p.save()
            if self.depth is not None and not screen:
                # Billboards face the camera, so their reciprocal depth is constant.
                from PySide6.QtGui import QRegion
                from PySide6.QtCore import QRect
                rpx=math.hypot(width,height)*.5+1
                lx,rx=max(0,int(x-rpx)),min(w,int(x+rpx)+1)
                ly,ry=max(0,int(y-rpx)),min(h,int(y+rpx)+1)
                if rx<=lx or ry<=ly:
                    p.restore()
                    continue
                hidden=self.depth[ly:ry,lx:rx]>s*1.00005
                if hidden.any():
                    if hidden.all():
                        p.restore()
                        continue
                    iy,ix=np.nonzero(np.diff(np.pad(~hidden,((0,0),(1,1))),axis=1))
                    region=QRegion()
                    for j,a,b in zip(iy[::2],ix[::2],ix[1::2]):
                        region|=QRegion(QRect(lx+int(a),ly+int(j),int(b-a),1))
                    p.setClipRegion(region,Qt.IntersectClip)
            p.translate(x,y)
            p.rotate(-math.degrees(r[6]))
            p.scale(-1 if u>u2 else 1,-1 if v>v2 else 1)
            if add:p.setCompositionMode(QPainter.CompositionMode_Plus)
            if mode==4:p.setCompositionMode(QPainter.CompositionMode_Multiply)
            p.setOpacity(min(1.,opacity))
            dst=QRectF(-width/2,-height/2,width,height)
            if len(r)==21 and r[20]>0:
                u0,v0,u1,v1,mix=r[16:21]
                prev=QRectF(min(u0,u1)*tex.width(),min(v0,v1)*tex.height(),abs(u0-u1)*tex.width(),abs(v0-v1)*tex.height())
                mix=min(1.,mix)
                p.setOpacity(opacity*mix)
                p.drawImage(dst,tex,prev)
                p.setOpacity(opacity*(1.-mix))
            p.drawImage(dst,tex,src)
            if screen and (repeat:=self.sim.layers[i]['bb'].get('repeatFlags',0)):
                nx=min(12,int(w/max(abs(width),1))+1) if repeat&1 else 0
                ny=min(12,int(h/max(abs(height),1))+1) if repeat&2 else 0
                for tx in range(-nx,nx+1):
                    for ty in range(-ny,ny+1):
                        if tx or ty:p.drawImage(dst.translated(width*tx,height*ty),tex,src)
            p.restore()
          return count
        count+=sprites(False)
        count+=models.overlay(self,p,w,h,max(0,int(frame)),project,(cy,sy,cp,sp))
        count+=gpu.overlay(self,p,w,h,frame)
        count+=ribbon.overlay(self,p,w,h,max(0,int(frame)),project,(cy,sy,cp,sp))
        count+=sprites(True)
        p.restore()
        return count,project,(cy,sy,cp,sp)
    def image(self,frame,w=1280,h=720):
        out=QImage(w,h,QImage.Format_RGB32)
        p=QPainter(out)
        try:self.draw(p,w,h,frame)
        finally:p.end()
        return out
