"""RE4 master programs and light passes rendered through REasy's MeshScene."""
import functools,math,weakref
import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtCore import QRectF
from file_handlers.mesh.material_shader_preview import preview_material
from file_handlers.mesh.material_resolver import surface_profile
from file_handlers.mmtr.mesh_render import MeshObject,MeshScene,MeshPart,PartError
from file_handlers.mmtr.engine_buffers import Placement,Camera
from file_handlers.mmtr.mesh_draw import MeshBuffer,SubmeshRange
from file_handlers.mmtr.mmtr_file import parse_drawn_master
from file_handlers.mmtr.profiles import mmtr_profile_for_game
from file_handlers.mmtr.light_passes import light_pass_catalog_for,parsed_pass_file,view_constants,Light
from .character import Model,path

def camera_for(s,w,h,angles):
    cy,sy,cp,sp=angles
    rot=np.array([[cy,0,sy],[sy*sp,cp,-cy*sp],[-sy*cp,sp,cy*cp]])
    c,b=math.cos(s.roll),math.sin(s.roll)
    rot[:2]=np.array([[c,-b],[b,c]])@rot[:2]
    # Keep the front-face convention. Undo the horizontal reflection at readback.
    if not getattr(s,"reverse",False):rot[[0,2]]*=-1
    t=-rot@np.array([s.pivot_x,s.center,s.pivot_z])
    dist=3.6*s.span
    t[2]-=dist
    focal=3.6*s.zoom*min(h,w*.77)
    return Camera(np.column_stack((rot,t)),(2*focal/w,2*focal/h),.025,250.,(w,h),((-2 if getattr(s,"reverse",False) else 2)*s.dx/w,2*s.dy/h)),focal

class NativeActor:
    def __init__(self,assets,d,f,camera,s):
        self.key=(d.weapon_id,d.has_weapon,bool(d.target))
        self.models=[]
        self.parameters={}
        self.overrides=getattr(s,'overrides',{})

        profile=mmtr_profile_for_game('RE4')
        catalog=light_pass_catalog_for(profile)
        if catalog is None:raise ValueError('未安装 RE4 LightPass 221007879')
        @functools.lru_cache(192)
        def load(name):
            p=name.replace('streamed:','streaming/')
            return assets.get(p,{'scn':'20','sss':'4','tex':'143221013','vsdf':'221007880'}.get(p.split('.')[-1],'221007879'))
        masters={}
        passes={}
        def parsed(name,raw):
            if name not in passes:passes[name]=parsed_pass_file(raw,'RE4',name)
            return passes[name]
        owners=[]
        for code in ['00','10','20','21']+(['wp'+d.weapon_id] if d.has_weapon else [])+(['em00','em10','em30','em40'] if d.target else []):
            model=Model(assets,code,None)
            m=assets.models.resource(path(code)+'.mesh')
            md=model.mdf
            draw=[]
            buffers={i:MeshBuffer.from_payload(b) for i,b in m.mesh_buffer.buffer_payloads.items()}
            for sub,part in zip(model.subs,model.parts):
                if 'invisibleshader' in part.master:continue
                surf=surface_profile(part.mat,md.file_version)
                name=surf.mmtr_path
                if name not in masters:masters[name]=parse_drawn_master(load(name),'RE4',name)
                slot=(code,part.name)
                self.parameters[slot]=(name,{q.name:tuple(q.values) for q in surf.parameters
                                             if 1<=len(q.values)<=4})
                overrides=self.overrides
                material=preview_material(surf,parameters=lambda slot=slot:overrides.get(slot,{}))
                draw.append(MeshPart(masters[name],material,buffers[sub.buffer_index],SubmeshRange.from_submesh(sub)))
            if not draw:continue
            model.remap=m.bone_remap_indices
            self.models.append(model)
            owners.append(MeshObject(tuple(draw),self.placement(model,d,f),True,0))
        self.masters=tuple(masters)
        from .native_mesh import register,ParticleScene
        self.batches=register(s,owners,load,catalog,self.parameters,self.overrides) if s.native_fx else []
        from . import native_cpu
        self.cpu=native_cpu.register(s,owners,load,catalog) if s.native_fx else []
        from .native_room import Environment
        self.environment=Environment(s,owners,load,catalog,self.parameters,self.overrides)
        self.mesh=ParticleScene(owners,load,camera,profile=profile,shader_target=catalog.master_target,hardware=True,
                 phases={phase.key for phase in catalog.phases},pass_file=lambda name,raw:parsed(name,raw).document,
                 captured=view_constants(catalog,profile,load))
        from .level import StagePasses
        self.source=weakref.ref(s.sim)
        self.native_fx=s.native_fx
        self.frame=StagePasses(self.mesh,pass_file=parsed)
        self.frame.environment=self.environment
        self.passes=tuple(passes)
        self.gpu_pass=None
        if s.native_fx and s.gpu_layers:
            from .native_gpu import GpuPass
            self.gpu_pass=GpuPass(s,self.frame,profile,load)
        self.forward=None
        if s.native_fx and s.sim.fx_programs:
            from .native_fx import Forward
            try:self.forward=Forward(s,self.frame,profile,load)
            except (KeyError,ValueError,RuntimeError) as exc:
                s.fx_errors=[str(exc)[:180]]
    @staticmethod
    def placement(model,d,f):
        return Placement(np.eye(4)[:3],bones=model.palette(d,f)[model.remap,:3])
    def render(self,camera,d,f,focal,s):
        mesh=self.mesh
        w,h=camera.size
        if mesh.size!=camera.size:
            if self.gpu_pass:self.gpu_pass.resize()
            mesh.resize(camera.size)
            self.frame.resize()
        mesh.camera=camera
        for j,m in enumerate(self.models):mesh.place(j,self.placement(m,d,f))
        key=np.array(s.key_light)*[-1,1,-1]
        light=Light(tuple(camera.view[:,:3].T@(key/np.linalg.norm(key))),(4.8*s.exposure,)*3,1.,None,(23,32,43))
        from .native_mesh import select
        select(s,mesh,self.batches,f)
        from . import native_cpu
        native_cpu.select(s,mesh,self.cpu,f)
        self.environment.move(s,mesh)
        self.frame.setup_light(s,camera)
        if s.level:light=self.frame.main_light
        if self.gpu_pass:self.gpu_pass.select(s,f)
        if self.forward:self.forward.select(s,f)
        shown=[]
        self.frame.drawn(light,lambda tex:self.frame.resolve(tex,s,shown))
        checks=self.forward.draws.readbacks() if self.forward else []
        if self.gpu_pass:checks.extend(self.gpu_pass.masks.items())
        capture=self.frame.active and self.frame.capture_mask
        color,raw,*masks=mesh.device.flush([shown[-1],mesh.depth,*(t for i,t in checks),
                                          *([self.frame.actor_depth] if capture else [])])
        if mesh.depth_format!=20 or len(color)!=4*w*h:raise ValueError('RE4 深度或颜色格式不符')
        # RE4 uses reversed Z D32_FLOAT_S8X24. Reconstruct pixels per metre.
        z=np.frombuffer(raw,np.float32,w*h).reshape(h,w)
        if capture:
            prior=np.frombuffer(masks.pop(),np.float32,w*h).reshape(h,w)
            mask=(prior>0)&(prior>=z-1e-6)
            s.actor_mask=mask if s.reverse else mask[:,::-1]
        if not s.reverse:z=z[:,::-1]
        iy,ix=np.nonzero(z>0)
        depth=np.zeros((h,w),np.float32)
        depth[iy,ix]=(z[iy,ix]*(camera.far-camera.near)+camera.near)*(focal/(camera.near*camera.far))
        if s.level or (s.native_fx and (self.forward or self.gpu_pass)):
            rgba=np.frombuffer(color,np.uint8).reshape(h,w,4)
            rgba=(rgba if s.reverse else rgba[:,::-1]).copy()
            rgba[:,:,3]=255
            if s.native_fx and (self.forward or self.gpu_pass):
                s.fx_submitted={i for i,t in checks}
                s.fx_drawn={i for (i,_),mask in zip(checks,masks) if mask.count(0)<len(mask)}
                s.fx_fallback=s.fx_submitted-s.fx_drawn
                s.fx_errors=[error for phase in (self.forward,self.gpu_pass) if phase for error in phase.errors]
            return rgba,depth
        rgba=np.zeros((h,w,4),np.uint8)
        rgba[iy,ix]=np.frombuffer(color,np.uint8).reshape(h,w,4)[iy,ix if s.reverse else w-1-ix]
        rgba[iy,ix,3]=255
        return rgba,depth

def draw_native(s,p,w,h,f,angles):
    assets,d=s.sim.assets,s.sim.driver
    k=2 if getattr(s,'supersample',False) and w*h<1400000 else 1
    camera,focal=camera_for(s,w,h,angles)
    if k>1:
        from dataclasses import replace
        camera=replace(camera,size=(k*w,k*h))
    from .native_room import selected
    a=getattr(assets,'native_actor',None)
    code=selected(s)
    try:
        if a is None or a.environment.code!=code or a.native_fx!=s.native_fx or (a.native_fx and a.source() is not s.sim) or a.overrides is not getattr(s,'overrides',a.overrides) or a.key!=(d.weapon_id,d.has_weapon,bool(d.target)):
            if a is not None:
                a.frame.close()
                a.mesh.close()
                assets.native_actor=None
            assets.native_actor=a=NativeActor(assets,d,f,camera,s)
        rgba,z=a.render(camera,d,f,focal,s)
    except (PartError,RuntimeError,ValueError,OSError) as ex:
        reason=str(ex.refusals[0][1] if isinstance(ex,PartError) else ex)
        if not code:raise ValueError(reason) from None
        # A missing program or unsupported environment permutation should
        # leave the original atlas preview available for this document.
        s.__dict__.setdefault('preview_only',{})[code]=reason[:220]
        s.cpu_submitted.clear()
        s.mesh_submitted.clear()
        return draw_native(s,p,w,h,f,angles)
    if s.level_info.get('room') in getattr(s,'preview_only',{}):
        s.level_info['fallback_reason']=s.preview_only[s.level_info['room']]
    if s.occlude:s.depth=z if k==1 else z.reshape(h,k,w,k).max((1,3))
    p.drawImage(QRectF(0,0,w,h),QImage(rgba.data,k*w,k*h,4*k*w,QImage.Format_RGBA8888_Premultiplied))
