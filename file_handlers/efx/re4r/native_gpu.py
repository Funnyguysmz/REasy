"""Bridge REasy lifetime batches to RE4 BillboardShader / RibbonShader pixel programs.
The simulation and vertex expansion remain preview shaders. Shader payloads are loaded from the local PAK.
"""
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import numpy as np
from file_handlers.mesh.scene_effects import (EffectPhase, Source, program_states, _UAV_DIMENSIONS,
    RANGE_CBV,RANGE_SRV,RANGE_UAV,SHADER_VISIBILITY,VIEW_DIMENSIONS,UNORDERED_ACCESS)
from file_handlers.mmtr.light_passes import _compiled,RENDER_TARGET
from file_handlers.mmtr.pretransform import SystemProgram
from file_handlers.mmtr.pretransform_passes import SystemPrograms
from file_handlers.mmtr import material_preview as lp
from .native_fx import DRAW,COVERAGE
from . import gpu

ADAPTER="""
cbuffer Camera:register(b1){row_major float4x4 view;row_major float4x4 proj;float4 light;};
struct Forward {
 float4 pos:SV_Position;float4 c:Color;float3 l:LightColor;
 float4 uv:Generic0;float4 data:Generic1;nointerpolation uint4 flags:Generic2;
 float4 fog:FogParam;float4 fade:AlphaCorrection;float4 crop:TexCoord1;
 nointerpolation uint3 rgb:RgbItem;float channel:TexelChannelOperator;
};
Forward main(uint vi:SV_VertexID,uint inst:SV_InstanceID){
 Particle a=rendered[inst];Forward o=(Forward)0;
 uint i=vi%6;
 float2 uv=float2(i==1||i==4||i==5,i==2||i==3||i==5);
 float3 p=a.head.xyz;
 float2 off=(uv-.5)*float2(1,-1)*a.wh.xy*a.head.w;
 if(mode.y==1){
    uint segments=clamp((uint)ribbon.z,1u,5u);
    uint j=vi/6+(uint)uv.y;
    p=anchor(a,j);
    float3 d=anchor(a,min(segments,j+1))-anchor(a,j==0?0:j-1);
    float2 tangent=mul(float4(d,0),view).xy;
    uv.y=float(j)/float(segments);
    off=float2(-tangent.y,tangent.x)*rsqrt(max(1e-14,dot(tangent,tangent)))*(uv.x-.5)*a.head.w*(1.-.65*uv.y);
    a.tint.a*=1.-uv.y*.85;
 }else off=rot(float3(off,0),float3(0,0,a.euler.x)).xy;
 float4 v=mul(float4(p,1),view);
 v.xy+=off;
 o.pos=mul(v,proj);
 o.uv=float4(uv,0,0);o.crop=frames[clamp((int)a.wh.w,0,255)];
 o.data=float4(1,1,1,0);o.fog=float4(0,0,0,1);
 o.fade=float4(0,1,0,0);o.l=light.rgb;
 o.c=float4(a.tint.rgb*surface.x,a.tint.a);
 if(inst>=(uint)mode.w)o.pos=float4(2,2,2,1);
 return o;
}
"""
@lru_cache(1)
def shaders():
    s=Path(__file__).with_name('particles.hlsl').read_text(encoding='utf8')
    cs=s[:s.index('struct Out')].replace('void step(','void main(')
    vs=s[:s.index('[numthreads')]+s[s.index('float3 anchor'):s.index('Out vs(')]+ADAPTER
    import subprocess,tempfile,os,shutil
    root=Path(os.environ.get('ProgramFiles(x86)','C:/Program Files (x86)'))/'Windows Kits/10/bin'
    compiler=next(iter(sorted(root.glob('*/x64/dxc.exe'),reverse=True)),None) or shutil.which('dxc')
    if not compiler:raise ValueError('RE4 GPU 像素着色器需要 Windows SDK 的 dxc.exe')
    build=Path(__file__).resolve().parents[3]/'build'
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        path=Path(tmp)/'expand.hlsl'
        path.write_text(vs,encoding='utf8')
        out=path.with_suffix('.dxil')
        run=subprocess.run([compiler,'-T','vs_6_6','-E','main','-Fo',out,path],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if run.returncode:raise ValueError(run.stderr.decode(errors='replace')[:260])
        return _compiled(cs,'cs_5_0'),out.read_bytes()

class GpuPass(EffectPhase):
    def __init__(self,s,lit,profile,load):
        self.errors=[]
        super().__init__(lit,[SimpleNamespace(source=SimpleNamespace(rule=DRAW))],SystemPrograms(profile,load),None,self.errors.append)
        self.limits={i:max((len(b.get(i,())) for b in s.sim.gpu_frames),default=0)
                     for i,g in s.gpu_layers.items() if g.kind in (0,1)}
        self.resources={}
        self.owned=[]
        self.sub=None
        self.previous=None
        self.now={}
        self.masks={}
        lit.add(self.at,self.jobs,segment=16,keyed=True)
    def resize(self):
        if self.owned:self.lit.device.release(self.owned)
        self.owned.clear()
        self.resources.clear()
        self.sub=self.previous=None

    def select(self,s,f):
        self.now={}
        self.masks={}
        if not (s.native_fx and s.show_effect and s.occlude and s.materials and not s.points):return
        for i,b in gpu.visible(s,f).items():
            if len(b) and self.limits.get(i):
                g=s.gpu_layers[i]
                cfg,life=g.prepare(s,*self.lit.scene.size,b,1,f)
                self.now[i]=(g,cfg,life)
    def jobs(self):
        out=[]
        for i,(g,cfg,life) in self.now.items():
            key=(i,self.lit.scene.size)
            try:
                if key not in self.resources:self.resources[key]=self.build(i,g,cfg)
                if not self.resources[key]:continue
                jobs,buf,states,mask=self.resources[key]
                dev=self.lit.device.scene
                dev.write(buf,cfg.tobytes())
                dev.write(states,life.tobytes().ljust(16*self.limits[i],b'\0'))
                self.masks[i]=mask
                out.append((100+i,jobs))
            except (RuntimeError,ValueError,KeyError,TypeError,OSError) as err:
                self.resources[key]=None
                self.errors.append(f'GPU {i}: {err}'[:280])
        return out
    def build(self,i,g,cfg):
        lit=self.lit
        dev=lit.device
        n=self.limits[i]
        cs,vs=shaders()
        buf=dev.scene.buffer(cfg.tobytes(),0,0)
        states=dev.scene.buffer(bytes(16*n),0,0)
        particles=dev.scene.buffer(bytes(144*n),UNORDERED_ACCESS,0)
        self.owned.extend((buf,states,particles))
        c,v=SHADER_VISIBILITY['compute'],SHADER_VISIBILITY['vertex']
        tables=[(RANGE_CBV,0,0,1,0,c,((0,buf),)),
                (RANGE_SRV,0,0,1,VIEW_DIMENSIONS['buffer'],c,((0,0,16,states),)),
                (RANGE_UAV,0,0,1,_UAV_DIMENSIONS['buffer'],c,((0,0,144,particles),))]
        compute=dev.scene.dispatch(dict(compute_shader=cs,tables=tables,heap=[],groups=((n+63)//64,1,1)))
        name='Ribbon' if g.kind==1 else 'Billboard'
        model=SystemProgram('systems/shader/vfx/'+name.lower()+'draw.vsdf',name+'Shader')
        program,parts=self.programs.graphics(2,model)
        before=[]
        def buffer(res,b,layout):
            if res.name=='GpuParticleVS':
                a=np.zeros(layout.byte_size//4,'<f4')
                for field in layout.variables:
                    if field.name in ('intensityScale','texEVPow2','evOffsetPow2','lumaScale','scaleByDepthScale'):
                        a[field.byte_offset//4]=1
                    if field.name=='alphaRate':a[field.byte_offset//4]=cfg[18,1]
                    if field.name=='textureFilterAlphaRate':a[field.byte_offset//4]=1
                    if field.name=='textureFilterAlphaHPThreshold':a[field.byte_offset//4]=1e-5
                    if field.name=='softParticleDist':a[field.byte_offset//4]=.001
                return dev.buffer(a.tobytes(),1)
            if lit.gives(res.name):
                return dev.following((id(self),res.name),lambda:lit.engine_block(res.name,layout))
            return dev.buffer(bytes(layout.byte_size),1)
        def texture(stage,res,contract,b):
            if res.name=='ParticleTex':return self._entry(stage,res,contract,before,Source('file',g.path))
            if res.name=='ReadonlyDepth':return self._entry(stage,res,contract,before,Source('depth'))
            if res.name=='WhitePtSrv':return 0,0,0,dev.buffer(np.ones(16,'f').tobytes())
            raise ValueError(res.name)
        tables=self._bound(model,{'pixel':parts['pixel']},{},buffer,texture)
        def camera():
            cam=lit.scene.camera
            return np.float32([*cam.view_matrix().T.ravel(),*cam.projection().ravel(),1,1,1,1]).tobytes()
        lens=dev.following((id(self),'lens'),camera)
        tables.extend([(RANGE_CBV,0,0,2,0,v,((0,buf),(1,lens))),
                       (RANGE_SRV,1,0,1,VIEW_DIMENSIONS['buffer'],v,((0,0,144,particles),))])
        form,target=lit.phase_targets(self.number)[0]
        size=lit.scene.size
        props=program_states(program,2,0)
        if g.add:
            props['blend']=(0,1,[(1,2,2,1,1,2,1,15),props['blend'][2][1]])
        props.update(rasterizer=lp._RASTERIZER,topology=lp._TRIANGLE_LIST)
        k=int(cfg[20,2]) if g.kind==1 else 1
        job=dict(vertex_shader=vs,pixel_shader=bytes(program.shader('pixel').payload),vertex_buffers=[],
                 elements=[],indices=None,draw=(6*k,n,0,0,0),tables=tables,heap=[],**props)
        if self.sub is None:
            self.sub=dev.texture(34,size,RENDER_TARGET)
            self.previous=dev.texture(form,size,0)
            self.owned.extend((self.sub,self.previous))
        sub=self.sub
        steps=lit.scene.target_steps(job,[(form,target),(34,sub)],size,lit.scene.depth)
        small=tuple((x+15)//16 for x in size)
        mask=dev.texture(61,small,RENDER_TARGET)
        self.owned.append(mask)
        prev=self.previous
        end=lit.fullscreen(COVERAGE,[(form,prev),(form,target)],(61,mask),small)
        return [compute,*before,dev.copy(prev,target),*steps,end],buf,states,mask
