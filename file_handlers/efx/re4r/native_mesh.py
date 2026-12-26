"""Expand rigid GPU mesh particles for an original RE4 DeferredStatic MMTR.

The preview compute stage simulates lifetimes and writes position/tangent
streams. MeshScene then runs the game's material passes, including shadows.
Unsupported permutations keep the existing compatibility renderer.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from file_handlers.mmtr.mesh_render import MeshObject,MeshPart,MeshScene,part_draws
from file_handlers.mmtr.mesh_draw import MeshBuffer,SubmeshRange
from file_handlers.mmtr.engine_buffers import Placement
from file_handlers.mmtr.mmtr_file import parse_drawn_master
from file_handlers.mesh.material_resolver import surface_profile
from file_handlers.mesh.material_shader_preview import preview_material
from file_handlers.mmtr.material_preview import (RANGE_CBV,RANGE_SRV,RANGE_UAV,
    VIEW_DIMENSIONS,_UAV_DIMENSIONS,SHADER_VISIBILITY)
from file_handlers.mmtr.resident import UNORDERED_ACCESS
from file_handlers.mmtr.light_passes import _compiled
from . import gpu

EXPAND="""
struct SourceVertex { float3 p; float3 n; float4 t; float group; };
StructuredBuffer<SourceVertex> vtx:register(t2);
RWStructuredBuffer<float3> positions:register(u0);
RWStructuredBuffer<uint2> directions:register(u1);
uint pack4(float3 v,float w){
    uint4 bytes=uint4(int4(round(clamp(float4(v,w),-1,1)*127.0)))&255u;
    return bytes.x|(bytes.y<<8)|(bytes.z<<16)|(bytes.w<<24);
}
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID){
    uint i=tid.x, stride=(uint)options.y, instance=i/stride;
    uint total,bytes;
    positions.GetDimensions(total,bytes);
    if(i>=total)return;
    SourceVertex x=vtx[i%stride];
    Particle a=rendered[instance];
    bool live=instance<(uint)mode.w&&x.group==a.euler.w&&a.tint.a>.005;
    positions[i]=live?a.head.xyz+rot(x.p*a.wh.xyz*a.head.w,a.euler.xyz):float3(0,0,0);
    directions[i]=uint2(pack4(rot(x.n,a.euler.xyz),0),pack4(rot(x.t.xyz,a.euler.xyz),x.t.w));
}
"""

@lru_cache(1)
def programs():
    code=Path(__file__).with_name('particles.hlsl').read_text(encoding='utf8')
    header=code[:code.index('[numthreads')].replace('RWStructuredBuffer<Particle> outputP:register(u0);','')
    header=header.replace('Texture2D baseTex:register(t2);','')
    return (_compiled(code[:code.index('struct Out')].replace('void step(','void main('),'cs_5_0'),
            _compiled(header+EXPAND,'cs_5_0'))

class ParticleScene(MeshScene):
    streams=None
    def _made_job(self,item,program,*args,**kwargs):
        job,placed=super()._made_job(item,program,*args,**kwargs)
        if not hasattr(self,'stage_programs'):self.stage_programs=set()
        self.stage_programs.add((str(item.purpose),program.name,program.target_index,program.program_index))
        if self.streams and item.owner in self.streams:
            buffers=job['vertex_buffers']
            for semantic,_,_,slot,*rest in job['elements']:
                if semantic.upper() in ('POSITION','NORMAL','TANGENT'):
                    resource=self.streams[item.owner][int(semantic.upper()!='POSITION')]
                    buffers[slot]=(resource,*buffers[slot][1:])
        return job,placed

class Batch:
    def __init__(self,s,index,layer,count,load,catalog,overrides):
        model=layer.model
        self.index=index
        self.count=count
        file=s.sim.assets.models.resource(model.mdf)
        if not file or len(file.materials)!=1:raise ValueError('仅支持单材质 GPU 网格')
        surf=surface_profile(file.materials[0],file.file_version)
        path=surf.mmtr_path
        document=parse_drawn_master(load(path),'RE4',path)
        self.slot=(f'GPU {index:02}',file.materials[0].header.mat_name)
        slot=self.slot
        self.fields=(path,{q.name:tuple(q.values) for q in surf.parameters if 1<=len(q.values)<=4})
        material=preview_material(surf,parameters=lambda:overrides.get(slot,{}))
        passes,_=part_draws(document,material,catalog.master_target,'DeferredStatic',
                            {phase.key for phase in catalog.phases})
        if not passes or passes[0]!='gbuffer' or layer.add:
            raise ValueError('需要单材质 DeferredStatic 不透明通道')
        verts=[];indices=[];uv=[];n=0
        for j,group in enumerate(model.parts):
            for v,ix,_ in group:
                verts.append(np.column_stack((v[:,:3],v[:,5:12],np.full(len(v),j,np.float32))))
                uv.append(v[:,3:5])
                indices.append(ix+n)
                n+=len(v)
        total=n*count
        if not n or total>1500000:raise ValueError('实例顶点超出预算')
        self.n=n
        self.vertices=np.vstack(verts).astype('<f4').tobytes()
        coords=np.vstack(uv).astype('<f2').tobytes()*count
        ix=(np.concatenate(indices)[None,:]+np.arange(count,dtype=np.uint32)[:,None]*n).astype('<u4')
        # MeshScene validates the complete layout. Only static UV/color streams
        # survive unchanged when ParticleScene binds the compute outputs.
        mesh=MeshBuffer({0:(bytes(12*total),12),1:(bytes(8*total),8),2:(coords,4),
                         5:(b'\xff'*(4*total),4)},total,ix.tobytes(),True)
        part=MeshPart(document,material,mesh,SubmeshRange(0,ix.size,0))
        self.obj=MeshObject((part,),Placement(np.eye(4)[:3]),False)
        self.steps=None

    def prepare(self,m,cfg):
        cs,expand=programs()
        dev=m.device.scene
        n=self.count
        total=n*self.n
        self.cfg=dev.buffer(cfg.tobytes(),0,0)
        self.states=dev.buffer(bytes(n*16),0,0)
        particles=dev.buffer(bytes(n*144),UNORDERED_ACCESS,0)
        positions=dev.buffer(bytes(total*12),UNORDERED_ACCESS,0)
        directions=dev.buffer(bytes(total*8),UNORDERED_ACCESS,0)
        verts=dev.buffer(self.vertices,0,0)
        v=SHADER_VISIBILITY['compute']
        def dispatch(shader,count,slot,inputs,outputs):
            tables=[(RANGE_CBV,0,0,1,0,v,((0,self.cfg),)),
                    (RANGE_SRV,slot,0,len(inputs),VIEW_DIMENSIONS['buffer'],v,
                     tuple((i,0,stride,buf) for i,(stride,buf) in enumerate(inputs))),
                    (RANGE_UAV,0,0,len(outputs),_UAV_DIMENSIONS['buffer'],v,
                     tuple((i,0,stride,buf) for i,(stride,buf) in enumerate(outputs)))]
            return dev.dispatch(dict(compute_shader=shader,tables=tables,heap=[],groups=((count+63)//64,1,1)))
        self.steps=(dispatch(cs,n,0,[(16,self.states)],[(144,particles)]),
                    dispatch(expand,total,1,[(144,particles),(44,verts)],[(12,positions),(8,directions)]))
        m.streams[self.owner]=(positions,directions)

    def update(self,m,layer,s,packed,f):
        cfg,life=layer.prepare(s,*m.size,packed,1,f)
        cfg[21,1]=self.n
        m.device.scene.write(self.cfg,cfg.tobytes())
        m.device.scene.write(self.states,life.tobytes().ljust(self.count*16,b'\0'))
        m.device.pending.extend(self.steps)

def register(s,owners,load,catalog,parameters,overrides):
    batches=[]
    for i,g in s.gpu_layers.items():
        if g.kind!=2:continue
        count=max((len(row.get(i,())) for row in s.sim.gpu_frames),default=0)
        if not count:continue
        try:
            batch=Batch(s,i,g,count,load,catalog,overrides)
            parameters[batch.slot]=batch.fields
            batch.owner=len(owners)
            owners.append(batch.obj)
            batches.append(batch)
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            s.sim.fx_failures[i]=str(exc)[:200]
    return batches

def select(s,m,batches,f):
    if not batches:return
    # MeshScene caches jobs even for currently hidden owners. All batches
    # need their final vertex buffer IDs before the first g-buffer build.
    if m.streams is None:
        m.streams={}
        for batch in batches:
            batch.prepare(m,s.gpu_layers[batch.index].cfg)
    hidden=np.zeros(len(m.objects),bool)
    visible=gpu.visible(s,f) if s.native_fx and s.show_effect and s.occlude and s.materials and not s.points else {}
    for batch in batches:
        i=batch.index
        hidden[batch.owner]=True
        packed=visible.get(i)
        if packed is not None and len(packed):
            try:
                batch.update(m,s.gpu_layers[i],s,packed,f)
                hidden[batch.owner]=False
                s.mesh_submitted.add(i)
            except (OSError,ValueError,RuntimeError) as exc:
                s.sim.fx_failures[i]=str(exc)[:200]
    m.hide(hidden)
