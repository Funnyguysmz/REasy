"""Pack RE4 primitive streams for REasy's D3D12 forward phase."""
from functools import lru_cache
from dataclasses import replace
import struct
import numpy as np
from types import SimpleNamespace
from file_handlers.efx.motion.draws import EffectDraw,passes
from file_handlers.efx.motion.rules import motion_rules
from file_handlers.mesh.scene_effects import SceneEffectSource,gather_effects,EffectDraws
from file_handlers.mmtr.pretransform_passes import SystemPrograms
from file_handlers.mmtr.pretransform import SystemProgram
from utils.hash_util import murmur3_hash_ascii

RULE=motion_rules(5965310)
_compute=RULE['draw']['lighting']['compute']
_compute=_compute|dict(pack='systems/shader/primitivecslighting.vsdf',program='PreCalculateLighting',
    zero=_compute['zero']+['ShadowSamplingRotation','AtmosphereParams'],
    none=_compute['none']+['BlueNoise32','IBLCubemapArrayList2SRV','BSPTree','TetraCoordinate',
        'DepthBlocker','IndirectProbe','IBLCubemapBVHSRV','CubemapSRV'])
DRAW=RULE['draw']|{'lighting':RULE['draw']['lighting']|{'compute':_compute}}

def light_args(m,ribbon):
    from file_handlers.efx.motion.draws import lit_head,lighting
    rule=DRAW['lighting']
    mat=struct.pack('<QI',1<<rule['bit'],0)
    return (lit_head if ribbon else lighting)(m,mat,rule)

PACKS=('systems/shader/primitivevfx.vsdf','systems/shader/primitivevfx_1.vsdf')
@lru_cache(1)
def layout():
    from file_handlers.mmtr.profiles import mmtr_profile_for_game
    from .events import original_resource
    p=SystemPrograms(mmtr_profile_for_game('RE4'),lambda name:original_resource(name+'.221007880'))
    src={name:(off,n) for name,off,n in RULE['constant']['members']}
    _,contracts=p.graphics(2,SystemProgram(PACKS[0],'Billboard3D'))
    target=next(b for b in contracts['vertex'].constant_buffers if b.name=='Polygon3DConstant')
    copies=[]
    for v in target.variables:
        if v.name in src:
            off,n=src[v.name]
            copies.append((v.byte_offset,off,min(n,v.byte_size)))
    return target.byte_size,copies

def record(sim,e,i,slots,geometry=None):
    if i in sim.fx_failures:return
    try:_record(sim,e,i,slots,geometry)
    except (ValueError,IndexError,KeyError,TypeError,AttributeError,RuntimeError,StopIteration) as exc:
        sim.fx_failures[i]=str(exc)[:180] or type(exc).__name__

def _record(sim,e,i,slots,geometry):
    layer=sim.layers[i]
    opts=layer['items']
    if 'Distortion' in opts or not e.sequence or not layer['path']:return
    m=e.motion
    if m.unported or m.unbuilt:return
    ribbon=geometry is not None
    prefix='blendTypeParams.' if ribbon else 'blendParam.'
    blend=layer['bb'].get(prefix+'blendType',0)
    if blend not in (0,1):return
    settings=opts.get('ShaderSettings',{})
    name='Ribbon' if ribbon else 'Billboard3D'
    cut=not ribbon and passes(DRAW['cut'],{},m.words)
    if cut:name+='Cutout'
    lit=settings.get('enableLighting',False)
    if lit:name+='Lighting'
    if not settings.get('depthTest',True):name+='DisableTest'
    if layer['blend'] and not cut:name+='TextureBlend'
    if settings.get('softParticleDist',0)<=0:name+='NoSoft'
    if e.stepped:m.constant.current(m.instances,m.engine.final(),e.readings.delta)
    tex=DRAW['texture']
    index=m.words[tex['word']]>>tex['low']&255
    from file_handlers.efx.motion.node import sequence_texture
    entry=sequence_texture(m.constant.uvs,index)
    if not entry or not entry.path:return
    size,copies=layout()
    constant=bytearray(size)
    for dest,src,n in copies:constant[dest:dest+n]=m.constant.data[src:src+n]
    header=struct.pack('<IIQ',0,len(e.particles),0)+m.headers
    if len(header)!=48 or len(constant)!=size:return
    vertices=0 if ribbon else 4
    table=b''
    if cut:
        from file_handlers.efx.motion.draws import drawable,cutout_table
        slots=[slot for slot,_ in drawable(e,DRAW)]
        if not slots:return
        vertices=DRAW['vertices']['1']
        cache=sim.__dict__.setdefault('_re4_cutouts',{})
        uvs=m.constant.uvs
        if id(uvs) not in cache:
            table=cutout_table(uvs)
            cache[id(uvs)]=(uvs,table if np.isfinite(np.frombuffer(table,'<f4')).all() else b'')
        table=cache[id(uvs)][1]
        if not table:return
    alpha=[e.particles[j].alpha for j in slots]
    if ribbon:
        instances,indices,lights=geometry
    else:
        words=m.words
        flip=next(test for kind,test in DRAW['flips'] if passes(kind,{},words))
        flags=sum(int(passes(test,{},words))<<j for j,test in enumerate((DRAW['life'],flip,DRAW['mirror'],DRAW['oriented'])))
        instances,lights=m.engine.billboards(slots,alpha,flags,light_args(m,False) if lit else None)
        indices=b''
    if not instances:return
    columns=m.vertices(slots,alpha,e.sequence,ribbon)
    pack=PACKS[int(ribbon)]+(ADDITIVE if blend==1 else '')
    draw=EffectDraw(i,pack,murmur3_hash_ascii(name),vertices,instances,bytes(constant),
        columns,header,(('primTex',entry.path),),table,lights,None,indices=indices,stride=48 if ribbon else 0,sub=16)
    sim.fx_stream[-1].append(draw)
    sim.fx_programs[i]=name

# Some RE4 material permutations submit valid draws but leave the HDR target
# unchanged. Test actual output per draw on the GPU instead of guessing from
# texture names or forcing opaque alpha. Read one R8 value per 16x16 tile.
COVERAGE="""
Texture2D<float4> prev : register(t0);
Texture2D<float4> current : register(t1);
float main(float4 pos:SV_Position):SV_Target {
    int2 base=int2(pos.xy)*16;
    float change=0;
    [loop]for(int y=0;y<16;y++) {
        [unroll]for(int x=0;x<16;x++) {
            int2 p=base+int2(x,y);
            change=max(change,dot(abs(prev[p].rgb-current[p].rgb),float3(1,1,1)));
        }
    }
    return change>0.0001?1:0;
}
"""

class MeasuredDraws(EffectDraws):
    def _made(self,kind,precalc=False,prepass=False):
        steps=super()._made(kind,precalc,prepass)
        if not steps or precalc or prepass:return steps
        frame=self.lit
        form,target=frame.phase_targets(self.number)[0]
        if not hasattr(frame,'masks'):
            frame.masks={}
            frame.prior=frame.device.texture(form,frame.scene.size,0)
        if kind not in frame.masks:
            from file_handlers.mmtr.light_passes import RENDER_TARGET
            small=tuple((x+15)//16 for x in frame.scene.size)
            mask=frame.device.texture(61,small,RENDER_TARGET)
            after=frame.fullscreen(COVERAGE,[(form,frame.prior),(form,target)],(61,mask),small)
            frame.masks[kind]=(mask,after)
        return [frame.device.copy(frame.prior,target),*steps,frame.masks[kind][1]]

    def readbacks(self):
        return [(v.track,self.lit.masks[k][0]) for k,v in self._current().items() if self._steps.get(k)]

# Keep the blend permutation in the draw key, never in the file resolver.
ADDITIVE='#add'

class PrimitivePrograms(SystemPrograms):
    def document(self,file):
        return super().document(file.removesuffix(ADDITIVE))

    def graphics(self,target,system):
        if not system.file or not system.file.endswith(ADDITIVE):
            return super().graphics(target,system)
        base=SystemProgram(system.file.removesuffix(ADDITIVE),system.name)
        program,contracts=super().graphics(target,base)
        # RE4 emits premultiplied RGB. Preserve destination colour and alpha
        # for additive sprites, without changing the auxiliary render targets.
        state=program.blend_state
        colour,*other=state.render_targets
        colour=replace(colour,destination_blend_id=2,destination_blend='one',
                       destination_alpha_blend_id=2,destination_alpha_blend='one')
        return replace(program,blend_state=replace(state,render_targets=(colour,*other))),contracts

class Forward:
    def __init__(self,s,frame,profile,load):
        self.stream=s.sim.fx_stream
        self.values=SimpleNamespace(now={'re4':-1})
        self.errors=[]
        def resolve(path):
            data=load(path.removesuffix(ADDITIVE))
            return (path,data) if data else None
        self.fx=SceneEffectSource('re4','RE4',list(self.stream),DRAW,resolve)
        self.gathered,reason=gather_effects((self.fx,),'RE4',{})
        if reason:raise ValueError(reason)
        self.draws=MeasuredDraws(frame,self.gathered,PrimitivePrograms(profile,load),self.values,self.errors.append)
    def select(self,s,f):
        self.values.now['re4']=f if s.native_fx and s.show_effect and s.occlude and not s.points else -1
        self.draws._now=None
        self.fx.frames[f]=[x for x in self.stream[f] if s.visible(x.track)
                           and (not x.stride or s.ribbons)
                           and (s.physical or not x.stride or not x.pack.endswith(ADDITIVE))]
