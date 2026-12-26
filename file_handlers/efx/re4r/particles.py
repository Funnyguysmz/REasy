"""Adapter for RE4R EFX documents and the REasy master CPU motion evaluator."""
from __future__ import annotations
import copy,sys,os,math,functools,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
import numpy as np
from PIL import Image
from file_handlers.efx.document import EfxDocument
from file_handlers.efx.rules import effect_rules
from file_handlers.efx.motion.rules import motion_rules
from file_handlers.efx.playback.timeline import Timeline,walk
from file_handlers.efx.playback.rules import playback_rules
from file_handlers.uvs.uvs_file import UvsFile
from . import re4_ribbon as ribbon, models, gpu
RE4=3539837
MOTION=5965310
STM=Path(os.environ.get('RE4R_STM',ROOT/'natives/stm'))
KNIFE=ROOT/'natives/stm'
def sample(key):
    return next((p for root in (STM,KNIFE) for p in root.rglob('*'+key+'.efx.3539837')),None)
def rules():
    core=copy.deepcopy(playback_rules(RE4))
    template=playback_rules(MOTION)
    for section,other in template.items():
        if section not in core:
            core[section]=other
        elif isinstance(other,dict):
            for field,value in other.items():
                if section=='formula' and field=='lanes':continue
                core[section].setdefault(field,value)
    core['sequence']['attributes']=[*core['sequence']['attributes'],'rotate']
    core['parts']['draw']=template['parts']['draw']
    core['re4_gpu_preview']=True
    core['version']=MOTION
    return core
@functools.lru_cache(None)
def extra_fields(name):
    fmt=effect_rules(MOTION).items.get(name)
    if not fmt:return {}
    r=fmt.record
    return {k:v for k,v in r.decode(bytes(r.size),0).items() if k not in fmt.derived}
from file_handlers.efx.model import Effect
from .events import EventGraph, original_resource

def prepare(effect, originals=None):
    # Only change private copies. Keep a lookup for native selection of embedded properties.
    if effect.version!=RE4:raise ValueError('需要 EFX 3539837')
    memo={}
    result=copy.deepcopy(effect,memo)
    if originals is not None:
        def remember(effect):
            for source in effect.emitters:
                originals[id(memo[id(source)])]=source
            for action in effect.actions:
                for it in action.items:
                    for v in it.extras.values():
                        if isinstance(v,Effect): remember(v)
        remember(effect)
    _adapt(result)
    return result

def _adapt(result):
    if result.version!=RE4:raise ValueError('需要 EFX 3539837')
    result.version=MOTION
    for row in result.emitters+result.actions+result.fields:
        for item in row.items:
            data=extra_fields(item.type).copy()
            for key in data:
                if item.type=='Noise' and key.endswith('Coef.s'):data[key]=1.
            data.update(item.fields)
            if item.type=='Velocity3DExpression':
                # RE4 stores operator codes under directionX/Y/Z. DD2 uses these keys for angle pairs.
                slots={}
                for key,value in item.fields.items():
                    new=next((p+key for p in ('velocity3D.','velocityCommon.') if p+key in data),None)
                    if new:
                        data[new]=value
                        slots[key]=new
                for axis in 'XYZ':
                    data['direction'+axis]=data['vel3DItem_direction'+axis]
                if 'solvers' in item.extras:
                    item.extras['solvers']={slots.get(k,k):v for k,v in item.extras['solvers'].items()}
            if item.type=='TypeStrainRibbon':
                # This generation has gradient keys but no second blend colour multiplier.
                for ch in 'rgba':data['blendTypeParams.color.'+ch]=255
                data['blendTypeParams.colorRate']=1.
            if item.type=='TypeBillboard2D':
                data['repeatFlags']=0  # viewport tiling is done at composition time
            if item.type=='TypeMesh':
                for field in ('rotation','size'):
                    for idx,axis in enumerate('XYZ'):
                        pair=data[f'{field}[{idx}]']
                        for component,value in zip('sr',pair):
                            data[f'{field}{axis}.{component}']=value
            item.fields=data
            for value in item.extras.values():
                if isinstance(value,Effect):
                    _adapt(value)
        if any(it.type=='TypeBillboard2D' for it in row.items):
            # Stage composes distortion after screen-space particle simulation.
            flat=next(it for it in row.items if it.type=='TypeBillboard2D')
            flat.extras['_screen']={it.type:it.fields|it.extras for it in row.items if it.type in ('TextureFilter','Distortion')}
            row.items=[it for it in row.items if it.type not in ('TextureFilter','Distortion')]
class Assets:
    def __init__(self,source,resolve=None):
        self.source=source
        self.roots=[p for p in source.parents if p.name.lower()=='stm']
        self.fallback=(STM,KNIFE)
        self.resolve=resolve
        self.models=models.Resources(self)
        self.get=functools.lru_cache(256)(self.get)
        self.uv=functools.lru_cache(128)(self.uv)
    def resolve_local(self,path):
        suffix={'mesh':'221108797','mdf2':'32','tex':'143221013','uvs':'7','efx':'3539837'}.get(path.rsplit('.',1)[-1].lower())
        if not suffix:return self.resolve(path) if self.resolve else None
        raw=self.get(path,suffix)
        return (path+'.'+suffix,raw) if raw is not None else None
    def get(self,path,ext):
        path=path.lstrip('@').replace('\\','/').lstrip('/').lower()
        if not path or '..' in path.split('/') or ':' in path:return None
        path=path.removeprefix('natives/stm/')
        if ext=='3539837':
            sibling=self.source.parent/(Path(path).name+'.'+ext)
            if sibling.is_file():return sibling.read_bytes()
        for root in self.roots:
            p=root/(path+'.'+ext)
            if p.is_file():return p.read_bytes()
        if self.resolve:
            found=self.resolve(path)
            if found:return found[1]
        for root in self.fallback:
            p=root/(path+'.'+ext)
            if p.is_file():return p.read_bytes()
        return original_resource(path+'.'+ext)
    def uv(self,path):
        raw=self.get(path,'7')
        if raw:
            u=UvsFile()
            if u.read(raw,7):return u
class Preview(EventGraph,Timeline):
    def __init__(self,doc,assets,frames=180,seed=0,actions=None,arc=False,driver=None,*,stage=None,bindings=None,automatic=False,room_faces=None):
        self.ground_y=stage.world if stage else None
        from .world import combine
        self.collision_solid=combine(stage.solid,getattr(stage,'re4_wall',None)) if stage else None
        self.driver=driver
        if driver:
            arc=False
            actions=driver.actions(actions)
            frames=min(frames,driver.last+1)
        self.assets=assets
        self.layers={}
        self.skipped={}
        self.fx_stream=[]
        self.fx_programs={}
        self.fx_failures={}
        self.frames=[]
        self.strips=[]
        self.meshes=[]
        self.gpu_frames=[]
        self.births={}
        self.sample_id=seed
        self.gpu_budget=18000000
        self.arc=arc
        self.original=doc
        if sum(max(0,it.fields.get('maxParticles',0)) for row in doc.effect.emitters for it in row.items)>20000:
            raise ValueError('发射器容量超过预览限制')
        capacities=[it.fields.get('particleNum',0) for row in doc.effect.emitters for it in row.items if it.type in gpu.KINDS]
        if any(n<0 or n>65536 for n in capacities) or sum(capacities)>250000:
            raise ValueError('GPU 预览容量超限，单层上限 65536，文件上限 250000')
        self.budget=250000
        self.init_events(prepare)
        effect=prepare(doc.effect,self.originals)
        from ..editor.owner import OwnerPath
        from .weapon_motion import joint_of
        self.display_solid=self.collision_solid
        self.room_count=0
        if room_faces is not None:
            import fastparticles
            self.room_count=len(room_faces)//6
            if self.collision_solid is not None:
                existing=np.frombuffer(self.collision_solid.corners(),np.float32).reshape(-1,3)
                room_faces=np.vstack((existing,room_faces))
            self.collision_solid=fastparticles.Solid(room_faces)
            self.ground_y=None
        owner=OwnerPath(stage.owner) if stage and stage.owner else None
        cast=driver.joints if driver else stage.cast()(frames) if stage and stage.cast and stage.cast() else None
        self.bindings={}
        self.missing_joints={}
        self.mirror=bool(stage and stage.mirror)
        if cast:
            known=set(cast.names)
            names={joint_of(c) for c in effect.emitters}-{''}
            weapon_root=driver and driver.has_weapon and names=={'root'}
            for i,c in enumerate(effect.emitters):
                parent=next((it for it in c.items if it.type=='ParentOptions'),None)
                if not parent:continue
                joint=joint_of(c)
                if driver and not automatic:
                    joint={'root':'@weapon','tip':'@tip'}.get(driver.anchor,driver.anchor) if driver.has_weapon else driver.anchor
                elif joint=='root' and weapon_root:joint='@weapon'
                if automatic and getattr(driver,'target',None) and joint in ('Head','Neck_1') and names<={'Head','Neck_1'}:
                    joint='CHC0/'+joint
                chosen=(bindings or {}).get(id(self.originals[id(c)]),joint)
                if chosen and chosen not in known:
                    self.missing_joints[i]=chosen
                    chosen=''
                if chosen:self.bindings[i]=chosen
                parent.extras['jointName']=chosen
        super().__init__(effect,rules(),files=self.load_child,sample=seed,limit=frames,actions=actions,uvs=assets.uv,
            motion=motion_rules(MOTION),resources=assets.models.resource,found=assets.models.found,
            owner=driver or (ribbon.swing if arc else owner),joints=cast,mirror=self.mirror,
            world=self.ground_y,solid=self.collision_solid,camera=stage.camera if stage else None)
        if driver:
            while len(self.frames)<frames:
                self.frames.append([])
                self.fx_stream.append([])
                self.meshes.append({})
                self.gpu_frames.append({})
                self.strips.append({})
        from file_handlers.efx.playback.timeline import tracked
        for t in tracked(self.tracks):
            t.container=self.originals.get(id(t.container),t.container)
        self.last_frame_count=len(self.frames)
    def advance(self,now):
        self.fx_stream.append([])
        more=super().advance(now)
        gpu_batch={}
        self.gpu_frames.append(gpu_batch)
        rows=[]
        self.frames.append(rows)
        strips={}
        self.strips.append(strips)
        batches={}
        self.meshes.append(batches)
        for run,i in self.active_runs(self.effect_run,now):
            t,e=run.track,run.emitter
            if i in self.skipped:continue
            if i not in self.layers:
                items={x.type:x.fields|x.extras for x in t.container.items}
                kind=next((name for name in ('TypeBillboard3D','TypeBillboard2D','TypeMesh',*ribbon.KINDS,*gpu.KINDS) if name in items),None)
                if kind is None:
                    self.skipped[i]=next((k for k in items if k.startswith('Type')),'Other')
                    continue
                self.record_layer(i,t)
                if kind=='TypeBillboard2D':items.update(items[kind].get('_screen',{}))
                if kind=='TypeBillboard2D' and i in self.editable:
                    items[kind]['repeatFlags']=next(x.fields.get('repeatFlags',0) for x in self.editable[i].items if x.type==kind)
                path=items.get('UVSequence',{}).get('path','')
                self.layers[i]=dict(id=i,items=items,name=t.container.name,path=path,kind=kind,bb=items[kind],shadow='Distortion' in items,blend=items.get('UVSequence',{}).get('textureBlend',0))
            if self.layers[i]['kind'] in gpu.KINDS:
                packed=gpu.capture(e.gpu,self.births,i,now)
                if packed is not None:
                    self.gpu_budget-=len(packed)
                    if self.gpu_budget<0:raise ValueError('GPU 预览缓存超限，请缩短时间轴')
                    gpu_batch[i]=packed
                    key=self.bindings.get(i)
                    if self.mirror and key:key=self.joints.partners.get(key,key)
                    pose=e.joints.get(key) if key and e.joints is not None else e.owner
                    if pose is not None:self.gpu_owners[i,now]=pose
                continue
            if not e.drawn or e.motion is None:continue
            layer=self.layers[i]
            if layer['kind']=='TypeMesh':
                batch=models.instances(e)
                if batch:
                    self.budget-=len(batch)
                    if self.budget<0:raise ValueError('模型实例过多，请缩短时间轴')
                    batches.setdefault(i,[]).extend(batch)
                continue
            if layer['kind'] in ribbon.KINDS:
                data=[]
                strip=ribbon.geometry(e,e.motion.rules['draw'],layer['bb'].get('quadPolygonRibbon'),layer['kind'],data)
                if data and self.driver:
                    from .native_fx import record
                    record(self,e,i,*data)
                if strip is not None:
                    self.budget-=len(strip[0])//2
                    if self.budget<0:raise ValueError('条带顶点过多，请缩短时间轴')
                    strips[i]=ribbon.append_strip(strips.get(i),strip)
                continue
            slots=[a for a,p in enumerate(e.particles) if p.alive]
            if not slots:continue
            eng=e.motion.engine
            screen=layer['kind']=='TypeBillboard2D'
            if self.driver and not screen:
                from .native_fx import record
                record(self,e,i,slots)
            if screen:
                packed=eng.billboards2d(slots,[e.particles[j].alpha for j in slots],0)
                flat=np.frombuffer(packed,'<f4').reshape(-1,5)
                xyz=np.column_stack((flat[:,1:3],np.zeros(len(slots))))
            else:xyz=np.frombuffer(eng.world(slots),np.float32).reshape(-1,3)
            uv=e.sequence.tail(slots,False) if e.sequence else None
            for n,a in enumerate(slots):
                r=eng.record(a)
                wh=[r['sizeScalar']*r['size'][j]*r['sizeFix'][j]*(r['sizeMultiplier'][j] if r['useSizeMultiplier'] else 1) for j in range(2)]
                coords=uv[0][n] if uv else (0,0,1,1)
                self.budget-=1
                if self.budget<0:raise ValueError('本次预览粒子过多，请缩短时间轴')
                info=[i,*xyz[n],*wh,r['rotation'][0],*r['color'],e.particles[a].alpha,*coords]
                if uv and self.layers[i]['blend'] and uv[2][n]>0:
                    info.extend([*uv[1][n],uv[2][n]])
                if all(math.isfinite(x) for x in info):rows.append([round(float(x),5) for x in info])
        return more
