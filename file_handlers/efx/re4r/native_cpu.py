"""Run RE4 single-material liquid mesh particles with animated MDF parameters."""
from pathlib import Path
import numpy as np
from file_handlers.mmtr.engine_buffers import Placement
from file_handlers.mmtr.mesh_render import MeshObject,MeshPart,part_draws
from file_handlers.mmtr.mesh_draw import MeshBuffer,SubmeshRange
from file_handlers.mmtr.mmtr_file import parse_drawn_master
from file_handlers.mesh.material_resolver import surface_profile
from file_handlers.mesh.material_shader_preview import preview_material

MASTERS={'shader_basic_standard.mmtr','shader_0002_translucencyliquid_00.mmtr'}


class Track:
    def __init__(self,index,model,s,load,catalog,cache):
        self.index=index
        self.count=max(len(b.get(index,())) for b in s.sim.meshes)
        if not 0<self.count<=32:raise ValueError('CPU Mesh 实例超限')
        material=s.sim.assets.models.resource(model.mdf)
        surface=surface_profile(material.materials[0],material.file_version)
        filename=surface.mmtr_path
        if filename not in cache:cache[filename]=parse_drawn_master(load(filename),'RE4',filename)
        doc=cache[filename]
        primary,_=part_draws(doc,preview_material(surface),catalog.master_target,'DeferredStatic',
                             {phase.key for phase in catalog.phases})
        if not primary or primary[0]!='gbuffer':raise ValueError('CPU Mesh 缺少 DeferredStatic')
        self.channels=[(q.name,model.offsets[q.name],len(q.values)) for q in surface.parameters
                       if q.name in model.offsets and 1<=len(q.values)<=4]
        file=s.sim.assets.models.resource(model.path)
        buffers={i:MeshBuffer.from_payload(b) for i,b in file.mesh_buffer.buffer_payloads.items()}
        source=file.meshes[0].lods[0].mesh_groups
        groups=sorted({row[0] for b in s.sim.meshes for row in b.get(index,())})
        self.rows=[]
        if self.count*len(groups)>96:raise ValueError('CPU Mesh 子组超限')
        for j in range(self.count):
            params={}
            preview=preview_material(surface,parameters=lambda params=params:params)
            meshes=[]
            for group in groups:
                for sub in source[group].submeshes:
                    if sub.indices_count and sub.vert_count:
                        meshes.append((group,MeshPart(doc,preview,buffers[sub.buffer_index],SubmeshRange.from_submesh(sub))))
            if not meshes:raise ValueError('空 Mesh')
            obj=MeshObject(tuple(part for _,part in meshes),Placement(np.eye(4)[:3]),False)
            self.rows.append((obj,params,meshes))

    def apply(self,mesh,batch,hidden,left_out):
        for n,(_,params,parts) in enumerate(self.rows):
            owner=self.first+n
            hidden[owner]=True
            if n>=len(batch):continue
            group,world,_,buf=batch[n]
            if abs(np.linalg.det(world[:3]))<1e-10:continue
            data=np.frombuffer(buf,'<f4')
            params.clear()
            for key,offset,size in self.channels:
                if offset+size<=len(data):params[key]=tuple(map(float,data[offset:offset+size]))
            if params.get('ColorParam',(1,1,1,1))[-1]<=0:continue
            hidden[owner]=False
            mesh.place(owner,Placement(world.T.copy()))
            left_out.extend((owner,part) for g,part in parts if g!=group)


def register(s,owners,load,catalog):
    cache={}
    tracks=[]
    for index,model in s.models.items():
        if Path(model.shader).name.casefold() not in MASTERS:continue
        try:
            track=Track(index,model,s,load,catalog,cache)
        except (ValueError,KeyError,TypeError,IndexError,OSError,RuntimeError) as ex:
            s.sim.fx_failures[index]=str(ex)[:180]
            continue
        track.first=len(owners)
        owners.extend(obj for obj,_,_ in track.rows)
        tracks.append(track)
    return tracks


def select(s,m,tracks,f):
    if not tracks:return
    hidden=m._hidden.copy()
    left_out=[]
    enabled=s.native_fx and s.show_effect and s.show_mesh and s.occlude and s.materials and not s.points and s.focus is None
    for track in tracks:
        i=track.index
        batch=s.sim.meshes[f].get(i,()) if enabled and s.visible(i) else ()
        track.apply(m,batch,hidden,left_out)
        if batch and not all(hidden[track.first:track.first+len(batch)]):s.cpu_submitted.add(i)
    m.hide(hidden)
    m.hide_parts(left_out)
