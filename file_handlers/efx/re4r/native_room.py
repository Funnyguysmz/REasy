"""Promote static SCN instances from the atlas to RE4 deferred master materials."""
from pathlib import Path
from collections import Counter
import numpy as np
from file_handlers.mmtr.engine_buffers import Placement
from file_handlers.mmtr.mesh_render import MeshObject,MeshPart,part_draws
from file_handlers.mmtr.mesh_draw import MeshBuffer,SubmeshRange
from file_handlers.mmtr.mmtr_file import parse_drawn_master
from file_handlers.mesh.material_shader_preview import preview_material
from file_handlers.mesh.material_resolver import surface_profile
from .location import parts,room_to_actor,room_code


def selected(s):
    code=room_code(s) if getattr(s,'native_room',False) else None
    return None if code in getattr(s,'preview_only',{}) else code


class Environment:
    def __init__(self,s,owners,load,catalog,parameters,overrides):
        self.code=code=selected(s)
        self.first=len(owners)
        self.instances=[]
        self.promoted=set()
        self.shaders=Counter()
        self.issues={}
        if not code:return
        world=room_to_actor(s,0)
        assets=s.sim.assets
        center=-world[:3,:3].T@world[:3,3]
        candidates=[]
        for (path,mdf),matrices in parts(code).items():
            md=assets.models.resource(mdf)
            if not md or not any(v.header.mmtr_path.lower().split('/')[-1].startswith('env_') for v in md.materials):continue
            mesh=assets.models.resource(path)
            if not mesh or not mesh.meshes or not mesh.meshes[0].lods:continue
            chunks=[np.asarray(b.positions,np.float32).reshape(-1,3) for b in mesh.mesh_buffer.buffer_payloads.values() if len(b.positions)]
            if not chunks:continue
            lo=np.min([p.min(0) for p in chunks],0)
            hi=np.max([p.max(0) for p in chunks],0)
            for j,m in enumerate(matrices):
                if abs(np.linalg.det(m[:3,:3]))<1e-9:continue
                half=np.abs(m[:3,:3])@((hi-lo)/2)
                distance=np.linalg.norm(np.maximum(abs(m[:3,:3]@((hi+lo)/2)+m[:3,3]-center)-half,0))
                if distance>46:continue
                weight=min(22,np.linalg.norm(half))/(distance+1.7)
                candidates.append((-weight,path,mdf,j))
        masters={}
        prepared={}
        phases={phase.key for phase in catalog.phases}
        triangles=0
        draws=0
        for _,path,mdf,j in sorted(candidates):
            if len(self.instances)>=160 or draws>=440:break
            key=(path,mdf)
            if key not in prepared:
                mesh=assets.models.resource(path)
                md=assets.models.resource(mdf)
                lookup={v.header.mat_name.casefold():v for v in md.materials}
                buffers={}
                prepared[key]=[]
                for group in mesh.meshes[0].lods[0].mesh_groups:
                    for sub in group.submeshes:
                        if not sub.vert_count or not sub.indices_count:continue
                        name=mesh.material_names[sub.material_index].casefold()
                        mat=lookup.get(name) or (md.materials[0] if len(md.materials)==1 else None)
                        if not mat:continue
                        master=Path(mat.header.mmtr_path).name
                        if not master.lower().startswith('env_') or any(tag in master.lower() for tag in ('decal','leafsway')):continue
                        try:
                            surf=surface_profile(mat,md.file_version)
                            filename=surf.mmtr_path
                            if filename not in masters:masters[filename]=parse_drawn_master(load(filename),'RE4',filename)
                            doc=masters[filename]
                            slot=('SCN '+Path(mdf).stem,name)
                            material=preview_material(surf,parameters=lambda slot=slot:overrides.get(slot,{}))
                            main,_=part_draws(doc,material,catalog.master_target,'DeferredStatic',phases)
                            if not main or main[0]!='gbuffer':continue
                            k=sub.buffer_index
                            if k not in buffers:buffers[k]=MeshBuffer.from_payload(mesh.mesh_buffer.buffer_payloads[k])
                            part=MeshPart(doc,material,buffers[k],SubmeshRange.from_submesh(sub))
                            values=(filename,{q.name:tuple(q.values) for q in surf.parameters if 1<=len(q.values)<=4})
                            prepared[key].append((name,master,part,slot,values))
                        except (ValueError,KeyError,TypeError,RuntimeError,OSError) as e:
                            self.issues[master]=str(e)[:180]
            group=prepared[key]
            count=sum(part.submesh.count//3 for _,_,part,_,_ in group)
            if not group or triangles+count>1600000 or draws+len(group)>440:continue
            triangles+=count
            draws+=len(group)
            m=parts(code)[key][j]
            self.instances.append(m)
            owners.append(MeshObject(tuple(x[2] for x in group),Placement((world@m)[:3]),False))
            for name,master,part,slot,values in group:
                parameters[slot]=values
                self.shaders[master]+=1
                self.promoted.add((path,mdf,j,name))
        self.triangles=triangles
        self.previous=world

    def move(self,s,mesh):
        if not self.instances:return
        world=room_to_actor(s,0)
        if np.array_equal(world,self.previous):return
        for n,m in enumerate(self.instances):mesh.place(self.first+n,Placement((world@m)[:3]))
        self.previous=world

    def stats(self):
        return dict(native_instances=len(self.instances),native_triangles=getattr(self,'triangles',0),
                    native_masters=dict(self.shaders),material_errors=self.issues)
