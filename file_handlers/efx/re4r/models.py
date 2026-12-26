"""RE4R CPU mesh resources and live instance stream."""
import functools,struct
import numpy as np
from file_handlers.efx.motion.draws import mesh_options
from file_handlers.efx.rules import effect_rules
from file_handlers.mdf.mdf_file import MdfFile
from file_handlers.mesh.mesh_file import MeshFile

class Resources:
    def __init__(self,assets):
        self.assets=assets
        self.errors={}
        self.repaired={}
        self.resource=functools.lru_cache(96)(self.resource)
        self.geometry=functools.lru_cache(96)(self.geometry)
        self.texture=functools.lru_cache(48)(self.texture)
    def texture(self,path,decode):
        return np.ascontiguousarray(decode(self.assets.get(path,'143221013')),np.uint8)
    def found(self,path):
        return self.resource(path) is not None
    def resource(self,path):
        if not path:return None
        key=path.lstrip('@')
        try:
            if key.lower().endswith('.mesh'):
                raw=self.assets.get(key,'221108797')
                if not raw:raise ValueError('缺少 MESH')
                model=MeshFile()
                model.read(raw,file_version=221108797)
                if not model.meshes or not model.meshes[0].lods:raise ValueError('无 LOD')
                return model
            if key.lower().endswith('.mdf2'):
                raw=self.assets.get(key,'32')
                if not raw:raise ValueError('缺少 MDF2')
                mdf=MdfFile()
                mdf.read(raw,key+'.32')
                if not mdf.materials:raise ValueError('无材质')
                return mdf
        except (ValueError,IndexError,KeyError,struct.error,OSError,OverflowError) as ex:
            self.errors[path]=str(ex)+' · '+key.split('/')[-1]
    def geometry(self,key):
        model=self.resource(key)
        if not model:raise ValueError(self.errors.get(key,'无模型'))
        parts=[]
        for group in model.meshes[0].lods[0].mesh_groups:
            sub=[]
            for s in group.submeshes:
                b=model.mesh_buffer.buffer_payloads[s.buffer_index]
                a,n=s.verts_index_offset,s.vert_count
                if not n or not s.indices_count:continue
                def attr(v,k):
                    result=np.asarray(v,np.float32).reshape(-1,k)[a:a+n]
                    if len(result)!=n:raise ValueError('模型顶点属性不完整')
                    return result
                pos=attr(b.positions,3)
                normal=attr(b.normals,3)
                uv=attr(b.uv0,2) if len(b.uv0) else np.zeros((n,2),np.float32)
                bad=~np.isfinite(uv).all(axis=1)
                if bad.any():
                    # Preserve valid UV seams. Repair only invalid pairs in the preview buffer.
                    uv=uv.copy()
                    good=np.where(~bad)[0]
                    if not len(good):raise ValueError('没有有效 UV 顶点')
                    for j in np.flatnonzero(bad):
                        uv[j]=uv[good[np.argmin(np.sum((pos[good]-pos[j])**2,axis=1))]]
                    self.repaired[key]=self.repaired.get(key,0)+int(bad.sum())
                tang=attr(b.tangents,3) if len(b.tangents) else np.zeros_like(normal)
                sign=np.where(attr(b.tangent_ws,1)>127,-1.,1.) if len(b.tangent_ws) else np.ones((n,1))
                ix=np.ascontiguousarray(b.faces[s.faces_index_offset:s.faces_index_offset+s.indices_count],np.uint32)
                if len(ix)!=s.indices_count or len(ix)%3 or ix.max()>=n:raise ValueError('模型索引越界')
                v=np.ascontiguousarray(np.column_stack((pos,uv,normal,tang,sign)),np.float32)
                if not np.isfinite(v).all():raise ValueError('模型顶点无效')
                sub.append((v,ix,s.material_index))
            parts.append(sub)
        return parts

def instances(e):
    m=e.motion
    if e.parts is None or e.materials is None:return []
    alive=[i for i,p in enumerate(e.particles) if p.alive]
    if not alive:return []
    rule=m.rules['draw']['mesh']
    fields=m.constant.items['TypeMesh']
    word=effect_rules(m.version).items['TypeMesh'].record.word(fields,rule['word'])
    made=m.engine.meshes(alive,[e.particles[i].alpha for i in alive],
        e.parts.state if word>>rule['rowed']&1 else None,word,mesh_options(m,rule),
        struct.unpack('<I',m.tint.data)[0],None)[0]
    held=np.frombuffer(made,'<u4').reshape(-1,rule['lanes']+1)
    if not len(held):return []
    slots=held[:,0].tolist()
    lanes=held[:,1:]
    mat=e.materials
    rgba=lanes[:,rule['colour']].tolist()
    buffer=mat.state.compose(slots,rgba,mat.item[mat.rule['intensity']],mat.emissive())
    stride=len(buffer)//len(slots)
    mode=rule['parts']['cases'].get(str(fields[rule['parts']['field']]))
    batch=[]
    for j,slot in enumerate(slots):
        part=int(e.parts.state.get(slot)[0]) if mode=='part' else int(mode or 0)
        if not 0<=part<e.parts.groups:part=0
        row=lanes[j].view('<f4')
        # Current basis, then translation. Native buffers use row vectors.
        world=np.stack((row[8:11],row[12:15],row[16:19],row[:3]))
        if np.isfinite(world).all():
            batch.append((part,world,rgba[j],buffer[j*stride:(j+1)*stride]))
    return batch

import ctypes as C
from pathlib import Path
from PySide6.QtGui import QImage,QPainter
from PySide6.QtCore import QRectF
_raster=C.CDLL(str(Path(__file__).resolve().parents[3]/'build/re4r/re4_mesh10.dll')).drawmesh
P,I=C.c_void_p,C.c_int
_raster.argtypes=[P,P,I,I,P,I,P,I,P,I,I,P,I,I,P,I]
_raster.restype=I

class Model:
    """First LOD with per-part geometry. All current fixtures use a single MDF material."""
    def __init__(self,assets,fields,decode):
        self.path=fields['meshHandle']
        self.mdf=fields['materialHandle']
        self.parts=assets.models.geometry(self.path)
        file=assets.models.resource(self.mdf)
        if not file:raise ValueError(assets.models.errors.get(self.mdf,'缺少 MDF'))
        if len(file.materials)!=1:raise ValueError('多材质 Mesh')
        mat=file.materials[0]
        self.shader=mat.header.mmtr_path
        self.offsets={x.name:x.param_rel_offset//4 for x in mat.parameters}
        self.maps={tex.tex_type:tex.tex_path for tex in mat.textures}
        def tex(*names):
            path=next((self.maps[n] for n in names if n in self.maps),None)
            if not path:raise ValueError('无 '+names[0])
            return assets.models.texture(path,decode)
        colors=('BaseMetalMap','BaseMap','BaseDielectricMap','BaseDielectricMapBase','OutSide_Texture',
                'BaseMetalMap_1','ColorMap','Color_Map','_Texture2D','Base_Tex_A','FakeGlassMap',
                'FootprintsTexture','_Texture2D_1','SoupDetailMap','LoopMask','DynamicTransparentHDR')
        normals=('NormalRoughnessMap','NormalTranslucencyMap','NormalRoughnessCavityMap',
                 'NormalRoughnessCavityMapBase','NormalMap','Normal_Map','Normal_Tex_A',
                 'OutSide_NormalRoughnessMap','NormalRoughnessMap_1','NormalRoughnessMap1',
                 'RippleNormalMap','NormalReflactionMap','Wave_Normal_Texture2DArray')
        self.slot=next((n for n in colors if n in self.maps),None)
        self.alb=tex(*colors)
        self.nrm=tex(*normals) if any(k in self.maps for k in normals) else np.array([[[128,128,255,180]]],np.uint8)
        self.standard=self.slot in ('BaseMetalMap','BaseMetalMap_1')
        self.masked=False
        mask=next((k for k in ('AlphaMap','ShapeMask','Base_Tex_A','FootprintsTexture') if k in self.maps),None)
        if mask:
            alpha=tex(mask)[:,:,0]
            if alpha.shape!=self.alb.shape[:2]:
                from PIL import Image
                alpha=np.asarray(Image.fromarray(alpha).resize(self.alb.shape[1::-1]))
            self.alb=self.alb.copy()
            self.alb[:,:,3]=alpha
            self.masked=True
        if self.slot=='BaseDielectricMapBase' and 'LayerMaskOcclusionMap' in self.maps and 'BaseDielectricMap1' in self.maps:
            from PIL import Image
            blend=Image.fromarray(tex('LayerMaskOcclusionMap')[:,:,0]).resize(self.alb.shape[1::-1])
            top=Image.fromarray(tex('BaseDielectricMap1')).resize(blend.size)
            self.alb=np.ascontiguousarray(Image.composite(top,Image.fromarray(self.alb),blend))
        self.repaired=assets.models.repaired.get(self.path,0)
    def material(self,rgba,buf,frame=0):
        values=np.frombuffer(buf,'<f4')
        def value(k,default):
            j=self.offsets.get(k)
            return float(values[j]) if j is not None and j<len(values) else default
        j=self.offsets.get('ColorParam')
        tint=values[j:j+4] if j is not None and j+4<=len(values) else [(rgba>>b&255)/255 for b in range(0,32,8)]
        uv=[value(k+'_Scale',1) for k in 'UV']+[value(k+'_Offset',0) for k in 'UV']
        if self.slot=='BaseMap':uv[:2]=[value('BaseMapSize',1)]*2
        for j,k in enumerate('UV'):
            uv[j]=value('UVScale_'+k,value(k+'_Scale_Base_A',uv[j]))
            uv[j+2]=value('UVOfs_'+k,uv[j+2])+frame/60*value(k+'_Speed',value(k+'_Speed_Base_A',value('UVScroll_'+k,0)))
        if self.slot=='ColorMap':
            tint=np.array(tint,copy=True)
            tint[3]*=np.clip(1-value('Transparent',.5),.05,1)
        return np.array([*tint,*uv,value('Roughness',1) if self.standard else .4,value('Metallic',0)],np.float32)
    def info(self):
        return '\n'.join([self.path,self.mdf,self.shader,f'{self.slot} · 修复 UV 顶点 {self.repaired}',*self.maps.values()])

def overlay(scene,p,w,h,frame,project,angles):
    if not scene.show_mesh or not scene.sim.meshes:return 0
    batches=scene.sim.meshes[min(frame,len(scene.sim.meshes)-1)]
    cy,sy,cp,sp=angles
    view=np.array([[cy,sy*sp,-sy*cp],[0,cp,sp],[sy,-cy*sp,cy*cp]],np.float32)
    if getattr(scene,'reverse',False):view[:,2]*=-1
    if getattr(scene,'roll',0):
        c,b=np.cos(scene.roll),np.sin(scene.roll)
        view[:,:2]=view[:,:2]@np.array([[c,b],[-b,c]])
    draws=[]
    x,y,right,bottom=w,h,0,0
    count=0
    for i,batch in batches.items():
        if i in getattr(scene,'cpu_submitted',()):continue
        if scene.focus is not None:
            if scene.focus!=i:continue
            batch=batch[:1]
        if i not in scene.models or not scene.visible(i):continue
        model=scene.models[i]
        for part,world,rgba,buf in batch:
            if not 0<=part<len(model.parts):continue
            M=world[:3]
            try:normal=np.linalg.inv(M).T@view
            except np.linalg.LinAlgError:continue
            material=model.material(rgba,buf,frame)
            if not np.isfinite(material).all() or material[3]<=0:continue
            if scene.focus is not None:
                vertices=np.concatenate([v[:,:3] for v,_,_ in model.parts[part]])@M
                lo,hi=vertices.min(0),vertices.max(0)
                pivot=(lo+hi)*.5
                scale=scene.zoom*min(w,h)*.84/max(.00001,float(np.linalg.norm(hi-lo)))
            count+=1
            for geom,ix,_ in model.parts[part]:
                pts=geom[:,:3]@M+world[3]
                if scene.focus is not None:
                    a,b,c=((geom[:,:3]@M-pivot)@view).T
                    q=scale/np.maximum(.2,1+c*scale/(3.6*max(h,1)*scene.zoom))
                    px,py=w*.5+scene.dx+a*q,h*.5+scene.dy-b*q
                else:px,py,q,_=project(*pts.T)
                v=geom.copy()
                v[:,0],v[:,1],v[:,2]=px,py,q
                v[:,5:8]=geom[:,5:8]@normal
                v[:,8:11]=geom[:,8:11]@(M@view)
                if not np.isfinite(v).all():continue
                a,b=np.floor(v[:,:2].min(0)).tolist()
                c,d=np.ceil(v[:,:2].max(0)).tolist()
                if a>=w or b>=h or c<=0 or d<=0:continue
                x,y=min(x,max(0,int(a))),min(y,max(0,int(b)))
                right,bottom=max(right,min(w,int(c))),max(bottom,min(h,int(d)))
                draws.append((v,ix,model,material))
    if not draws or right<=x or bottom<=y:return 0
    factor=2 if (right-x)*(bottom-y)<3000000 else 1
    W,H=(right-x)*factor,(bottom-y)*factor
    if W*H>16000000:return 0
    pixels=np.zeros((H,W,4),np.uint8)
    base=getattr(scene,'depth',None)
    depth=np.zeros((H,W),np.float32) if base is None else base[y:bottom,x:right].repeat(factor,0).repeat(factor,1)
    mode=2 if scene.points else int(not scene.materials)
    for v,ix,m,mat in draws:
        v[:,:2]=(v[:,:2]-(x,y))*factor
        alb,nrm=m.alb,m.nrm
        _raster(pixels.ctypes.data,depth.ctypes.data,W,H,v.ctypes.data,len(v),ix.ctypes.data,len(ix),
                alb.ctypes.data,alb.shape[1],alb.shape[0],nrm.ctypes.data,nrm.shape[1],nrm.shape[0],
                mat.ctypes.data,3 if m.masked and not mode else mode)
    img=QImage(pixels.data,W,H,4*W,QImage.Format_ARGB32_Premultiplied)
    p.drawImage(QRectF(x,y,right-x,bottom-y),img)
    return count
