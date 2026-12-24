"""Stage actor from local RE4 MESH, MDF2, TEX and MOT resources. Never modifies assets."""
import ctypes as C
from pathlib import Path
import math
import numpy as np
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor,QImage,QPen,QPainter
from file_handlers.mesh.mesh_file import joint_name
from .weapon_motion import WEAPON

P,I=C.c_void_p,C.c_int
native=C.CDLL(str(Path(__file__).resolve().parents[3]/'build/re4r/re4_actor12.dll'))
native.skin.argtypes=[P,P,I,P,P,I,P,I,P]
native.drawmesh.argtypes=[P,P,I,I,P,I,P,I,P,I,I,P,I,I,P,I,P,I,I]
def pix(*rgba):return np.array([[rgba]],np.uint8)
WHITE=pix(255,255,255,255)
NORMAL=pix(128,128,255,188)

def path(code):
    if code.startswith('em'):
        return f'_chainsaw/character/ch/chc0/chc000/{code[2:]}/00/chc000_{code[2:]}_00'
    if code.startswith('wp'):return WEAPON[12:].split('.mesh')[0].replace('5003',code[2:] or '5003')
    return f'_chainsaw/character/ch/cha0/cha000/{code}/cha000_{code}'

class Part:
    def __init__(self,mesh,sub,geom,mat,tex):
        self.v,self.ix,_=geom
        self.out=np.empty_like(self.v)
        a=sub.verts_index_offset
        sw=mesh.mesh_buffer.buffer_payloads[sub.buffer_index].skin_weights
        def read(b,dtype):
            v=np.asarray(b,dtype).reshape(-1,sw.influence_count)[a:a+len(self.v)]
            if len(v)!=len(self.v):raise ValueError('MESH 权重长度错误')
            return v
        w=read(sw.weights,np.float32)
        if not np.isfinite(w).all() or np.any(w<0) or np.min(w.sum(1))<.01:raise ValueError('MESH 权重无效')
        self.w=np.ascontiguousarray(w/w.sum(1,keepdims=True))
        slots=read(sw.deform_indices,np.uint16)
        remap=np.asarray(mesh.bone_remap_indices,np.uint16)
        self.j=np.ascontiguousarray(remap[np.where(self.w>0,slots,0)])
        self.mat=mat
        self.name=mat.header.mat_name.lower()
        self.master=mat.header.mmtr_path.lower()
        if tex is None:return
        maps={t.tex_type:t.tex_path for t in mat.textures}
        def readtex(keys,default):
            return next((tex(maps[k]) for k in keys if k in maps),default)
        self.alb=readtex(('BaseDielectricMap','BaseShiftMap','BaseMetalMap','BaseAlphaMap'),WHITE)
        self.nt=readtex(('NormalRoughnessMap',),NORMAL)
        self.mask=readtex(('AlphaTranslucentOcclusionCavityMap',),WHITE)
        hair='character_hair.' in self.master
        prop={q.name:q.parameter for q in mat.parameters}
        base=prop.get('BaseColor',(1,1,1))
        self.params=np.array([*base[:3],1,1,1,0,0,prop.get('Roughness',(1,))[0],
                              prop.get('Metallic',(0,))[0],-.55,.65,-.6,1,.32 if hair else .01,hair],np.float32)
        if 'Stitch_NAM' in maps:
            stitch=tex(maps['Stitch_NAM'])
            self.mask=stitch[:,:,[3,1,2,3]].copy(order='C')
            self.mask[:,:,2]=255
            self.nt=stitch
            self.params[:3]=np.array(prop['Stitch_Color'][:3])*prop['Stitch_Brightness'][0]**2
            self.params[4:8]=[prop['Stitch_Scale'][0],1,*[prop[k][0] for k in ('Stitch_U_offset','Stitch_V_offset')]]
            self.params[14]=prop['AlphaTestRef'][0]
        self.skip='invisibleshader' in self.master or self.name in ('eyeao_mat','eyeout_mat','eyewet_mat')
    def skin(self,palette,camera=None):
        if native.skin(self.out.ctypes.data,self.v.ctypes.data,len(self.v),self.j.ctypes.data,
                       self.w.ctypes.data,self.w.shape[1],palette.ctypes.data,len(palette),
                       None if camera is None else camera.ctypes.data)!=len(self.v):raise ValueError('蒙皮矩阵无效')
        return self.out
    def draw(self,pixels,z,mode,light,exposure):
        self.params[10:13]=light
        self.params[13]=exposure
        def tex(t):return t.ctypes.data,t.shape[1],t.shape[0]
        result=native.drawmesh(pixels.ctypes.data,z.ctypes.data,z.shape[1],z.shape[0],
            self.out.ctypes.data,len(self.v),self.ix.ctypes.data,len(self.ix),
            *tex(self.alb),*tex(self.nt),self.params.ctypes.data,mode,*tex(self.mask))
        if result<0:raise ValueError('模型绘制失败')
        return result

class Model:
    def __init__(self,assets,code,tex):
        self.code=code
        m=assets.models.resource(path(code)+'.mesh')
        md=assets.models.resource(path(code)+('_00' if code.startswith('em') else '')+'.mdf2')
        self.mdf=md
        if not m or not md:raise ValueError('角色资源缺失 '+path(code))
        self.names=[joint_name(m,j) for j in range(len(m.bones))]
        self.parents=[b.parent_index for b in m.bones]
        def mats(values):return np.asarray(values,np.float32).reshape(-1,4,4).transpose(0,2,1)
        self.inv=mats(m.inverse_bind_matrices)
        self.rest=mats(m.world_matrices)
        lookup={mat.header.mat_name.casefold():mat for mat in md.materials}
        self.parts=[]
        self.subs=[]
        for g,items in zip(m.meshes[0].lods[0].mesh_groups,assets.models.geometry(path(code)+'.mesh'),strict=True):
            if code=='em00' and g.group_id>=100:continue
            if code=='em10' and g.group_id not in (0,1,3):continue
            subs=[s for s in g.submeshes if s.vert_count and s.indices_count]
            for sub,geom in zip(subs,items,strict=True):
                name=m.names[m.material_indices[sub.material_index]].casefold()
                self.subs.append(sub)
                self.parts.append(Part(m,sub,geom,lookup[name],tex))
            if code.startswith('wp'):break
    def palette(self,d,f):
        if self.code.startswith('wp'):return np.repeat(d.blade[f,None],len(self.names),0)
        # Untracked helpers keep their local bind transforms, hence inherit the
        # nearest keyed ancestor's skin delta. This also binds hair to the head.
        if self.code.startswith("em"):d=d.target
        keys=[]
        for j in range(len(self.names)):
            for _ in self.names:
                if self.names[j] in d.index:break
                j=self.parents[j]
                if j<0:raise ValueError('动作缺少根骨')
            keys.append(j)
        return d.world[f,[d.index[self.names[i]] for i in keys]]@self.inv[keys]

class Actor:
    def __init__(self,assets,number='5003',paired=False):
        self.key=(number,paired)
        from .stage import decode
        cache={}
        self.sources={}
        def tex(key):
            if key not in cache:
                for prefix in ('streaming/',''):
                    try:im=decode(assets.get(prefix+key,'143221013'))
                    except ValueError:continue
                    self.sources[key]=(prefix,im.size)
                    im.thumbnail((2048,2048))
                    cache[key]=np.ascontiguousarray(im,np.uint8)
                    break
                else:raise ValueError('无法解码 '+key)
            return cache[key]
        self.models=[Model(assets,k,tex) for k in ('00','10','20','21','wp'+number)+(('em00','em10','em30','em40') if paired else ())]
    def render(self,s,p,w,h,f,angles,project):
        d=s.sim.driver
        cy,sy,cp,sp=angles
        view=np.eye(4,dtype=np.float32)
        view[:3,:3]=[[cy,0,sy],[sy*sp,cp,-cy*sp],[-sy*cp,sp,cy*cp]]
        if s.roll:
            c,b=math.cos(s.roll),math.sin(s.roll)
            view[:2]=np.array([[c,-b],[b,c]])@view[:2]
        if s.reverse:view[2]*=-1
        view[:3,3]=-view[:3,:3]@[s.pivot_x,s.center,s.pivot_z]
        k=2 if w*h<=850000 else 1
        W,H=w*k,h*k
        camera=np.float32([(w/2+s.dx)*k,(h/2+s.dy)*k,s.zoom*min(h,w*.77)*k/s.span,1/(3.6*s.span)])
        rgba=np.zeros((H,W,4),np.uint8)
        depth=np.zeros((H,W),np.float32)
        mode=2 if s.points else int(not s.materials)
        for model in self.models:
            if model.code.startswith('wp') and not d.has_weapon:continue
            palette=np.ascontiguousarray((view@model.palette(d,f))[:,:3],np.float32)
            for part in model.parts:
                if part.skip:continue
                part.skin(palette,camera)
                part.draw(rgba,depth,mode,s.key_light,s.exposure)
        if s.occlude:
            s.depth=depth if k==1 else depth.reshape(h,k,w,k).max((1,3))/k
        p.drawImage(QRectF(0,0,w,h),QImage(rgba.data,W,H,4*W,QImage.Format_ARGB32_Premultiplied))

def draw(s,p,w,h,f,angles,project):
    d=s.sim.driver
    if not s.rig_visible or w*h>12000000:return
    assets=s.sim.assets
    if s.native_mat and s.materials and not s.points and s.exposure>0:
        from .native_actor import draw_native
        draw_native(s,p,w,h,f,angles)
    else:
        if getattr(getattr(assets,'character',None),'key',None)!=(d.weapon_id,bool(d.target)):
            assets.character=Actor(assets,d.weapon_id,bool(d.target))
        assets.character.render(s,p,w,h,f,angles,project)
    if s.trace and d.has_weapon:
        p.save()
        p.setPen(QPen(QColor('#ffbf63'),1.6))
        for t in range(max(d.first,f-14),min(f,d.stop-1)):
            p.drawLine(QPointF(*project(*d.tips[t])[:2]),QPointF(*project(*d.tips[t+1])[:2]))
        for xyz,color in [(d.tips[f],'#ffba57'),(d.root[f,:3,3],'#58f7d4')]:
            p.setBrush(QColor(color));p.setPen(QPen(QColor('#182635'),1))
            p.drawEllipse(QPointF(*project(*xyz)[:2]),3.6,3.6)
        p.restore()
