"""Read RE4 optimized room instances, terrain, local light and cube probe scenes."""
from functools import lru_cache
from collections import defaultdict
import struct,math
from pathlib import Path
import numpy as np
from .events import original_resource

def vec(v):
    return np.array([v.x,v.y,v.z],float)
def transform(d):
    x,y,z=vec(d['Rotation'])
    w=d['Rotation'].w
    m=np.eye(4)
    m[:3,:3]=np.array([[1-2*y*y-2*z*z,2*x*y-2*z*w,2*x*z+2*y*w],
        [2*x*y+2*z*w,1-2*x*x-2*z*z,2*y*z-2*x*w],[2*x*z-2*y*w,2*y*z+2*x*w,1-2*x*x-2*y*y]])*vec(d['Scale'])
    m[:3,3]=vec(d['Position'])
    return m
def objects(path):
    from file_handlers.rsz.game_registry import game_type_registry
    from file_handlers.rsz.rsz_file import RszFile
    data=original_resource(path+'.scn.20')
    if not data:return
    r=RszFile()
    r.filepath=path+'.scn.20'
    r.game_version='RE4'
    r.type_registry=game_type_registry('RE4')
    r.read(data)
    elems=r.parsed_elements
    mats={}
    for obj in r.gameobjects:
        ids=r.object_table[obj.id:obj.id+obj.component_count+1]
        if len(ids)<2 or 'Position' not in elems[ids[1]]:continue
        m=mats.get(obj.parent_id,np.eye(4))@transform(elems[ids[1]])
        mats[obj.id]=m
        name=elems[ids[0]]['Name'].value.strip(chr(0))
        for j in ids[2:]:
            d=elems[j]
            if 'Enabled' in d and not d['Enabled'].value:continue
            kind=(r.type_registry.get_type_info(r.instance_infos[j].type_id) or {}).get('name','')
            yield name,m,kind,d,elems

def string(d,k):
    return d[k].value.strip(chr(0)).lower()
@lru_cache(5)
def parts(code):
    out=defaultdict(list)
    block=code[:4]
    root='_anotherorder' if code=='st47_101' else '_chainsaw'
    static=root+'/environment/scene/static/'+block+'/'+code+'/'
    for p in [static+'static',static+'enhanced_'+code,root+'/appsystem/scene/optimized/stage/'+block+'/'+code+'/props']:
        for name,m,k,d,elems in objects(p):
            if k=='via.render.Mesh':
                key=string(d,'Mesh'),string(d,'Material')
                if key[0] and 'proxy' not in key[0] and '_occ.' not in key[0]:out[key].append(m)
            elif k=='via.render.CompositeMesh':
                for a,b in d.items():
                    if not hasattr(b,'values') or 'Instance' not in a:continue
                    for g in b.values:
                        group=elems[g.value]
                        if 'Transform' not in group:continue
                        key=string(group,'Mesh'),string(group,'Material')
                        if not key[0] or 'proxy' in key[0]:continue
                        out[key].extend(m@transform(elems[t.value]) for t in group['Transform'].values)
    return out
def surfaces(mesh,lod=-1):
    for g in mesh.meshes[0].lods[lod].mesh_groups:
        for s in g.submeshes:
            if not s.vert_count or not s.indices_count:continue
            b=mesh.mesh_buffer.buffer_payloads[s.buffer_index]
            a=s.verts_index_offset
            def stream(arr,n):
                return np.asarray(arr,np.float32).reshape(-1,n)[a:a+s.vert_count] if len(arr) else np.zeros((s.vert_count,n),np.float32)
            pos=stream(b.positions,3)
            ix=np.asarray(b.faces[s.faces_index_offset:s.faces_index_offset+s.indices_count],np.uint32)
            if len(pos)!=s.vert_count or not len(ix) or ix.max()>=len(pos):continue
            mat=mesh.material_names[s.material_index].casefold()
            yield mat,pos,stream(b.normals,3),np.nan_to_num(stream(b.uv0,2)),ix
def lights(code,chapter):
    root='_anotherorder' if code=='st47_101' else '_chainsaw'
    path=root+'/environment/scene/light/'+code[:4]+'/light_'+code
    local=[];probes=[]
    for p in (path,path+'_'+chapter):
        for name,m,k,d,_ in objects(p):
            if k=='via.render.LocalCubemap':
                tex=string(d,'Cubemap')
                if tex:probes.append((m[:3,3],tex))
            if k in ('via.render.PointLight','via.render.SpotLight','via.render.SphereLight'):
                local.append((m,k,d))
    return local,probes

@lru_cache(1)
def anchor():
    for name,m,k,d,_ in objects('_anotherorder/leveldesign/location/loc47/level_loc47'):
        if k=='chainsaw.Ch1c0z0SpawnParam' and abs(m[2,3]+219.87)<.1:
            return m
    raise ValueError('原版 st47_101 栈道出生点缺失')

def room_to_actor(s,f):
    # Anchor the victim to the SCN spawn once. Do not re-centre on animated bones.
    spawn=anchor()
    rot=spawn[:3,:3]
    yaw=getattr(s,'room_angle',-.21)
    c,b=math.cos(yaw),math.sin(yaw)
    rot=rot@np.array([[c,0,b],[0,1,0],[-b,0,c]])
    origin=spawn[:3,3].copy()+np.asarray(getattr(s,'room_offset',(0,0,.21)))
    if s.sim.driver.target:
        target=s.sim.driver.target
        origin-=rot@(target.world[41,target.index['Hip'],:3,3]*[1,0,1])
    a=np.eye(4)
    a[:3,:3]=rot.T
    a[:3,3]=-rot.T@origin
    return a




from file_handlers.mmtr import material_preview as lp
from file_handlers.mmtr.light_passes import _compiled
from file_handlers.mmtr.resident import Resident,TEXTURE_2D,DEPTH_STENCIL,RENDER_TARGET
from PIL import Image

@lru_cache(1)
def room_geometry(code):
    from .stage import decode
    from .particles import Assets
    assets=Assets(Path('offline'))
    atlas=Image.new('RGBA',(4096,4096),(110,102,93,255))
    textures={'':0}
    vertices=[];indices=[];base=0
    report=dict(meshes=0,instances=0,materials=0,missing=[],plain=0)
    def tile(mat):
        maps={v.tex_type:v.tex_path for v in mat.textures}
        k=next((maps[x] for x in ('BaseDielectricMap','BaseDielectricMapBase','BaseMetalMap','BaseAlphaMap','ALBD','BaseMap','BaseMetalMapBase') if x in maps),'')
        if k in textures:return textures[k]
        try:
            image=decode(assets.get(k,'143221013')).resize((256,256))
        except (ValueError,OSError,struct.error):
            report['missing'].append(k)
            textures[k]=0
            return 0
        i=len(textures)
        if i>=256:raise ValueError('场景预览纹理超过图集容量')
        atlas.paste(image,(i%16*256,i//16*256))
        textures[k]=i
        return i
    for (path,mdf),matrices in parts(code).items():
        mesh=assets.models.resource(path)
        md=assets.models.resource(mdf)
        if mesh is None:
            report['missing'].append(path)
            continue
        lookup={v.header.mat_name.casefold():v for v in md.materials} if md else {}
        report['meshes']+=1
        report['instances']+=len(matrices)
        for name,pos,norm,uv,ix in surfaces(mesh,0 if 'terrain' in path or 'rock' in path else -1):
            material=lookup.get(name)
            if material is None and len(lookup)==1:material=next(iter(lookup.values()))
            idx=tile(material) if material else 0
            if not idx:report['plain']+=1
            report['materials']+=1
            data=np.empty((len(pos),9),np.float32)
            data[:,6:8]=uv
            terrain='terrainv2' in name and 'ALBD' in {t.tex_type for t in material.textures} if material else False
            data[:,8]=-idx if terrain else idx
            for m in matrices:
                if abs(np.linalg.det(m[:3,:3]))<1e-10:continue
                data[:,:3]=pos@m[:3,:3].T+m[:3,3]
                data[:,3:6]=norm@np.linalg.inv(m[:3,:3])
                if np.max(abs(data[:,:3]))>10000:continue
                vertices.append(data.copy())
                indices.append(ix+base)
                base+=len(pos)
    report.update(atlas=sum(i!=0 for i in textures.values()),vertices=base,triangles=sum(map(len,indices))//3)
    return np.vstack(vertices).tobytes(),np.concatenate(indices).astype('<u4').tobytes(),atlas.tobytes(),report

def probe_strip(probes):
    # Bind all faces in order +X,-X,+Y,-Y,+Z,-Z, BC6H data remains HDR.
    out=[]
    for pos,path in probes:
        raw=original_resource(path+'.143221013')
        if struct.unpack_from('<HHHBBI',raw,8)!=(256,256,1,6,80,95):raise ValueError('反射探针格式异常')
        for i in range(6):
            off,pitch,size=struct.unpack_from('<QII',raw,40+80*i)
            out.append(raw[off:off+size])
    return b''.join(out)

ROOM_CB="""
cbuffer Room:register(b0){
 row_major float4x4 vp;
 float4 eye; float4 sun; float4 sky; float4 opts;
 float4 probe[2]; float4 lamp[18]; row_major float4x4 shadowVP;
};
struct Surface{float4 pos:SV_Position;float3 xyz:TEXCOORD0;float3 n:TEXCOORD1;float3 uv:TEXCOORD2;};
"""
ROOM_VS=ROOM_CB+"""
Surface main(float3 p:POSITION,float3 n:NORMAL,float3 uv:TEXCOORD0){
 Surface t;t.pos=mul(float4(p,1),vp);t.xyz=p;t.n=n;t.uv=uv;return t;
}"""
ROOM_PS=ROOM_CB+"""
Texture2D<float4> atlas:register(t0);
Texture2D<float4> cubeFaces:register(t1);
Texture2D<float> shadow:register(t2);
float3 envmap(float3 p,float3 r){
 float3 a=abs(r);float2 uv;int face;
 if(a.x>=max(a.y,a.z)){uv=float2(-sign(r.x)*r.z,-r.y)/a.x;face=r.x<0?1:0;}
 else if(a.y>a.z){uv=float2(r.x,sign(r.y)*r.z)/a.y;face=r.y<0?3:2;}
 else {uv=float2(sign(r.z)*r.x,-r.y)/a.z;face=r.z<0?5:4;}
 int2 coord=int2(saturate(uv*.5+.5)*255);
 coord.y+=face*256;
 float t=saturate(.5+.1*(length(p-probe[0].xyz)-length(p-probe[1].xyz)));
 return min(2,lerp(cubeFaces[coord].rgb,cubeFaces[coord+int2(0,1536)].rgb,t));
}
float4 main(Surface s):SV_Target{
 float3 n=normalize(s.n);float3 v=normalize(eye.xyz-s.xyz);
 if(dot(v,n)<0)n=-n;
 int id=int(abs(round(s.uv.z)));int2 tile=int2(id%16,id/16)*256;
 float2 uv=s.uv.xy;
 if(s.uv.z<0)uv=(abs(n.y)>.7?s.xyz.xz:abs(n.x)>abs(n.z)?s.xyz.zy:s.xyz.xy)*.21;
 float2 q=frac(uv)*254.99;
 int2 p=tile+int2(q);
 float3 a=lerp(lerp(atlas[p].rgb,atlas[p+int2(1,0)].rgb,frac(q.x)),
               lerp(atlas[p+int2(0,1)].rgb,atlas[p+1].rgb,frac(q.x)),frac(q.y));
 float3 illumination=sky.rgb*(.185+.12*n.y)+sun.w*saturate(dot(n,sun.xyz));
 [unroll] for(int i=0;i<6;i++){
    float4 pointL=lamp[i*3],dir=lamp[i*3+1];
    float3 dr=pointL.xyz-s.xyz;
    float3 l=normalize(dr);
    float att=saturate(1-length(dr)/pointL.w);
    float cone=smoothstep(dir.w,dir.w+.12,dot(l,dir.xyz));
    illumination+=opts.x*lamp[i*3+2].rgb*att*att*cone*saturate(dot(n,l));
 }
 float3 r=reflect(-v,n);
 float3 spec=opts.y*envmap(s.xyz,r)*(.026+.056*pow(1-saturate(dot(n,v)),4));
 float dist=length(eye.xyz-s.xyz);
 float haze=1-exp(-max(dist-3,0)*opts.z);
 float3 ql=mul(float4(s.xyz,1),shadowVP).xyz;
 float2 st=ql.xy*float2(.5,-.5)+.5;
 float vis=1;
 if(opts.w>0 && all(st>0)&&all(st<1)&&ql.z>0&&ql.z<1){
   uint w,h;shadow.GetDimensions(w,h);float oc=0;
   [unroll]for(int x=-1;x<=1;x++) [unroll]for(int y=-1;y<=1;y++)
      oc+=step(ql.z+.0005,shadow[int2(st*float2(w,h))+int2(x,y)]);
   vis=1-.57*oc/9;
 }
 float3 rgb=(a*illumination*float3(.72,.56,.45)+spec*.5)*vis;
 return float4(lerp(rgb,sky.rgb*float3(.134,.108,.084),haze),1);
}"""

class Room:
    def __init__(self,device,code='st47_101'):
        self.device=device
        v,i,atlas,info=room_geometry(code)
        self.info=info.copy()
        self.vertex=device.buffer(v)
        self.index=device.buffer(i)
        self.n=len(i)//4
        self.tex=device.texture(29,(4096,4096),0,atlas)
        spots,self.probes=lights(code,'cp11_chp1_1')
        if len(spots)!=6 or len(self.probes)!=2:raise ValueError('st47_101 光源或探针缺失')
        self.cube=device.texture(95,(256,3072),0,probe_strip(self.probes))
        self.info.update(spots=len(spots),probes=len(self.probes))
        self.sources=[]
        for m,k,d in spots:
            self.sources.extend([*m[:3,3],max(.1,d['ReferenceEffectiveRange'].value),*m[:3,2],
                math.cos(math.radians(d['Cone'].value*.5)),*vec(d['Color'])*d['Intensity'].value,0])
        self.key=None
    def update(self,vp,eye,sun=(.4,.85,.3),gain=1,local=True,probe=True,fog=.023,shadow=None):
        self.data=np.float32([*vp.ravel(),*eye,1,*sun,gain,1.,.98,.95,1,local,probe,fog,shadow is not None,
                            *[x for p,t in self.probes for x in (*p,1)],*self.sources,*(shadow if shadow is not None else np.eye(4)).ravel()]).tobytes()
    def step(self,size,target,depth,shadow=None):
        key=size,target,depth,shadow
        if self.key==key:return self.cached
        dev=self.device
        w,h=size
        cb=dev.following(('st47',id(self)),lambda:self.data)
        job=dict(vertex_shader=_compiled(ROOM_VS,'vs_5_0'),pixel_shader=_compiled(ROOM_PS,'ps_5_0'),
          vertex_buffers=[(self.vertex,36,0)],elements=[('POSITION',0,6,0,0,0,0),('NORMAL',0,6,0,12,0,0),('TEXCOORD',0,6,0,24,0,0)],
          indices=self.index,index_format=42,topology=lp._TRIANGLE_LIST,draw=(self.n,1,0,0,0),rasterizer=lp._RASTERIZER,
          depth_stencil=(1,1,7,*lp._NO_DEPTH_STENCIL[3:]),blend=(0,0,[lp._UNBLENDED]),heap=[],size=size,
          tables=[(lp.RANGE_CBV,0,0,1,0,0,((0,cb),)),(lp.RANGE_SRV,0,0,3,TEXTURE_2D,lp.SHADER_VISIBILITY['pixel'],((0,29,self.tex),(1,95,self.cube))+(((2,21,shadow),) if shadow is not None else ()))],
          viewport=(0.,0.,float(w),float(h),0.,1.),scissor=(0,0,w,h),targets=[target],depth=(20,depth))
        self.cached=dev.scene.draw(job)
        self.key=key
        return self.cached
