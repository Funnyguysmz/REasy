"""Read RE4 optimized room instances, terrain, local light and cube probe scenes."""
from functools import lru_cache
from collections import defaultdict
import struct,math,re
from pathlib import Path
import numpy as np
from .events import original_resource

# Code, chapter and a usable ground anchor. Additional SCN IDs use the
# selected sky's chapter and a median prop origin until positioned by hand.
ROOMS={
    'st40_200': ('cp10_chp1_1',(-5.,-.1,0.)),
    'st43_300': ('cp10_chp2_1',(50.,2.75,-61.)),
    'st47_101': ('cp11_chp1_1',None),
}
SKIES=(None,'st40_200','st40_200','st43_300','st47_101')

def room_code(s):
    if not s.level:return None
    return getattr(s,'room_code','st47_101' if s.level==4 else None)

def root_for(code):
    if not re.fullmatch(r'st[0-9]{2}_[0-9]{3}',code):raise ValueError('关卡编号应为 st40_200 这样的格式')
    return '_anotherorder' if code.startswith('st47') else '_chainsaw'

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
    root=root_for(code)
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
    root=root_for(code)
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
    code=room_code(s) or 'st47_101'
    if code=='st47_101':
        spawn=anchor()
    else:
        spawn=np.eye(4)
        point=ROOMS.get(code,(None,None))[1]
        if point is None:
            origins=[m[:3,3] for group in parts(code).values() for m in group]
            if not origins:raise ValueError('关卡没有找到可用的静态模型 '+code)
            point=np.median(origins,axis=0)
        spawn[:3,3]=point
    rot=spawn[:3,:3]
    yaw=getattr(s,'room_angle',-.21 if code=='st47_101' else math.pi/2 if code=='st43_300' else 0.)
    c,b=math.cos(yaw),math.sin(yaw)
    rot=rot@np.array([[c,0,b],[0,1,0],[-b,0,c]])
    origin=spawn[:3,3].copy()+np.asarray(getattr(s,'room_offset',(0,0,.21 if code=='st47_101' else 0.)))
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
    if not vertices:raise ValueError('关卡未找到可绘制的静态模型 '+code)
    return np.vstack(vertices).tobytes(),np.concatenate(indices).astype('<u4').tobytes(),atlas.tobytes(),report

def nearby_faces(s,radius=4.5):
    """Extract a local double-sided collision surface from visible LOD triangles."""
    code=room_code(s)
    if not code:return
    v,i,_,_=room_geometry(code)
    m=room_to_actor(s,0)
    vertices=np.frombuffer(v,np.float32).reshape(-1,9)[:,:3]
    faces=np.frombuffer(i,np.uint32).reshape(-1,3)
    local=vertices@m[:3,:3].T.astype('f')+m[:3,3].astype('f')
    near=[]
    for j in range(0,len(faces),65536):
        t=local[faces[j:j+65536]]
        keep=((t.min(1)<[radius,3.5,radius])&(t.max(1)>[-radius,-1.5,-radius])).all(1)
        if keep.any():near.append(t[keep])
    if not near:return
    t=np.concatenate(near)
    if len(t)>240000:raise ValueError('附近碰撞面过多，请调整场景位置')
    return np.concatenate((t,t[:,::-1])).reshape(-1,3)

def cube_atlas(probes):
    # Four BC6H columns, six faces per row, 32 probes maximum.
    tiles=[]
    accepted=[]
    for pos,path in probes:
        if len(tiles)==32:break
        raw=original_resource(path+'.143221013')
        if not raw or len(raw)<520 or struct.unpack_from('<HHHBBI',raw,8)!=(256,256,1,6,80,95):continue
        offsets=[struct.unpack_from('<QII',raw,40+80*i) for i in range(6)]
        if any(size!=65536 or off+size>len(raw) for off,pitch,size in offsets):continue
        tiles.append(np.frombuffer(b''.join(raw[off:off+size] for off,pitch,size in offsets),np.uint8).reshape(384,1024))
        accepted.append((pos,path))
    pixels=np.zeros((max(1,(len(tiles)+3)//4),384,4,1024),np.uint8)
    for i,tile in enumerate(tiles):pixels[i//4,:,i%4]=tile
    return accepted,(1024,len(pixels)*1536),pixels.tobytes()

ROOM_CB="""
cbuffer Room:register(b0){
 row_major float4x4 vp;
 float4 eye; float4 sun; float4 sky; float4 opts;
 float4 counts; float4 probe[32]; float4 lamp[96]; row_major float4x4 shadowVP;
};
struct Surface{float4 pos:SV_Position;float3 xyz:TEXCOORD0;float3 n:TEXCOORD1;float3 uv:TEXCOORD2;};
"""
ROOM_VS=ROOM_CB+"""
Surface main(float3 p:POSITION,float3 n:NORMAL,float3 uv:TEXCOORD0){
 Surface t;t.pos=mul(float4(p,1),vp);t.xyz=p;t.n=n;t.uv=uv;return t;
}"""
ROOM_LIGHT=ROOM_CB+"""
Texture2D<float4> cubeFaces:register(t1);
Texture2D<float> shadow:register(t2);
int2 tileOrigin(int i){return int2(i%4*256,i/4*1536);}
float3 envmap(float3 p,float3 r){
 if(counts.y<1||opts.y==0)return 0;
 float3 a=abs(r);float2 uv;int face;
 if(a.x>=max(a.y,a.z)){uv=float2(-sign(r.x)*r.z,-r.y)/a.x;face=r.x<0?1:0;}
 else if(a.y>a.z){uv=float2(r.x,sign(r.y)*r.z)/a.y;face=r.y<0?3:2;}
 else {uv=float2(sign(r.z)*r.x,-r.y)/a.z;face=r.z<0?5:4;}
 int2 coord=int2(saturate(uv*.5+.5)*255);
 coord.y+=face*256;
 float2 best=1e20; int2 near=0;
 [loop]for(int j=0;j<int(counts.y);j++){
   float d=dot(p-probe[j].xyz,p-probe[j].xyz);
   if(d<best.x){best=float2(d,best.x);near=int2(j,near.x);}
   else if(d<best.y){best.y=d;near.y=j;}
 }
 float t=best.x/max(.001,best.x+best.y);
 return min(2,lerp(cubeFaces[coord+tileOrigin(near.x)].rgb,cubeFaces[coord+tileOrigin(near.y)].rgb,t));
}
float3 incident(float3 xyz,float3 n){
 float3 light=0;
 if(opts.x==0)return 0;
 [loop]for(int i=0;i<int(counts.x);i++){
   float4 pt=lamp[i*3],dir=lamp[i*3+1];
   float3 dr=pt.xyz-xyz;
   float dist=length(dr);
   if(dist>=pt.w)continue;
   float3 l=dr/max(.0001,dist);
   float att=1-dist/pt.w;
   float cone=dir.w<-1?1:smoothstep(dir.w,dir.w+.12,dot(l,dir.xyz));
   light+=lamp[i*3+2].rgb*att*att*cone*saturate(dot(n,l));
 }
 return light;
}
"""
ROOM_PS=ROOM_LIGHT+"""
Texture2D<float4> atlas:register(t0);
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
 float3 illumination=sky.rgb*(.185+.12*n.y)+sun.w*saturate(dot(n,sun.xyz))+incident(s.xyz,n);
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

# Resolve actor lighting in the same room coordinates, before the room
# geometry overwrites depth. The G-buffer provides the actual MMTR albedo.
ACTOR_LIGHT=ROOM_LIGHT+"""
Texture2D<float4> lit:register(t0);
Texture2D<float> depth:register(t3);
Texture2D<float4> albedo:register(t4);
cbuffer Camera:register(b1){row_major float4x4 inv;float4 dims;};
float4 main(float4 xy:SV_Position):SV_Target{
 int2 p=int2(xy.xy);float z=depth[p];
 float4 h=mul(float4(xy.xy*dims.zw*float2(2,-2)+float2(-1,1),z,1),inv);
 float3 pos=h.xyz/h.w;
 float3 n=normalize(cross(ddy(pos),ddx(pos))+float3(1e-9,0,0));
 float3 v=normalize(eye.xyz-pos);
 if(dot(v,n)<0)n=-n;
 float4 color=lit[p];
 if(z<=0)return color;
 float3 spec=envmap(pos,reflect(-v,n))*(.025+.043*pow(1-saturate(dot(n,v)),4));
 return float4(color.rgb+albedo[p].rgb*incident(pos,n)*.55+spec,color.a);
}"""

class Room:
    def __init__(self,device,code='st47_101',chapter=None):
        self.device=device
        self.code=code
        self.chapter=chapter or ROOMS.get(code,('cp10_chp1_1',))[0]
        v,i,atlas,info=room_geometry(code)
        self.info=info.copy()
        spots,all_probes=lights(code,self.chapter)
        self.probes,sz,data=cube_atlas(all_probes)
        self.vertex=device.scene.buffer(v,0,0)
        self.index=device.scene.buffer(i,0,0)
        self.n=len(i)//4
        self.tex=device.texture(29,(4096,4096),0,atlas)
        self.cube=device.texture(95,sz,0,data)
        self.info.update(room=code,spots=min(32,len(spots)),probes=len(self.probes),
                         skipped_lights=max(0,len(spots)-32),skipped_probes=len(all_probes)-len(self.probes))
        self.sources=[]
        for m,k,d in spots[:32]:
            cone=math.cos(math.radians(d['Cone'].value*.5)) if 'Cone' in d else -2.
            self.sources.extend([*m[:3,3],max(.1,d['ReferenceEffectiveRange'].value),*m[:3,2],
                cone,*vec(d['Color'])*d['Intensity'].value,0])
        self.owned=[self.vertex,self.index,self.tex,self.cube]
        self.steps={}
    def close(self):
        self.device.release(self.owned)
        self.steps.clear()
    def update(self,vp,eye,sun=(.4,.85,.3),gain=1,local=True,probe=True,fog=.023,shadow=None):
        self.data=np.float32([*vp.ravel(),*eye,1,*sun,gain,1.,.98,.95,1,local,probe,fog,shadow is not None,
             self.info['spots'],len(self.probes),0,0,*[x for p,t in self.probes for x in (*p,1)],
             *([0.]*(128-len(self.probes)*4)),*self.sources,*([0.]*(384-len(self.sources))),
             *(shadow if shadow is not None else np.eye(4)).ravel()]).tobytes()
        self.inverse=np.linalg.inv(vp).ravel()
    def constant(self):
        if not hasattr(self,'cb'):
            self.cb=self.device.following(('room',id(self)),lambda:self.data)
            self.owned.append(self.cb)
        return self.cb
    def actor(self,lit,form,target):
        w,h=lit.scene.size
        key=('actor',target,lit.scene.depth,lit.scratch)
        if key not in self.steps:
            cam=self.device.following(('room-camera',id(self),w,h),lambda:np.float32([*self.inverse,w,h,1/w,1/h]).tobytes())
            self.owned.append(cam)
            self.steps[key]=lit.fullscreen(ACTOR_LIGHT,[(form,lit.scratch),(95,self.cube),(21,lit.shadow),
                (21,lit.scene.depth),lit.scene.gbuffer_targets()[1]],(form,target),(w,h),(self.constant(),cam))
        return self.steps[key]
    def step(self,size,target,depth,shadow=None,*,caster=False):
        key=(size,target,depth,shadow,caster)
        if key in self.steps:return self.steps[key]
        dev=self.device
        w,h=size
        cb=self.constant()
        vs=ROOM_VS.replace('),vp);','),shadowVP);') if caster else ROOM_VS
        ps='float4 main(float4 p:SV_Position):SV_Target{return 0;}' if caster else ROOM_PS
        tables=[(lp.RANGE_CBV,0,0,1,0,0,((0,cb),))]
        if not caster:
            tables.append((lp.RANGE_SRV,0,0,3,TEXTURE_2D,lp.SHADER_VISIBILITY['pixel'],((0,29,self.tex),(1,95,self.cube))+(((2,21,shadow),) if shadow is not None else ())))
        job=dict(vertex_shader=_compiled(vs,'vs_5_0'),pixel_shader=_compiled(ps,'ps_5_0'),
          vertex_buffers=[(self.vertex,36,0)],elements=[('POSITION',0,6,0,0,0,0),('NORMAL',0,6,0,12,0,0),('TEXCOORD',0,6,0,24,0,0)],
          indices=self.index,index_format=42,topology=lp._TRIANGLE_LIST,draw=(self.n,1,0,0,0),rasterizer=lp._RASTERIZER,
          depth_stencil=(1,1,7,*lp._NO_DEPTH_STENCIL[3:]),blend=(0,0,[lp._UNBLENDED]),heap=[],size=size,tables=tables,
          viewport=(0.,0.,float(w),float(h),0.,1.),scissor=(0,0,w,h),targets=[target],depth=(20,depth))
        self.steps[key]=dev.scene.draw(job)
        return self.steps[key]
