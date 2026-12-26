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
    'st43_300': ('cp10_chp2_1',(47.,2.71,-62.)),
    'st47_101': ('cp11_chp1_1',None),
}
SKIES=(None,'st40_200','st40_200','st43_300','st47_101')

def default_angle(code):
    return {'st40_200':math.radians(26),'st43_300':math.pi/3,'st47_101':-.21}.get(code,0.)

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
    yaw=getattr(s,'room_angle',default_angle(code))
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

def terrain_arrays(assets,maps):
    """Repack top BC7 faces from an RE4 16-slice layer set without re-encoding."""
    from .stage import decode
    def array(name,fmt):
        raw=assets.get(maps[name],'143221013')
        if not raw:raise ValueError('缺少地面数组')
        w,h,_,faces,stride,form=struct.unpack_from('<HHHBBI',raw,8)
        if (w,h,faces,form)!=(512,512,16,fmt):raise ValueError('地面数组格式未支持')
        result=np.empty((4,128,4,2048),np.uint8)
        for k in range(16):
            off,pitch,n=struct.unpack_from('<QII',raw,40+k*stride)
            if pitch!=2048 or n!=262144:raise ValueError('地面数组间距错误')
            result[k//4,:,k%4]=np.frombuffer(raw,np.uint8,n,off).reshape(128,2048)
        return result.tobytes()
    splat=decode(assets.get(maps['InputSplatMap'],'143221013')).getchannel('R')
    if splat.size!=(2048,2048):raise ValueError('地面分布图尺寸未支持')
    return splat.tobytes(),array('ALBD',99),array('NormalRoughnessOcclusionMap',98)

@lru_cache(1)
def room_geometry(code):
    from .stage import decode
    from .particles import Assets
    assets=Assets(Path('offline'))
    atlas=Image.new('RGBA',(4096,4096),(110,102,93,255))
    normals=Image.new('RGBA',(4096,4096),(128,128,192,255))
    ground=None
    textures={}
    vertices=[];indices=[];base=0
    ranges=[]
    origin=anchor()[:3,3] if code=='st47_101' else ROOMS.get(code,(None,None))[1]
    report=dict(meshes=0,instances=0,materials=0,missing=[],plain=0,normals=0,terrain=0,
                cutouts=0,redirects=0,overflow=0)
    def tile(mat):
        maps={v.tex_type:v.tex_path for v in mat.textures}
        k=next((maps[x] for x in ('BaseDielectricMap','BaseDielectricMapBase','BaseMetalMap','BaseAlphaMap','ALBD','BaseMap','BaseMetalMapBase') if x in maps),'')
        if not k:return 0
        key=next((maps[t] for t in ('NormalRoughnessCavityMap','NormalRoughnessMap','NormalRoughnessCavityMapBase') if t in maps),None)
        alpha=maps.get('AlphaTranslucentOcclusionSSSMap') if 'alphatest' in mat.header.mmtr_path.lower() else None
        signature=(k,key,alpha)
        if signature in textures:return textures[signature]
        i=1+report.get('atlas',0)
        if i>=256:
            report['overflow']+=1
            textures[signature]=0
            return 0
        try:
            image=decode(assets.get(k,'143221013')).convert('RGBA')
            image.putalpha(255)
            image=image.resize((256,256))
        except (ValueError,OSError,struct.error):
            report['missing'].append(k)
            textures[signature]=0
            return 0
        if alpha:
            try:
                image.putalpha(decode(assets.get(alpha,'143221013')).getchannel('R').resize((256,256)))
                report['cutouts']+=1
            except (ValueError,OSError,struct.error):report['missing'].append(alpha)
        atlas.paste(image,(i%16*256,i//16*256))
        if key:
            try:
                normal=decode(assets.get(key,'143221013')).resize((256,256))
                normals.paste(normal,(i%16*256,i//16*256))
                report['normals']+=1
            except (ValueError,OSError,struct.error):report['missing'].append(key)
        textures[signature]=i
        report['atlas']=i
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
        nearby=origin is not None and any(np.linalg.norm(m[:3,3]-origin)<9 for m in matrices)
        for name,pos,norm,uv,ix in surfaces(mesh,0 if nearby or 'terrain' in path or 'rock' in path else -1):
            material=lookup.get(name)
            if material is None and len(lookup)==1:material=next(iter(lookup.values()))
            if material and 'raytraceingredirecter' in material.header.mmtr_path.lower():
                report['redirects']+=1
                continue
            idx=tile(material) if material else 0
            if not idx:report['plain']+=1
            report['materials']+=1
            data=np.empty((len(pos),9),np.float32)
            data[:,6:8]=uv
            maps={t.tex_type:t.tex_path for t in material.textures} if material else {}
            terrain={'ALBD','InputSplatMap','NormalRoughnessOcclusionMap'}<=maps.keys()
            if terrain and not ground:
                try:
                    ground=terrain_arrays(assets,maps)
                    report['terrain']=16
                except (ValueError,struct.error,OSError):
                    report['missing'].append(maps['ALBD'])
            terrain=terrain and bool(ground)
            data[:,8]=-idx if terrain else idx
            for ordinal,m in enumerate(matrices):
                if abs(np.linalg.det(m[:3,:3]))<1e-10:continue
                data[:,:3]=pos@m[:3,:3].T+m[:3,3]
                data[:,3:6]=norm@np.linalg.inv(m[:3,:3])
                if np.max(abs(data[:,:3]))>10000:continue
                vertices.append(data.copy())
                ranges.append(((path,mdf,ordinal,name),len(ix)))
                indices.append(ix+base)
                base+=len(pos)
    report.update(_ranges=ranges,atlas=sum(i!=0 for i in textures.values()),vertices=base,triangles=sum(map(len,indices))//3)
    if not vertices:raise ValueError('关卡未找到可绘制的静态模型 '+code)
    return np.vstack(vertices).tobytes(),np.concatenate(indices).astype('<u4').tobytes(),atlas.tobytes(),report,normals.tobytes(),ground

def nearby_faces(s,radius=4.5):
    """Extract a local double-sided collision surface from visible LOD triangles."""
    code=room_code(s)
    if not code:return
    v,i,*_=room_geometry(code)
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
        # Each face occupies 256 + 128 + 64 + 32 + 16 texels in a 512-wide slot.
        # Strip D3D row padding from the two lowest mips.
        grid=np.zeros((384,2048),np.uint8)
        try:
            for face in range(6):
                for level in range(5):
                    off,pitch,size=struct.unpack_from('<QII',raw,40+80*face+16*level)
                    w=256>>level
                    if pitch<4*w or size!=pitch*(w//4):raise ValueError('反射贴图间距错误')
                    x=4*(512-2*w)
                    y=face*64
                    grid[y:y+w//4,x:x+4*w]=np.frombuffer(raw,np.uint8,size,off).reshape(-1,pitch)[:,:4*w]
        except (ValueError,struct.error):continue
        tiles.append(grid)
        accepted.append((pos,path))
    pixels=np.zeros((max(1,(len(tiles)+3)//4),384,4,2048),np.uint8)
    for i,tile in enumerate(tiles):pixels[i//4,:,i%4]=tile
    return accepted,(2048,len(pixels)*1536),pixels.tobytes()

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
int2 tileOrigin(int i){return int2(i%4*512,i/4*1536);}
float3 envmap(float3 p,float3 r,float rough){
 if(counts.y<1||opts.y==0)return 0;
 float3 a=abs(r);float2 uv;int face;
 if(a.x>=max(a.y,a.z)){uv=float2(-sign(r.x)*r.z,-r.y)/a.x;face=r.x<0?1:0;}
 else if(a.y>a.z){uv=float2(r.x,sign(r.y)*r.z)/a.y;face=r.y<0?3:2;}
 else {uv=float2(sign(r.z)*r.x,-r.y)/a.z;face=r.z<0?5:4;}
 int width=256>>int(round(4*saturate(rough)));
 int2 coord=int2(saturate(uv*.5+.5)*(width-1));
 coord.x+=512-2*width;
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
Texture2D<float4> normalMap:register(t3);
Texture2D<float> distribution:register(t4);
Texture2D<float4> layers:register(t5);
Texture2D<float4> relief:register(t6);
float4 tileAt(Texture2D<float4> tex,int2 base,float2 uv,float width){
 float2 q=frac(uv)*(width-1.01);
 int2 p=base+int2(q);
 return lerp(lerp(tex[p],tex[p+int2(1,0)],frac(q.x)),
             lerp(tex[p+int2(0,1)],tex[p+1],frac(q.x)),frac(q.y));
}
void ground(float2 mask,float2 uv,out float3 color,out float4 nr){
 float2 q=saturate(mask)*2048-.5;
 float2 f=frac(q);
 color=0;nr=0;
 [unroll]for(int k=0;k<4;k++){
   int2 corner=int2(k%2,k/2);
   int id=clamp(int(round(distribution[clamp(int2(floor(q))+corner,0,2047)]*255./16.)),0,15);
   int2 base=int2(id%4,id/4)*512;
   float w=(corner.x?f.x:1-f.x)*(corner.y?f.y:1-f.y);
   color+=w*tileAt(layers,base,uv,512).rgb;
   nr+=w*tileAt(relief,base,uv,512);
 }
}
float4 main(Surface s):SV_Target{
 float3 n=normalize(s.n);float3 v=normalize(eye.xyz-s.xyz);
 if(dot(v,n)<0)n=-n;
 int id=int(abs(round(s.uv.z)));int2 tile=int2(id%16,id/16)*256;
 float2 uv=s.uv.xy;
 if(s.uv.z<0)uv=(abs(n.y)>.7?s.xyz.xz:abs(n.x)>abs(n.z)?s.xyz.zy:s.xyz.xy)*.21;
 float3 a;float4 nr;
 if(s.uv.z<0){
    ground(s.uv.xy,uv,a,nr);
    a*=lerp(.65,1.3,nr.a);
 }else{
    float4 base=tileAt(atlas,tile,uv,256);
    clip(base.a-.45);
    a=base.rgb;
    nr=tileAt(normalMap,tile,uv,256);
 }
 float3 dp1=ddx(s.xyz),dp2=ddy(s.xyz);
 float2 st1=ddx(uv),st2=ddy(uv);
 float3 tangent=(dp1*st2.y-dp2*st1.y)*sign(st1.x*st2.y-st1.y*st2.x);
 tangent-=n*dot(tangent,n);
 if(dot(tangent,tangent)>1e-12){
   tangent=normalize(tangent);
   float2 xy=nr.xy*2-1;
   n=normalize(n+.64*(tangent*xy.x+cross(n,tangent)*xy.y));
 }
 float rough=clamp(nr.z,.08,1.);
 float3 illumination=sky.rgb*(.185+.12*n.y)+sun.w*saturate(dot(n,sun.xyz))+incident(s.xyz,n);
 float3 r=reflect(-v,n);
 float3 spec=opts.y*envmap(s.xyz,r,rough)*(.026+.056*pow(1-saturate(dot(n,v)),4));
 spec*=1.4-rough;
 spec+=pow(saturate(dot(n,normalize(v+sun.xyz))),lerp(96,6,rough))*sun.w*.055;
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
 float3 rgb=(a*illumination*float3(.85,.78,.73)+spec*.52)*vis;
 if(opts.z>0&&opts.w>0){
   // Six samples through the same light-space depth map used by geometry.
   float litFog=0;
   uint w,h;shadow.GetDimensions(w,h);
   [unroll]for(int j=0;j<6;j++){
     float3 p=lerp(eye.xyz,s.xyz,(j+.5)/6);
     float3 l=mul(float4(p,1),shadowVP).xyz;
     float2 uv=l.xy*float2(.5,-.5)+.5;
     if(all(uv>=0)&&all(uv<1)&&l.z>0&&l.z<1)
         litFog+=step(shadow[int2(uv*float2(w,h))],l.z+.001);
   }
   rgb+=sky.rgb*litFog*.012*saturate(1-exp(-opts.z*dist));
 }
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
 float3 spec=envmap(pos,reflect(-v,n),.88)*(.004+.006*pow(1-saturate(dot(n,v)),4));
 return float4(color.rgb+albedo[p].rgb*incident(pos,n)*.55+spec,color.a);
}"""

CASTER=ROOM_CB+"""
Texture2D<float4> atlas:register(t0);
float4 main(Surface s):SV_Target{
 int id=int(round(s.uv.z));
 if(id>0)clip(atlas[int2(id%16,id/16)*256+int2(frac(s.uv.xy)*255)].a-.45);
 return 0;
}"""

class Room:
    def __init__(self,device,code='st47_101',chapter=None,promoted=None):
        self.device=device
        self.code=code
        self.chapter=chapter or ROOMS.get(code,('cp10_chp1_1',))[0]
        v,i,atlas,info,normal,terrain=room_geometry(code)
        self.info=info.copy()
        ranges=self.info.pop('_ranges')
        if promoted:
            # The shared collision mesh remains intact. Only remove index ranges
            # whose surfaces run natively from the fallback and shadow passes.
            sizes=np.array([count for key,count in ranges])
            keep=np.repeat([key not in promoted for key,count in ranges],sizes)
            self.info['replaced_triangles']=int((~keep).sum())//3
            i=np.frombuffer(i,'<u4')[keep].tobytes()
        spots,all_probes=lights(code,self.chapter)
        self.probes,sz,data=cube_atlas(all_probes)
        self.vertex=device.scene.buffer(v,0,0)
        self.index=device.scene.buffer(i or bytes(4),0,0)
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
        self.normal=device.texture(28,(4096,4096),0,normal)
        self.terrain=[device.texture(fmt,(2048,2048),0,data)
                      for fmt,data in zip((61,99,98),terrain or ())]
        self.owned.extend([self.normal,*self.terrain])
        self.steps={}
    def close(self):
        self.device.release(self.owned)
        self.steps.clear()
    def update(self,vp,eye,sun=(.4,.85,.3),gain=1,local=True,probe=True,fog=.023,shadow=None,hue=(1.,.98,.95)):
        self.data=np.float32([*vp.ravel(),*eye,1,*sun,gain,*hue,1,local,probe,fog,shadow is not None,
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
        self.dimensions=(w,h,1/w,1/h)
        key=('actor',target,lit.scene.depth,lit.scratch)
        if key not in self.steps:
            if not hasattr(self,'camera_cb'):
                self.camera_cb=self.device.following(('room-camera',id(self)),lambda:np.float32([*self.inverse,*self.dimensions]).tobytes())
                self.owned.append(self.camera_cb)
            self.steps[key]=lit.fullscreen(ACTOR_LIGHT,[(form,lit.scratch),(95,self.cube),(21,lit.shadow),
                (21,lit.scene.depth),lit.scene.gbuffer_targets()[1]],(form,target),(w,h),(self.constant(),self.camera_cb))
        return self.steps[key]
    def step(self,size,target,depth,shadow=None,*,caster=False):
        key=(size,target,depth,shadow,caster)
        if key in self.steps:return self.steps[key]
        dev=self.device
        w,h=size
        cb=self.constant()
        vs=ROOM_VS.replace('),vp);','),shadowVP);') if caster else ROOM_VS
        ps=CASTER if caster else ROOM_PS
        tables=[(lp.RANGE_CBV,0,0,1,0,0,((0,cb),))]
        if caster:
            tables.append((lp.RANGE_SRV,0,0,1,TEXTURE_2D,lp.SHADER_VISIBILITY['pixel'],((0,29,self.tex),)))
        else:
            entries=[(0,29,self.tex),(1,95,self.cube),(3,28,self.normal)]
            if shadow is not None:entries.append((2,21,shadow))
            entries.extend((4+i,fmt,tex) for i,(fmt,tex) in enumerate(zip((61,99,98),self.terrain)))
            tables.append((lp.RANGE_SRV,0,0,7,TEXTURE_2D,lp.SHADER_VISIBILITY['pixel'],tuple(entries)))
        job=dict(vertex_shader=_compiled(vs,'vs_5_0'),pixel_shader=_compiled(ps,'ps_5_0'),
          vertex_buffers=[(self.vertex,36,0)],elements=[('POSITION',0,6,0,0,0,0),('NORMAL',0,6,0,12,0,0),('TEXCOORD',0,6,0,24,0,0)],
          indices=self.index,index_format=42,topology=lp._TRIANGLE_LIST,draw=(self.n,1,0,0,0),rasterizer=lp._RASTERIZER,
          depth_stencil=(1,1,7,*lp._NO_DEPTH_STENCIL[3:]),blend=(0,0,[lp._UNBLENDED]),heap=[],size=size,tables=tables,
          viewport=(0.,0.,float(w),float(h),0.,1.),scissor=(0,0,w,h),targets=[target],depth=(20,depth))
        self.steps[key]=dev.scene.draw(job)
        return self.steps[key]
