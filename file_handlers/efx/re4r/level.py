"""Local RE4 Stage. The two extra passes surround REasy's forward phase."""
from functools import lru_cache
from pathlib import Path
import math,struct
import numpy as np
from file_handlers.mmtr import light_passes as lp
from file_handlers.mmtr.engine_buffers import Camera
from .events import original_resource
from file_handlers.mmtr.material_preview import (SHADER_VISIBILITY, RANGE_CBV, RANGE_SRV,
    _TRIANGLE_LIST, _RASTERIZER, _NO_DEPTH_STENCIL, _UNBLENDED)
from file_handlers.mmtr.resident import TEXTURE_2D, RENDER_TARGET, DEPTH_STENCIL

LEVELS=('1_1','1_3','2_1','1_1')

@lru_cache(3)
def level(n):
    from file_handlers.rsz.game_registry import game_type_registry
    from file_handlers.rsz.rsz_file import RszFile
    def scn(key,kind):
        r=RszFile()
        r.filepath=('_anotherorder/' if n==4 else '_chainsaw/')+'light/scene/'+key+'/'+kind+'_'+key+'.scn.20'
        r.game_version,r.type_registry='RE4',game_type_registry('RE4')
        raw=original_resource(r.filepath)
        if not raw:
            raise ValueError('未找到场景，旧采石场需安装逆命殊途。请检查 RE4R_GAME 和 DLC 资源。' if n==4 else '找不到关卡光照资源，请检查 RE4R_GAME。')
        r.read(raw)
        for j,x in enumerate(r.instance_infos):
            name=(r.type_registry.get_type_info(x.type_id) or {}).get('name','')
            yield name,{k:getattr(v,'value',None) for k,v in r.parsed_elements.get(j,{}).items()}
    if not 1<=n<=len(LEVELS):raise ValueError('未知 RE4 关卡光照')
    key=('cp11_chp' if n==4 else 'cp10_chp')+LEVELS[n-1]
    ibl=next(a for name,a in scn(key,'light') if name=='via.render.IBL' and a['Enabled'])
    path=ibl['IBLTextureResource'].strip('\0').lower()+'.143221013'
    b=original_resource(path)
    if not b:raise ValueError("未找到关卡环境贴图 "+path)
    w,h,_,faces,mip,fmt=struct.unpack_from('<HHHBBI',b,8)
    offset,pitch,length=struct.unpack_from('<QII',b,40)
    if (fmt,faces,pitch,length)!=(95,1,4*w,w*h) or len(b)<offset+length:raise ValueError('IBL 需要 BC6H 全景')
    # Explicit zone selection. Game triggers / blends are not part of the editor.
    items=list(scn(('loc47_' if n==4 else 'loc43_' if n==3 else 'loc40_')+key,'postprocess'))
    def params(name):
        i=next(a['_Param'] for kind,a in items if kind=='chainsaw.posteffect.FilterSetting'+name)
        return items[i][1]
    return path,ibl,(w,h),b[offset:offset+length],params('ToneMapping'),params('SoftBloom'),params('Fog'),next(
        a['Name'].strip('\0') for kind,a in items if kind=='via.GameObject' and a['Name'].lower().startswith('st'))

COMMON="""
cbuffer Scene : register(b0) {
 row_major float4x4 invVP;
 row_major float4x4 shadowVP;
 float4 size; float4 eye; float4 sun; float4 env; float4 fog; float4 bloom; float4 vig; float4 skySH[4];
};
Texture2D<float4> lit : register(t0);
Texture2D<float> depth : register(t1);
float3 world(float2 at,float z) {
 float4 h=mul(float4(at*size.zw*float2(2,-2)+float2(-1,1),z,1),invVP);
 return h.xyz/h.w;
}
"""
PROBE="""
Texture2D<float4> sky : register(t0);
float4 main(float4 pos:SV_Position):SV_Target {
 float3 sum=0;
 for(int y=0;y<64;y+=4)for(int x=0;x<64;x+=4)
 sum+=sky[int2(pos.xy)*64+int2(x,y)].rgb;
 return float4(sum/256,1);
}"""
LIGHT=COMMON+"""
Texture2D<float> shadow : register(t2);
Texture2D<float4> sky : register(t3);
Texture2D<float4> base : register(t4);
float3 ibl(float3 n) {
 float2 uv=float2(frac(atan2(n.x,n.z)*0.15915494+0.5+env.x),acos(clamp(n.y,-1,1))*0.31830989);
 return sky[int2(uv*float2(4095,2047))].rgb*env.y;
}
float visibility(float3 p,float bias) {
 float3 q=mul(float4(p,1),shadowVP).xyz;
 float2 uv=q.xy*float2(0.5,-0.5)+0.5;
 if(env.z==0 || any(uv<=0) || any(uv>=1))return 1;
 float vis=0;
 [unroll] for(int y=-2;y<=2;y++) [unroll] for(int x=-2;x<=2;x++) {
 float d=shadow[int2(uv*size.xy)+int2(x,y)];
 vis+=smoothstep(-.0003,.0003,q.z+bias-d);
 }
 return vis/25;
}
// Estimate local occlusion of incident sky light in world units. Avoid
// dark silhouettes at viewport boundaries and across distant depth layers.
float openSky(int2 pixel,float3 p,float3 n) {
 float pitch=max(1e-4,max(length(ddx(p)),length(ddy(p))));
 float radius=clamp(.56/pitch,2.,size.y*.067);
 float occ=0.;
 [unroll] for(int k=0;k<16;k++) {
   float2 dir=float2(cos(k*2.39996),sin(k*2.39996));
   int2 tap=pixel+int2(round(dir*(k+1)*radius/16.));
   if(any(tap<0)||any(tap>=int2(size.xy)))continue;
   float d=depth[tap];
   if(d<=0)continue;
   float3 delta=world(tap+.5,d)-p;
   float r2=max(1e-7,dot(delta,delta));
   occ+=saturate((dot(delta,n)-.004)*rsqrt(r2)-.08)*saturate(1.-r2/.64);
 }
 return 1.-min(.72,2.*occ/16.);
}
float4 main(float4 pos:SV_Position):SV_Target {
 int2 ij=int2(pos.xy);float z=depth[ij];
 float3 p=world(pos.xy,z),r=normalize(p-eye.xyz);
 float3 n=normalize(cross(ddy(p),ddx(p)));
 if(dot(n,r)>0)n=-n;
 float3 col;
 float ambient=1;
 #ifdef NATIVE_ROOM
 ambient=openSky(ij,p,n);
 #endif
 if(z>0){
   float3 bounce=max(.075,skySH[0].rgb+n.x*skySH[1].rgb+n.y*skySH[2].rgb+n.z*skySH[3].rgb);
   bounce+=env.www;

   float3 albedo=base[ij].rgb;
   float facing=saturate(dot(n,float3(skySH[0].a,skySH[1].a,skySH[2].a)));
   float vis=visibility(p,.0008+.0012*(1-facing));
   float3 litSurface=lit[ij].rgb*(.31+.69*vis);
   #ifdef NATIVE_ROOM
   // Convert the cosine-weighted incident term to diffuse radiance.
   col=litSurface+albedo*bounce*ambient*.31830989;
   #else
   col=litSurface+albedo*bounce*.74;
   #endif
 }else{
   float d=(eye.w-eye.y)/min(-.00001,r.y);
   col=ibl(r)*.38;
   if(r.y<0 && d>0 && eye.w>-999) {
     p=eye.xyz+d*r;
     float vis=visibility(p,.00028);
     float3 ground=(.23*sun.rgb+.074*vis*sun.a)*float3(.83,.77,.68);
     ground*=.75+.25*saturate(3/length(p.xz));
     col=lerp(ground,col,smoothstep(7,42,d));
   }
 }
 float a=min(fog.z,1-exp(-max(0,length(p-eye.xyz)-fog.x)*fog.y*.1));
 return float4(lerp(col,sun.rgb*fog.w,a),1);
}
"""
POST=COMMON+"""
float4 main(float4 pos:SV_Position):SV_Target {
 int2 p=int2(pos.xy);
 float3 c=lit[p].rgb,sum=0,nearby=0;
 [unroll]for(int i=0;i<12;i++) {
   float2 v=float2(cos(i*2.39996),sin(i*2.39996));
   float3 a=lit[clamp(p+int2(round(v*(i+1)*bloom.z)),0,int2(size.xy)-1)].rgb;
   sum+=max(a-bloom.x,0);
   if(i<4)nearby+=lit[clamp(p+int2(round(v)),0,int2(size.xy)-1)].rgb;
 }
 float theta=degrees(atan(length((pos.xy*size.zw-.5)*float2(size.x/size.y,1)*1.02)));
 float fall=1-smoothstep(vig.x,vig.y,theta)*vig.z;
 c+=clamp(c-nearby*.25,-.05,.05)*bloom.w+sum*bloom.y/12;
 return float4(max(c,0)*fall*vig.w,1);
}
"""

class StagePasses(lp.LightPasses):
    active=False
    room=None
    def resolve(self,texture,s,shown):
        grade=bool(s.reference_grade and s.level==4 and getattr(s,'match_camera',False)
                   and self.in_room and self.room.code=='st47_101')
        if not (s.post and (grade or (self.active and self.environment.instances and getattr(s,'supersample',False)))):
            shown.append(texture)
            return []
        if not hasattr(self,'resolved'):
            self.resolved=self.device.texture(28,self.scene.size,RENDER_TARGET)
            self.resolve_steps={}
        key=(texture,grade)
        if key not in self.resolve_steps:
            source=Path(__file__).with_name('quarry_resolve.hlsl').read_text(encoding='utf8')
            if grade:source='#define REFERENCE_GRADE\n'+source
            self.resolve_steps[key]=self.fullscreen(source,[(42,texture),(21,self.scene.depth)],(28,self.resolved),self.scene.size)
        shown.append(self.resolved)
        return [self.resolve_steps[key]]

    def resize(self):
        if hasattr(self,'resolved'):
            self.device.release([self.resolved])
            del self.resolved,self.resolve_steps
        if self.room:self.room.steps.clear()
        if hasattr(self,'scratch'):
            self.device.release([self.scratch,self.shadow,self.actor_depth])
            del self.scratch
        if hasattr(self,'masks'):
            self.device.release([self.prior,*(mask for mask,_ in self.masks.values())])
            del self.masks
        super().resize()
    def fullscreen(self,source,reads,target,size,cb=None):
        w,h=size
        buffers=cb if isinstance(cb,tuple) else (cb,)
        tables=[] if cb is None else [(RANGE_CBV,0,0,len(buffers),0,0,tuple(enumerate(buffers)))]
        tables.append((RANGE_SRV,0,0,len(reads),TEXTURE_2D,SHADER_VISIBILITY['pixel'],
                       tuple((i,*v) for i,v in enumerate(reads))))
        return self.device.scene.draw({
            "vertex_shader":lp._compiled(lp._BEHIND_VERTEX,'vs_5_0'),"pixel_shader":lp._compiled(source,'ps_5_0'),
            "vertex_buffers":[],"elements":[],"indices":None,"topology":_TRIANGLE_LIST,
            "draw":(3,1,0,0,0),"rasterizer":_RASTERIZER,"depth_stencil":_NO_DEPTH_STENCIL,
            "blend":(0,0,[_UNBLENDED]),"heap":[],"size":size,"tables":tables,
            "viewport":(0.,0.,float(w),float(h),0.,1.),"scissor":(0,0,w,h),"targets":[target],"depth":None})
    def setup_light(self,s,camera):
        from .location import room_code,ROOMS,SKIES
        code=room_code(s)
        self.in_room=bool(code)
        self.capture_mask=getattr(s,'capture_mask',False)
        s.level_info={}
        chapter='cp11_chp1_1' if code and code.startswith('st47') else 'cp10_chp'+LEVELS[s.level-1]
        if code in ROOMS and code!=SKIES[s.level]:chapter=ROOMS[code][0]
        if self.room and (self.room.code!=code or self.room.chapter!=chapter):
            self.room.close()
            self.room=None
        self.active=bool(s.level)
        if not self.active:return
        m=self.scene
        device=self.device
        w,h=m.size
        if not hasattr(self,'scratch'):
            self.extra={}
            self.scratch=device.texture(self.phase_targets(1)[0][0],m.size,RENDER_TARGET)
            self.shadow=device.texture(m.depth_resource_format,m.size,DEPTH_STENCIL)
            self.actor_depth=device.texture(m.depth_resource_format,m.size,0)
        if not hasattr(self,'skies'):self.skies={}
        path,a,sz,data,t,b,fo,zone=level(s.level)
        if s.level not in self.skies:
            if sz!=(4096,2048):raise ValueError('IBL 分辨率不匹配')
            tex=device.texture(95,sz,0,data)
            probe=device.texture(2,(64,32),RENDER_TARGET)
            device.pending.append(self.fullscreen(PROBE,[(95,tex)],(2,probe),(64,32)))
            sky=np.frombuffer(device.flush([probe])[0],np.float32).reshape(32,64,4)[:,:,:3]
            device.release([probe])
            self.skies[s.level]=tex,sky
        self.sky,sky=self.skies[s.level]
        rotation=a['Rotation']/360
        y,x=np.unravel_index(np.argmax(sky[2:15].sum(2)),(13,64))
        phi=((x+.5)/64-.5-rotation)*math.tau
        alt=max(.42,(.5-(y+2.5)/32)*math.pi)
        L=np.array([math.sin(phi)*math.cos(alt),math.sin(alt),math.cos(phi)*math.cos(alt)])
        X=np.cross([0,1,0],L)
        X/=np.linalg.norm(X)
        R=np.array([X,np.cross(L,X),L])
        pivot=np.array([s.pivot_x,.85,s.pivot_z])
        shadow=Camera(np.column_stack([R,-R@pivot-[0,0,6]]),(.59*h/w,.59),.05,12.,m.size,orthographic=True)
        # Adapt AO's incident exposure to the preview's display-referred units.
        strength=a['Exposure']*(.01 if s.level==4 else 1.)
        avg=sky[3:15].mean((0,1)).astype(float)*strength
        peak=sky[y+2,x].astype(float)*strength
        self.stats=dict(ibl=path,zone=zone,mean=avg.tolist(),peak=peak.tolist(),sun=L.tolist(),rotation=a['Rotation'],exposure=a['Exposure'])
        s.level_info=self.stats
        self.post=s.post
        intensity=np.clip(np.sqrt(avg.mean()),.24,2.2)
        hue=avg/max(.00001,avg.mean())
        gain=s.exposure*intensity
        direct=(peak/max(.00001,peak.mean())*.68+hue*.32)*gain*3.3
        self.main_light=lp.Light(tuple(L),tuple(direct),1.,None,(23,32,43))
        eye=-camera.view[:,:3].T@camera.view[:,3]
        vp=camera.view_matrix().T@camera.projection()
        sc=shadow.view_matrix().T@shadow.projection()
        # First-order irradiance from the actual HDR sky. Weight samples by solid angle.
        theta=(np.arange(32)[:,None]+.5)*math.pi/32
        phi=((np.arange(64)[None,:]+.5)/64-.5-rotation)*math.tau
        xyz=np.stack(np.broadcast_arrays(np.sin(theta)*np.sin(phi),np.cos(theta),np.sin(theta)*np.cos(phi)),axis=-1)
        basis=np.concatenate([np.ones((32,64,1)),xyz*2],axis=2)
        sh=np.einsum('ijc,ijb->bc',sky*np.sin(theta[:,:,None]),basis)
        sh=sh*gain*1.12/max(sh[0].mean(),1e-5)
        self.params=np.array([*np.linalg.inv(vp).ravel(),*sc.ravel(),w,h,1/w,1/h,
            *eye,s.sim.ground_y if not self.in_room and s.sim.ground_y is not None else -1000,*np.clip(hue,.28,2)*gain*.36,gain,
            rotation,(a["Exposure"] if self.in_room else strength)*s.exposure,bool(s.shadows),gain*.38,
            fo['_StartDistance'],fo['_Density'] if self.post else 0,fo['_MaxOpacity'],fo['_Intensity']*.11,
            b['_Threshold'],b['_OutputRatio'],b['_Dispersion']*h/580,t['_Sharpness'],
            t['_KerareBeginAngle'],t['_KerareEndAngle'],t['_VignettingBrightness'] if t['_Vignetting'] else 0,
            t['_Exposure'],*np.column_stack((sh,[*L,0])).ravel()],np.float32).tobytes()
        if self.in_room:
            from .location import Room,room_to_actor
            if self.room is None:self.room=Room(device,code,chapter,self.environment.promoted)
            world=room_to_actor(s,0)
            sun=world[:3,:3].T@L
            self.room.update(world.T@vp,world[:3,:3].T@(eye-world[:3,3]),sun,gain*.34,s.local_lights,s.reflections,
                             fo['_Density']*.017 if s.post else 0,world.T@sc if s.shadows else None,np.clip(hue,.48,1.55))
            self.stats.update(self.room.info)
            self.stats.update(self.environment.stats())
            if self.capture_mask and self.environment.instances:
                # Capture only the foreground before resolving the complete depth.
                original=m._hidden.copy()
                hidden=original.copy()
                hidden[self.environment.first:]=True
                m.hide(hidden)
                try:
                    m.begin()
                    device.pending.extend(m.gbuffer())
                    device.pending.append(device.copy(self.actor_depth,m.depth))
                    m.finish()
                finally:m.hide(original)
        if s.shadows:
            m.camera=shadow
            try:
                m.begin()
                device.pending.extend(m.gbuffer())
                device.pending.append(device.copy(self.shadow,m.depth))
                if self.room:
                    form=self.phase_targets(1)[0][0]
                    device.pending.append(self.room.step(m.size,(form,self.scratch),self.shadow,caster=True))
                m.finish()
            finally:m.camera=camera

    def extra_steps(self,post):
        form,tex=self.phase_targets(1)[0]
        native=bool(self.environment.instances)
        key=(post,self.sky,native)
        if key not in self.extra:
            cb=self.device.following(('re4-stage',),lambda:self.params)
            reads=[(form,self.scratch)]
            if not post:reads.extend([(21,self.scene.depth),(21,self.shadow),(95,self.sky),self.scene.gbuffer_targets()[1]])
            source=POST if post else LIGHT
            if native and not post:source="#define NATIVE_ROOM\n"+source
            self.extra[key]=[self.device.copy(self.scratch,tex),
                             self.fullscreen(source,reads,(form,tex),self.scene.size,cb)]
        return self.extra[key]
    def phase_steps(self,number):
        a,b=super().phase_steps(number)
        if self.active and number==1:
            a=a+self.extra_steps(False)
            if self.capture_mask and not self.environment.instances:
                a.append(self.device.copy(self.actor_depth,self.scene.depth))
            if self.in_room:
                form,tex=self.phase_targets(1)[0]
                a.extend([self.device.copy(self.scratch,tex),self.room.actor(self,form,tex)])
                a.append(self.room.step(self.scene.size,self.phase_targets(1)[0],self.scene.depth,self.shadow))
        return a,b
    def pass_steps(self,index):
        steps=super().pass_steps(index)
        if self.active and self.post and self.catalog.passes[index].role=='tonemap':
            return self.extra_steps(True)+steps
        return steps
