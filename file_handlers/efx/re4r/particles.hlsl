// RE4R Stage. Shader Model 5. Input lifetimes from REasy's RE4 particle scheduler.
// Regenerate from birth and age so single-step, seeks and undo are deterministic.
cbuffer Layer:register(b0) {
 float4 screen; // width height dx dy
 float4 lens;   // yaw pitch centre span
 float4 mode;   // zoom kind seed live count
 float4 pivot; float4 angles; float4 localScale;
 float4 shapeLo; float4 shapeSpan;
 float4 dir; float4 dirRange;
 float4 speed; // speed, deviation, damping, gravity
 float4 extent; // size/variation and additive change
 float4 axisScale; // xyz and scalar coef
 float4 axisRange;
 float4 spin; float4 spinRange;
 float4 shade; float4 shadeRange;
 float4 surface; // gain alphaRate bounceRate maxBounces
 float4 field; // frequency, gain, blend, strength
 float4 ribbon; // step, variation, stretchCount, modifier
 float4 options; // texture count, part, groups, display mode
 float4 localAngle; float4 modifier;
 float4 vanish; float4 limits;
 float4 frames[256]; float4 owner[4];float4 stageOrigin;
};
struct Particle {float4 head;float4 prev;float4 prev2;float4 prev3;float4 prev4;float4 prev5;float4 wh;float4 euler;float4 tint;};
StructuredBuffer<float4> life:register(t0);
RWStructuredBuffer<Particle> outputP:register(u0);
StructuredBuffer<Particle> rendered:register(t1);
Texture2D<float> sceneDepth:register(t4);
Texture2D baseTex:register(t2);Texture2D nrmTex:register(t3);
SamplerState smp:register(s0);
uint scramble(uint h){
 h=(h^61)^(h>>16);h*=9;h^=h>>4;h*=0x27d4eb2d;return h^(h>>15);
}
float rnd(uint id,uint lane){return (scramble(id+lane*65537u)&0xffffff)/16777216.;}
float3 rnd3(uint h,uint n){return float3(rnd(h,n),rnd(h,n+1),rnd(h,n+2))*2-1;}
float3 rot(float3 p,float3 a){
 float3 s,c;sincos(a,s,c);
 p.xy=float2(c.z*p.x-s.z*p.y,s.z*p.x+c.z*p.y);
 p.yz=float2(c.x*p.y-s.x*p.z,s.x*p.y+c.x*p.z);
 p.xz=float2(c.y*p.x+s.y*p.z,-s.y*p.x+c.y*p.z);
 return p;
}
float3 unit3(float3 x){return x*rsqrt(max(1e-12,dot(x,x)));}
[numthreads(64,1,1)]
void step(uint3 tid:SV_DispatchThreadID){
 uint k=tid.x;if(k>=(uint)mode.w)return;
 float4 state=life[k];uint h=scramble((uint)state.x+uint(mode.z)*2654435761u);
 uint age=min((uint)state.y,600u);
 float3 u=rnd3(h,0)*.5+.5;
 float3 d=unit3(dir.xyz+dirRange.xyz*rnd3(h,4));
 float3 pos=shapeLo.xyz+u*shapeSpan.xyz;
 float3 normal=d;
 if(shapeLo.w==1){
   float phi=u.x*6.2831853, z=u.y*2-1;
   normal=float3(cos(phi)*sqrt(saturate(1-z*z)),z,sin(phi)*sqrt(saturate(1-z*z)));
   pos=normal*(shapeLo.xyz+shapeSpan.xyz*u.z);
 }else if(shapeLo.w==2){
   float a=u.x*6.2831853;
   normal=float3(cos(a),0,sin(a));
   float r=u.z;
   pos=float3(normal.x*(shapeLo.x+r*shapeSpan.x),shapeLo.y+shapeSpan.y*u.y,normal.z*(shapeLo.z+r*shapeSpan.z));
   pos.xz*=pivot.w+u.y*localScale.w;
 }
 float3 R=angles.xyz+modifier.xyz*rnd3(h,8);
 if(dir.w==1)d=normal;
 if(dir.w==2)d=unit3(pos);
 pos=pivot.xyz+rot(rot(pos,localAngle.xyz)*localScale.xyz,R);
 float3 v=rot(rot(d,localAngle.xyz),R)*(speed.x+speed.y*(2*rnd(h,12)-1));
 float grav=(speed.w+dirRange.w*(2*rnd(h,13)-1))*.1634442;
 float drag=clamp(speed.z+angles.w*(2*rnd(h,14)-1),0,1.3);
 float sz=extent.x+extent.y*(2*rnd(h,15)-1);
 float grow=extent.z+extent.w*(2*rnd(h,16)-1);
 float3 p1=pos,p2=pos,p3=pos,p4=pos,p5=pos;
 float reach=max(0.,ribbon.x+ribbon.y*(2*rnd(h,17)-1));
 int bounces=(int)surface.w;
 float phase=rnd(h,18)*6.2831853;
 [loop]for(uint f=0;f<age;f++){
   if(field.w>0){
     float3 q=pos*field.x+phase+f*.021;
     float3 curl=sin(q.yzx)-cos(q.zxy);
     v+=curl*field.w*.016667;
   }
   v*=drag;v.y-=grav;
   float3 next=pos+v/60.;
   if(bounces>0 && pos.y>=limits.w && next.y<limits.w){
      v.y=abs(v.y)*surface.z;next.y=limits.w+(limits.w-next.y)*surface.z;--bounces;
   }
   if(length(next-p1)>=reach||reach==0){p5=p4;p4=p3;p3=p2;p2=p1;p1=pos;}
   pos=next;
   sz=max(0.,sz*axisScale.w+grow);
 }
 if(owner[3].w!=0) {
   float3x3 R=float3x3(owner[0].xyz,owner[1].xyz,owner[2].xyz);
   pos=mul(pos,R)+owner[3].xyz;
   p1=mul(p1,R)+owner[3].xyz;p2=mul(p2,R)+owner[3].xyz;p3=mul(p3,R)+owner[3].xyz;
   p4=mul(p4,R)+owner[3].xyz;p5=mul(p5,R)+owner[3].xyz;
   v=mul(v,R);
 }
 if(mode.y==3)p1=pos-unit3(v);
 Particle a=(Particle)0;
 a.head=float4(pos,sz);
 a.prev=float4(p1,0);a.prev2=float4(p2,0);a.prev3=float4(p3,0);a.prev4=float4(p4,0);a.prev5=float4(p5,0);
 a.wh=float4(axisScale.xyz+axisRange.xyz*rnd3(h,20),state.w);
 a.euler=float4(spin.xyz+spinRange.xyz*rnd3(h,24),floor(rnd(h,27)*options.z));
 float4 tint=lerp(shade,shadeRange,rnd(h,28));
 tint.a*=state.z;
 if(vanish.w>0 && length((pos-vanish.xyz)/max(abs(limits.xyz),.0001))<1)tint.a=0;
 a.tint=tint;
 outputP[k]=a;
}
struct Out {float4 p:SV_POSITION;float2 uv:TEXCOORD0;float4 color:COLOR0;float3 n:NORMAL;float3 t:TANGENT;};
struct Vertex {float3 pos:POSITION;float2 uv:TEXCOORD0;float3 n:NORMAL;float4 t:TANGENT;};
float3 camera(float3 p){
 float2 c=cos(lens.xy),s=sin(lens.xy);
 p.xz=float2(p.x*c.x+p.z*s.x,p.z*c.x-p.x*s.x);
 p.yz=float2(p.y*c.y-p.z*s.y,p.z*c.y+p.y*s.y);
 return p;
}
float4 project(float3 p){
 if(stageOrigin.w<0)p.z=-p.z;
 float w=max(.18,1.+p.z/(lens.w*3.6));
 float2 scale=mode.x*min(screen.y,screen.x*.77)/lens.w;
 if(stageOrigin.z!=0)p.xy=p.xy*cos(stageOrigin.z)+float2(-p.y,p.x)*sin(stageOrigin.z);
 float2 xy=p.xy*scale+float2(screen.z,-screen.w)*w;
 return float4(2*xy/screen.xy, w-.17,w);
}
float3 anchor(Particle a,uint n){
 return n==0?a.head.xyz:n==1?a.prev.xyz:n==2?a.prev2.xyz:n==3?a.prev3.xyz:n==4?a.prev4.xyz:a.prev5.xyz;
}
Out vs(uint vi:SV_VertexID,uint inst:SV_InstanceID,Vertex vertex){
 Particle a=rendered[inst];Out o=(Out)0;
 float3 origin=float3(stageOrigin.x,lens.z,stageOrigin.y);
 float3 p=camera(a.head.xyz-origin);
 o.color=a.tint;
 if(mode.y==2){
   if(a.euler.w!=options.y){o.p=float4(2,2,2,1);return o;}
   p+=camera(rot(vertex.pos*a.wh.xyz*a.head.w,a.euler.xyz));
   o.n=camera(rot(vertex.n,a.euler.xyz));o.t=camera(rot(vertex.t.xyz,a.euler.xyz))*vertex.t.w;
   o.uv=vertex.uv;
 }else{
   uint i=vi%6;
   float2 uv=float2(i==1||i==4||i==5,i==2||i==3||i==5);
   if(mode.y==1){
     uint segments=clamp((uint)ribbon.z,1u,5u);
     uint j=vi/6+(uint)uv.y;
     float3 q=anchor(a,j);
     float2 d=camera(anchor(a,(uint)min(segments,j+1))-anchor(a,j==0?0:j-1)).xy;
     float2 axis=float2(-d.y,d.x)*rsqrt(max(1e-14,dot(d,d)));
     uv.y=float(j)/float(segments);
     p=camera(q-origin);
     p.xy+=axis*(uv.x-.5)*a.head.w*(1.-.65*uv.y);
     o.color.a*=1.-uv.y*.85;
   }else{
     float2 off=(uv-.5)*float2(1,-1)*a.wh.xy*a.head.w;
     if(mode.y==4) p+=camera(rot(float3(off,0),a.euler.xyz));
     else if(mode.y==3) {
        float3 along=camera(a.head.xyz-a.prev.xyz);
        float2 normal=normalize(float2(-along.y,along.x)+float2(1e-8,0));
        p+=float3(normal*off.x,0)+along*off.y;
     } else p.xy+=rot(float3(off,0),float3(0,0,a.euler.x)).xy;
   }
   float4 cell=frames[clamp((int)a.wh.w,0,255)];
   o.uv=lerp(cell.xy,cell.zw,uv);
 }
 o.p=project(p);return o;
}
float4 ps(Out i):SV_TARGET{
 if(abs(stageOrigin.w)>=1){
   float q=i.p.w*mode.x*min(screen.y,screen.x*.77)/(lens.w*abs(stageOrigin.w));
   clip(q*1.00005-sceneDepth.Load(int3(i.p.xy/abs(stageOrigin.w),0)));
 }
 float4 col=baseTex.Sample(smp,i.uv);
 float alpha=saturate(i.color.a);
 float3 rgb=col.rgb*pow(max(i.color.rgb*surface.x,0),.454545);
 if(mode.y==1){
   // Preserve the hue of high-energy sparks when mapping emission onto the SDR preview.
   float3 emission=max(0,i.color.rgb*surface.x*col.rgb);
   rgb=pow(emission/(1+max(emission.r,max(emission.g,emission.b))),.454545);
 }
 if(mode.y==2){
   float3 N=unit3(i.n);float3 T=unit3(i.t);
   float3 n=nrmTex.Sample(smp,i.uv).xyz*2.-1.;
   N=unit3(N*n.z+T*n.x+cross(N,T)*n.y);
   if(N.z>0)N=-N;
   float l=saturate(dot(N,float3(-.44,.61,-.66)));
   if(options.w==1)rgb=float3(.73,.77,.82);
   rgb=rgb*sqrt(.32+l)+.14*pow(l,12.);
 }else{
   alpha=pow(alpha,max(1.,1.+surface.y))*col.a;
   if(mode.y==1)alpha=saturate(alpha*sqrt(max(1.,surface.x)));
 }
 if(options.w==2)rgb=float3(.26,.96,.88);
 clip(alpha-.001);
 return float4(saturate(rgb)*alpha,alpha);
}
