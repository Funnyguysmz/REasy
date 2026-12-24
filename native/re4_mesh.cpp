// RE4R CPU Mesh preview. Input attributes come from REasy MeshFile, UV0 is tiled.
// Matrices are evaluated by fastparticles. Depth is the reciprocal camera distance.
#include <algorithm>
#include <cstdint>
#include <cmath>
using namespace std;
struct Vec {
    float x,y,z;
    Vec operator*(float k)const{return {x*k,y*k,z*k};}
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    float dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
    Vec norm()const{return (*this)*(1.f/sqrtf(max(dot(*this),1e-18f)));}
    Vec cross(Vec b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Vertex {float x,y,q,u,v; Vec normal,tangent; float hand;};
static_assert(sizeof(Vertex)==48);
float edge(Vertex a,Vertex b,float x,float y){return (b.x-a.x)*(y-a.y)-(b.y-a.y)*(x-a.x);}
int byteval(float v){return int(clamp(v+.5f,0.f,255.f));}
struct Map {
    const uint8_t* tex;
    int w,h;
    void sample(float u,float v,float* out)const{
        u=(u-floorf(u))*w-.5f;v=(v-floorf(v))*h-.5f;
        int a=int(floorf(u)),b=int(floorf(v));
        u-=a;v-=b;
        a=(a+w)%w;b=(b+h)%h;
        int c=(a+1)%w,d=(b+1)%h;
        for(int k=0;k<4;k++){
            auto at=[&](int x,int y){return tex[4*(y*w+x)+k];};
            out[k]=((at(a,b)*(1-u)+at(c,b)*u)*(1-v)+(at(a,d)*(1-u)+at(c,d)*u)*v)/255.f;
        }
    }
};
extern "C" __declspec(dllexport) int drawmesh(uint8_t* dst,float* depth,int W,int H,
    const Vertex* v,int nv,const uint32_t* ix,int ni,const uint8_t* alb,int aw,int ah,
    const uint8_t* nrm,int nw,int nh,const float* mat,int mode
#ifdef RE4_ACTOR
    ,const uint8_t* atoc,int mw,int mh
#endif
    ){
    if(!dst||!depth||!v||!ix||!alb||!nrm||!mat||ni%3||min({W,H,aw,ah,nw,nh})<1||
        max({W,H,aw,ah,nw,nh})>16384)return -1;
    int count=0;
    const Vec key={-.436f,.618f,-.655f},eye={0,0,-1},halfway=(key+eye).norm();
#ifdef RE4_ACTOR
    const Vec sun=Vec{mat[10],mat[11],mat[12]}.norm(),hvec=(sun+eye).norm();
#endif
    for(int f=0;f<ni;f+=3){
        if(max({ix[f],ix[f+1],ix[f+2]})>=unsigned(nv))return -2;
        Vertex a=v[ix[f]],b=v[ix[f+1]],c=v[ix[f+2]];
        float area=edge(a,b,c.x,c.y);
        if(!isfinite(area)||fabsf(area)<1e-6f)continue;
        if(area<0){swap(b,c);area=-area;}
        int x0=int(clamp(floorf(min({a.x,b.x,c.x})),0.f,float(W)));
        int x1=int(clamp(ceilf(max({a.x,b.x,c.x})),0.f,float(W)));
        int y0=int(clamp(floorf(min({a.y,b.y,c.y})),0.f,float(H)));
        int y1=int(clamp(ceilf(max({a.y,b.y,c.y})),0.f,float(H)));
        float len[3]={hypotf(b.x-c.x,b.y-c.y),hypotf(c.x-a.x,c.y-a.y),hypotf(a.x-b.x,a.y-b.y)};
        for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){
            float i=edge(b,c,x+.5f,y+.5f),j=edge(c,a,x+.5f,y+.5f),k=edge(a,b,x+.5f,y+.5f);
            if(min({i,j,k})<0)continue;
            bool line=mode==2&&(i<len[0]||j<len[1]||k<len[2]);
            i*=a.q;j*=b.q;k*=c.q;
            float z=i+j+k,q=z/area;
            int at=y*W+x;
            if(!(z>0)||!isfinite(z)||!isfinite(q)||q<=depth[at])continue;
            i/=z;j/=z;k/=z;
            float u=(a.u*i+b.u*j+c.u*k)*mat[4]+mat[6],t=(a.v*i+b.v*j+c.v*k)*mat[5]+mat[7];
            if(!isfinite(u)||!isfinite(t))continue;
            float al[4]={.74f,.77f,.81f,0},nt[4]={.5f,.5f,1,.64f};
            if(!mode||mode==3){Map{alb,aw,ah}.sample(u,t,al);Map{nrm,nw,nh}.sample(u,t,nt);}
#ifdef RE4_ACTOR
            float mask[4]={1,1,1,1};
            Map{atoc,mw,mh}.sample(u,t,mask);
            if(mask[0]<mat[14])continue;
            nt[2]=.5f+.5f*sqrtf(max(0.f,1-powf(nt[0]*2-1,2)-powf(nt[1]*2-1,2)));
#endif
            Vec N=(a.normal*i+b.normal*j+c.normal*k).norm();
            Vec T=a.tangent*i+b.tangent*j+c.tangent*k;
            T=(T+N*(-N.dot(T))).norm();
            Vec B=N.cross(T)*(a.hand*i+b.hand*j+c.hand*k<0?-1.f:1.f);
            N=(N*(2*nt[2]-1)+T*(2*nt[0]-1)+B*(2*nt[1]-1)).norm();
            if(N.z>0)N=N*(-1.f);
            float r=clamp(nt[3]*mat[8],.07f,1.f),metal=clamp(al[3]*mat[9],0.f,1.f);
            float diff=.30f+.85f*max(0.f,N.dot(key))+.14f*(N.y+1.f);
            float fres=powf(clamp(1.f+N.z,0.f,1.f),3.f);
            float spec=powf(clamp(N.dot(halfway),0.f,1.f),6.f+145.f*(1-r)*(1-r));
            spec=spec*(.12f+.70f*(1-r))+.17f*fres;
#ifdef RE4_ACTOR
            // Stage approximation for ALBD / NRMR / ATOC, linear key and ambient.
            float ao=.38f+.62f*mask[2];
            float lambert=max(0.f,N.dot(sun));
            float shine=max(0.f,N.dot(hvec));
            float power=4+260*(1-r)*(1-r);
            spec=(powf(shine,power)*(.08f+.38f*(1-r)+metal*.29f)*lambert+.11f*fres)*ao;
            diff=(.50f+.14f*N.y+1.35f*lambert)*ao;
            if(mat[15]>0)spec+=.11f*powf(max(0.f,1-powf(T.dot(hvec),2)),14.f)*lambert;
            if(mat[13]<=0){diff=1;spec=0;}
            else {diff*=mat[13];spec*=sqrtf(mat[13]);}
#endif
            int alpha=byteval(mat[3]*255*(mode==3?al[3]:1.f));
            if(!alpha)continue;
            auto p=dst+at*4;
            for(int channel=0;channel<3;channel++){
                float reflect=al[channel]*((mode==1||mode==2)?1.f:sqrtf(max(mat[channel],0.f)));
                float value=reflect*sqrtf(diff)+spec*(1-metal*.7f+reflect*metal*.7f);
                if(mode==2)value=line?(channel==0?.27f:.98f):.28f*value;
                p[2-channel]=byteval(alpha*clamp(value,0.f,1.f));
            }
            p[3]=alpha;depth[at]=q;++count;
        }
    }
    return count;
}
