// Screen-space pass for the local RE4R panel. Immutable scene input and separate output.
// Vertices carry perspective scale in pixels/metre and the existing strip RGBA/UV layout.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
using B=uint8_t;
struct V {float x,y,q,u,v,r,g,b,a;};
static float edge(const V& a,const V& b,float x,float y){
    return (b.x-a.x)*(y-a.y)-(b.y-a.y)*(x-a.x);
}
static bool top(const V& a,const V& b){return a.y<b.y || (a.y==b.y && a.x>b.x);}
struct Tap {
    const B *p,*r,*d,*e;
    float a,b,c,f;
    Tap(const B* src,int w,int h,float x,float y) {
        x=clamp(x,0.f,float(w-1));y=clamp(y,0.f,float(h-1));
        int i=int(x),j=int(y); x-=i;y-=j;
        p=src+4*(j*w+i);r=p+(i+1<w?4:0);
        int off=j+1<h?w*4:0; d=p+off;e=r+off;
        a=(1-x)*(1-y);b=x*(1-y);c=(1-x)*y;f=x*y;
    }
    float operator()(int k) const {return p[k]*a+r[k]*b+d[k]*c+e[k]*f;}
};
static int triangle(B* out,const B* src,int W,int H,const B* tex,int tw,int th,V a,V b,V c,const float *s,const float *depth){
    float area=edge(a,b,c.x,c.y);
    if(!isfinite(area)||fabsf(area)<.00001f)return 0;
    if(area<0)swap(b,c);
    int x0=int(clamp(floorf(min({a.x,b.x,c.x})),0.f,float(W)));
    int x1=int(clamp(ceilf(max({a.x,b.x,c.x})),0.f,float(W)));
    int y0=int(clamp(floorf(min({a.y,b.y,c.y})),0.f,float(H)));
    int y1=int(clamp(ceilf(max({a.y,b.y,c.y})),0.f,float(H)));
    const bool t0=top(b,c),t1=top(c,a),t2=top(a,b);
    int hits=0;
    for(int y=y0;y<y1;++y) for(int x=x0;x<x1;++x){
        float i=edge(b,c,x+.5f,y+.5f),j=edge(c,a,x+.5f,y+.5f),k=edge(a,b,x+.5f,y+.5f);
        if(i<0||j<0||k<0||(!i&&!t0)||(!j&&!t1)||(!k&&!t2))continue;
        float scale=(i*a.q+j*b.q+k*c.q)/fabsf(area);
        if(depth && scale*1.00005f<depth[y*W+x])continue;
        if(!(scale>0&&scale<1e7f))continue;
        i*=a.q;j*=b.q;k*=c.q;
        float inv=1/(i+j+k);
        auto val=[&](float V::*m){return (i*(a.*m)+j*(b.*m)+k*(c.*m))*inv;};
        float u=val(&V::u),v=val(&V::v);
        if(!isfinite(u)||!isfinite(v))continue;
        if(s[9]){u-=floorf(u);v-=floorf(v);}
        Tap texel(tex,tw,th,u*tw-.5f,v*th-.5f);
        float alpha=powf(clamp(texel(3)/255,0.f,1.f),4.84f)*clamp(val(&V::a)/255,0.f,1.f);
        if(s[8])alpha*=min(1.f,16*min(float(min(x,W-1-x))/W,float(min(y,H-1-y))/H));
        if(!(alpha>=.01f))continue;
        float nx=texel(0)/127.5f-1,ny=1-texel(1)/127.5f;
        float strength=clamp(s[1]*alpha,-8192.f,8192.f);
        float rgb[3]={};
        if(s[0]==1){
            Tap color(src,W,H,x+nx*strength*scale,y+ny*strength*scale);
            for(int l=0;l<3;l++)rgb[l]=color(l);
        }else{
            static constexpr float gauss[]={.2042f,.1900f,.1216f,.0578f,.0204f};
            float norm=max(.00001f,hypotf(nx,ny)),weight=0;
            for(int z=0;z<9;z++){
                float w=s[0]==0?gauss[abs(z-4)]:expf(-.05f*z*z);
                float dx=s[0]==0?float(z-4):z*nx/norm,dy=s[0]==0?0:z*ny/norm;
                Tap color(src,W,H,x+strength*dx,y+strength*dy);
                for(int l=0;l<3;l++)rgb[l]+=color(l)*w;
                weight+=w;
            }
            for(float& f:rgb)f/=weight;
        }
        float spec=s[2]>=1e-6f?exp2f(clamp(s[3],-32.f,32.f))*s[7]*powf(clamp(texel(2)/255,0.f,1.f),2.2f*s[2]):0;
        float tint[]={val(&V::b),val(&V::g),val(&V::r)};
        B *dst=out+4*(y*W+x);
        for(int l=0;l<3;l++){
            float factor=1+alpha*(tint[l]/255+spec*s[6-l]-1);
            float m=fabsf(factor-1)<.00001f?1:powf(max(0.f,factor),1.f/2.2f);
            dst[l]=B(clamp(rgb[l]*m+.5f,0.f,255.f));
        }
        ++hits;
    }
    return hits;
}
extern "C" __declspec(dllexport) int distort(B *out,const B *src,int w,int h,const B *tex,int tw,int th,
 const V *vs,int nv,const uint16_t *ix,int ni,const float *s,const float *depth){
    if(!out||!src||out==src||!tex||!vs||!ix||!s||min({w,h,tw,th})<1||max({w,h,tw,th})>8192||nv<3||nv>65535||ni<3)return -1;
    int a=-1,b=-1,sum=0;
    for(int n=0;n<ni;n++){
        int c=ix[n];
        if(c==65535){a=b=-1;continue;}
        if(c>=nv)return -2;
        if(a>=0&&a!=b&&b!=c&&a!=c)sum+=triangle(out,src,w,h,tex,tw,th,vs[a],vs[b],vs[c],s,depth);
        a=b;b=c;
    }
    return sum;
}
