// Local software raster for REasy CPU strip geometry. Pixel storage is premultiplied BGRA.
// Perspective-correct interpolation, two-by-two coverage and bilinear texture reads.
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
struct V { float x,y,q,u,v,r,g,b,a; };
static float edge(const V& a,const V& b,float x,float y){
    return (b.x-a.x)*(y-a.y)-(b.y-a.y)*(x-a.x);
}
static bool top(const V& a,const V& b){return a.y<b.y || (a.y==b.y && a.x>b.x);}
static int bytev(float x){return int(clamp(x+0.5f,0.f,255.f));}
static void tri(uint8_t* dst,int W,int H,const uint8_t* tex,int tw,int th,V a,V b,V c,
                float rate,float power,int additive,bool repeat,const float* depth){
    float area=edge(a,b,c.x,c.y);
    if(!isfinite(area)||fabs(area)<.0001f)return;
    if(area<0){swap(b,c);area=-area;}
    int x0=int(clamp(floorf(min({a.x,b.x,c.x})),0.f,float(W)));
    int x1=int(clamp(ceilf(max({a.x,b.x,c.x})),0.f,float(W)));
    int y0=int(clamp(floorf(min({a.y,b.y,c.y})),0.f,float(H)));
    int y1=int(clamp(ceilf(max({a.y,b.y,c.y})),0.f,float(H)));
    for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++){

        for(int j=0;j<4;j++){
            float rgba[4]={};
            float px=x+.25f+.5f*(j&1),py=y+.25f+.5f*(j>>1);
            float i0=edge(b,c,px,py),i1=edge(c,a,px,py),i2=edge(a,b,px,py);
            if(i0<0||i1<0||i2<0||(i0==0&&!top(b,c))||(i1==0&&!top(c,a))||(i2==0&&!top(a,b)))continue;
            i0*=a.q;i1*=b.q;i2*=c.q;
            if(depth && i0+i1+i2 < depth[y*W+x]*area*.99995f)continue;
            float inv=1.f/(i0+i1+i2);
            if(!isfinite(inv)||inv<=0)continue;
            auto interp=[&](float V::*k){return (i0*(a.*k)+i1*(b.*k)+i2*(c.*k))*inv;};
            float u=interp(&V::u),v=interp(&V::v);
            if(!isfinite(u)||!isfinite(v))continue;
            if(repeat){u-=floorf(u);v-=floorf(v);}
            u=clamp(u*tw-.5f,0.f,float(tw-1));v=clamp(v*th-.5f,0.f,float(th-1));
            int l=int(u),t=int(v),r=min(l+1,tw-1),d=min(t+1,th-1);
            u-=l;v-=t;
            auto sample=[&](int k){
                return ((1-u)*tex[4*(t*tw+l)+k]+u*tex[4*(t*tw+r)+k])*(1-v)
                      +((1-u)*tex[4*(d*tw+l)+k]+u*tex[4*(d*tw+r)+k])*v;
            };
            float alpha=powf(clamp(interp(&V::a)/255.f,0.f,1.f),power)*sample(3)/255.f;
            if(alpha<=0)continue;
            float V::*channels[]={&V::r,&V::g,&V::b};
            if(additive==2){
                // RE4R Physical. Approximate scene exposure as 1/32, tone-map after
                // applying particle alpha to avoid clipping the highlight first.
                const float R=sample(0)/255.f,G=sample(1)/255.f,B=sample(2)/255.f;
                float lum=.2126f*R+.7152f*G+.0722f*B;
                float power=alpha*(1.f+37.5f*rate*.03125f*lum*lum);
                float light[]={R,G,B};
                for(int k=0;k<3;k++){
                    float radiance=max(0.f,interp(channels[k])*power*light[k]/255.f);
                    rgba[2-k]=255.f*powf(radiance/(1+radiance),1.f/2.2f);
                }
                // QPainter screen composition takes premultiplied RGB.
                alpha=max({rgba[0],rgba[1],rgba[2]})/255.f;
            }else for(int k=0;k<3;k++){
                float mul=powf(max(0.f,interp(channels[k])*rate/255.f),.45454545f);
                rgba[2-k]+=alpha*min(255.f,mul*sample(k));
            }
            auto p=dst+16*(y*W+x)+4*j;
            for(int k=0;k<3;k++)p[k]=bytev(rgba[k]+p[k]*(additive?1.f:1.f-alpha));
            p[3]=bytev(255.f*alpha+p[3]*(additive?1.f:1.f-alpha));
        }
    }
}
extern "C" __declspec(dllexport) int strips(uint8_t* dst,int w,int h,const uint8_t* tex,int tw,int th,
    const V* vs,int nv,const uint16_t* ix,int ni,float rate,float power,int add,int repeat,const float* depth){
    if(!dst||!tex||!vs||!ix||w<1||h<1||tw<1||th<1||w>8192||h>8192||tw>8192||th>8192)return -1;
    int a=-1,b=-1,n=0;
    for(int k=0;k<ni;k++){
        int c=ix[k];
        if(c==65535){a=b=-1;continue;}
        if(c>=nv)return -2;
        if(a>=0 && a!=b && b!=c && a!=c){
            tri(dst,w,h,tex,tw,th,vs[a],vs[b],vs[c],rate,power,add,repeat,depth);
            ++n;
        }
        a=b;b=c;
    }
    // Each subpixel has its own blend history, including along shared triangle edges.
    for(int i=0;i<w*h;i++){
        auto q=dst+16*i;
        for(int k=0;k<4;k++)dst[4*i+k]=(q[k]+q[4+k]+q[8+k]+q[12+k]+2)/4;
    }
    return n;
}
