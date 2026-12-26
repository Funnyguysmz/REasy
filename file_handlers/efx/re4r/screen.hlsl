// Final display-space preview, after native and compatibility EFX.
cbuffer View : register(b0) {
    float4 size;   // W, H, 1/W, 1/H
    float4 lens;   // manual EV multiplier, AO, focus in metres, aperture
    float4 fx;     // edge smoothing, motion, mix, user gain
    float4 timing; // frame, seconds, threshold, valid history
};
Texture2D<float4> source : register(t0);
Texture2D<float2> geom : register(t1);
Texture2D<float4> previous : register(t2);
int2 bound(int2 p){return clamp(p,int2(0,0),int2(size.xy)-1);}
float3 colorAt(int2 p){return source[bound(p)].rgb;}
float luma(float3 c){return dot(c,float3(.299,.587,.114));}
float3 antiAlias(int2 p,float3 c){
    float3 a=colorAt(p+int2(0,-1)),b=colorAt(p+int2(0,1));
    float3 l=colorAt(p-int2(1,0)),r=colorAt(p+int2(1,0));
    float2 g=float2(abs(luma(r)-luma(l)),abs(luma(a)-luma(b)));
    float w=smoothstep(.035,.29,max(g.x,g.y));
    float3 smoothPair=g.x>g.y?a+b:l+r;
    return lerp(c,(smoothPair*2+a+b+l+r)*.125,w*.66);
}
float3 opticalBlur(int2 p,float3 c){
    float2 motionVec=0;
    float best=1e6;
    // Sparse three-tap block match in the previous consecutive frame.
    [unroll]for(int j=0;j<9;j++){
        int2 delta=int2(j%3-1,j/3-1)*int(max(2,size.y*.009));
        float e=.001*dot(delta,delta);
        [unroll]for(int k=-1;k<=1;k++){
            int2 q=p+int2(k,2*k);
            e+=abs(luma(colorAt(q))-luma(previous[bound(q+delta)].rgb));
        }
        if(e<best){best=e;motionVec=delta;}
    }
    float3 sum=c;
    [unroll]for(int i=1;i<=4;i++)sum+=colorAt(p+int2(round(motionVec*i*.25)));
    return lerp(c,sum*.2,fx.y*saturate(1-best*2));
}
float3 optics(int2 p,float3 c,float z){
    float radius=min(10.,lens.w*abs(z-lens.z)/max(.1,z))*size.y/720.;
    float ao=0;
    float weight=1;
    float3 sum=c;
    [unroll]for(int i=0;i<12;i++){
        float2 dir=float2(cos(2.39996*i),sin(2.39996*i))*sqrt((i+.5)/12.);
        int2 q=bound(p+int2(round(dir*radius)));
        float w=(geom[q].x+.12>=z||z>lens.z)?1:0;
        if(radius>.55){sum+=colorAt(q)*w;weight+=w;}
        float dz=z-geom[bound(p+int2(round(dir*clamp(size.y*.056/z,3,25))))].x;
        ao+=smoothstep(.008,.06,dz)*(1-smoothstep(.08,.50,dz));
    }
    return (sum/weight)*(1-lens.y*ao/12);
}
// BODY
float4 main(float4 pos:SV_Position):SV_Target {
    int2 p=int2(pos.xy);
    float3 rgb=source[p].rgb;
    float2 data=geom[p];
    if(fx.x>0)rgb=antiAlias(p,rgb);
    if(fx.y>0&&timing.w>0)rgb=opticalBlur(p,rgb);
    if(lens.y>0||lens.w>0)rgb=optics(p,rgb,data.x);
    rgb=saturate(rgb*lens.x);
    float3 outputColor=effect(rgb,pos.xy*size.zw,data.x,data.y);
    return float4(lerp(rgb,saturate(outputColor),fx.z),1);
}
