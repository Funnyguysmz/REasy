// Resolve stippled material coverage before downsampling the R32_UINT view.
// An optional depth-based color grade is restricted to the registered quarry.
// No reference frame or temporal data is sampled.
Texture2D<uint> image : register(t0);
Texture2D<float> depth : register(t1);
float3 pixel(int2 p, int2 limit) {
    uint word=image[clamp(p,0,limit)];
    return float3(word&255,(word>>8)&255,(word>>16)&255)/255.;
}
float luma(float3 c){return dot(c,float3(.299,.587,.114));}
float4 main(float4 pos:SV_Position):SV_Target{
    int2 p=int2(pos.xy);
    uint w,h;image.GetDimensions(w,h);
    int2 limit=int2(w-1,h-1);
    float3 c=pixel(p,limit);
    float3 l=pixel(p-int2(1,0),limit),r=pixel(p+int2(1,0),limit);
    float3 u=pixel(p-int2(0,1),limit),b=pixel(p+int2(0,1),limit);
    // Suppress isolated stipple outliers while preserving coherent silhouettes.
    float3 average=(l+r+u+b)*.25;
    float spike=abs(luma(c-average))-.24*(abs(luma(l-r))+abs(luma(u-b)));
    float3 tl=pixel(p-1,limit),br=pixel(p+1,limit);
    float3 tr=pixel(p+int2(1,-1),limit),bl=pixel(p+int2(-1,1),limit);
    float3 mean=(average*4+c+tl+br+tr+bl)/9;
    float highFreq=abs(luma(l+r-u-b))+abs(luma(tl+br-tr-bl));
    float coherent=abs(luma(l-r))+abs(luma(u-b));
    float stipple=max(spike,highFreq*.45-coherent*.28);
    c=lerp(c,mean,.92*smoothstep(.018,.17,stipple));
#ifndef REFERENCE_GRADE
    return float4(c,1);
#else
    float z=depth[p];
    float distanceM=.025*250./max(.025,z*(250.-.025)+.025);
    float background=smoothstep(1.8,4.7,distanceM);
    float y=luma(c);
    float sky=smoothstep(.6,1,y);
    float3 exposure=lerp(float3(.98,.93,.95),float3(.69,.65,.58),background);
    float3 shadows=float3(.006,.006,.049)*saturate(1.-2.05*y);
    float3 toned=max(0,c-.024)*exposure+shadows;
    float haze=saturate((distanceM-8.)/33.)*.29;
    toned=lerp(toned,float3(.405,.342,.296),haze);
    float3 high=min(1,c*float3(1.15,1.075,.995));
    float3 color=lerp(toned,high,z>0?sky:1);
    return float4(saturate(color),1);
#endif
}
