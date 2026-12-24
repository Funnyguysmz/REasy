// LBS, model -> camera, reciprocal depth. Includes the shared EFX raster.
#define RE4_ACTOR
#include "re4_mesh.cpp"
struct Affine {
    float m[3][4];
    Vec apply(Vec a,float w) const {
        auto row=[&](int i){auto b=m[i];return a.x*b[0]+a.y*b[1]+a.z*b[2]+w*b[3];};
        return {row(0),row(1),row(2)};
    }
};
extern "C" __declspec(dllexport) int skin(Vertex* out,const Vertex* in,int n,const uint16_t* joints,
    const float* weights,int stride,const Affine* palette,int bones,const float* camera){
    if(n<1||stride<1||stride>16||!palette||!in||!out||!weights||!joints)return -1;
    for(int i=0;i<n;i++,joints+=stride,weights+=stride){
        Vertex v=in[i];
        Vec p{},normal{},tangent{};
        for(int k=0;k<stride;k++)if(weights[k]>0){
            if(joints[k]>=bones)return -2;
            const auto& b=palette[joints[k]];
            p=p+b.apply({v.x,v.y,v.q},1)*weights[k];
            normal=normal+b.apply(v.normal,0)*weights[k];
            tangent=tangent+b.apply(v.tangent,0)*weights[k];
        }
        if(camera){
            float scale=camera[2]/max(.18f,1+p.z*camera[3]);
            p={camera[0]+scale*p.x,camera[1]-scale*p.y,scale};
        }
        out[i]={p.x,p.y,p.z,v.u,v.v,normal,tangent,v.hand};
    }
    return n;
}
