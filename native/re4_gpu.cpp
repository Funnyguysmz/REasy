#define NOMINMAX
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cstdio>
#include <memory>
#include <cstring>
using Microsoft::WRL::ComPtr;
#define API extern "C" __declspec(dllexport)
static std::string err;
static void ok(HRESULT hr,int line){
 if(FAILED(hr)){char b[128];sprintf_s(b,"D3D11 line %d HRESULT %08lx",line,hr);throw std::runtime_error(b);}
}
#define CHECK(call) ok((call),__LINE__)
#define GUARD catch(const std::exception& e){err=e.what();return 0;}
struct Engine {
 ComPtr<ID3D11Device> d;
 ComPtr<ID3D11DeviceContext> c;
 ComPtr<ID3D11ComputeShader> cs;
 ComPtr<ID3D11VertexShader> vs;
 ComPtr<ID3D11PixelShader> ps;
 ComPtr<ID3D11InputLayout> layout;
 ComPtr<ID3D11Buffer> cb,life,particles,quad;
 ComPtr<ID3D11ShaderResourceView> src,dst;
 ComPtr<ID3D11UnorderedAccessView> uav;
 ComPtr<ID3D11Texture2D> color,readback;
 ComPtr<ID3D11RenderTargetView> rt;
 ComPtr<ID3D11DepthStencilView> depth;
 ComPtr<ID3D11DepthStencilState> depthMode[2];
 ComPtr<ID3D11BlendState> blend[2];
 ComPtr<ID3D11RasterizerState> raster[2];
 ComPtr<ID3D11SamplerState> sampler;
 int width=0,height=0;
 char adapter[256]={};
 ComPtr<ID3D11Buffer> buf(UINT bytes,UINT bind,UINT stride=0,const void* raw=nullptr){
   D3D11_BUFFER_DESC bd={};bd.ByteWidth=bytes;bd.BindFlags=bind;
   if(stride){bd.StructureByteStride=stride;bd.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;}
   D3D11_SUBRESOURCE_DATA init={raw,0,0};ComPtr<ID3D11Buffer> b;
   CHECK(d->CreateBuffer(&bd,raw?&init:nullptr,&b));return b;
 }
 Engine(const char* hlsl){
   D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
   CHECK(D3D11CreateDevice(nullptr,D3D_DRIVER_TYPE_HARDWARE,nullptr,0,&level,1,D3D11_SDK_VERSION,&d,nullptr,&c));
   ComPtr<IDXGIDevice> dev;CHECK(d.As(&dev));ComPtr<IDXGIAdapter> ad;CHECK(dev->GetAdapter(&ad));
   DXGI_ADAPTER_DESC desc={};CHECK(ad->GetDesc(&desc));
   WideCharToMultiByte(CP_UTF8,0,desc.Description,-1,adapter,sizeof(adapter),nullptr,nullptr);
   auto compile=[&](const char* entry,const char* target){
     ComPtr<ID3DBlob> code,msg;
     HRESULT hr=D3DCompile(hlsl,strlen(hlsl),nullptr,nullptr,nullptr,entry,target,D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&msg);
     if(FAILED(hr)&&msg)throw std::runtime_error((char*)msg->GetBufferPointer());
     CHECK(hr);return code;
   };
   auto a=compile("step","cs_5_0"),b=compile("vs","vs_5_0"),f=compile("ps","ps_5_0");
   CHECK(d->CreateComputeShader(a->GetBufferPointer(),a->GetBufferSize(),nullptr,&cs));
   CHECK(d->CreateVertexShader(b->GetBufferPointer(),b->GetBufferSize(),nullptr,&vs));
   CHECK(d->CreatePixelShader(f->GetBufferPointer(),f->GetBufferSize(),nullptr,&ps));
   D3D11_INPUT_ELEMENT_DESC v[]={{"POSITION",0,DXGI_FORMAT_R32G32B32_FLOAT,0,0},{"TEXCOORD",0,DXGI_FORMAT_R32G32_FLOAT,0,12},
    {"NORMAL",0,DXGI_FORMAT_R32G32B32_FLOAT,0,20},{"TANGENT",0,DXGI_FORMAT_R32G32B32A32_FLOAT,0,32}};
   CHECK(d->CreateInputLayout(v,4,b->GetBufferPointer(),b->GetBufferSize(),&layout));
   cb=buf(288*16,D3D11_BIND_CONSTANT_BUFFER);life=buf(65536*16,D3D11_BIND_SHADER_RESOURCE,16);
   particles=buf(65536*144,D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS,144);
   float zeros[30*12]={};quad=buf(sizeof(zeros),D3D11_BIND_VERTEX_BUFFER,0,zeros);
   CHECK(d->CreateShaderResourceView(life.Get(),nullptr,&src));
   CHECK(d->CreateShaderResourceView(particles.Get(),nullptr,&dst));
   CHECK(d->CreateUnorderedAccessView(particles.Get(),nullptr,&uav));
   D3D11_SAMPLER_DESC samp={};samp.Filter=D3D11_FILTER_MIN_MAG_MIP_LINEAR;
   samp.AddressU=samp.AddressV=samp.AddressW=D3D11_TEXTURE_ADDRESS_WRAP;samp.MaxLOD=16;samp.ComparisonFunc=D3D11_COMPARISON_ALWAYS;
   CHECK(d->CreateSamplerState(&samp,&sampler));
   for(int i=0;i<2;i++){
     D3D11_RASTERIZER_DESC rd={};rd.FillMode=i?D3D11_FILL_WIREFRAME:D3D11_FILL_SOLID;rd.CullMode=D3D11_CULL_NONE;rd.DepthClipEnable=TRUE;
     CHECK(d->CreateRasterizerState(&rd,&raster[i]));
     D3D11_DEPTH_STENCIL_DESC z={};z.DepthEnable=i;z.DepthWriteMask=D3D11_DEPTH_WRITE_MASK_ALL;z.DepthFunc=D3D11_COMPARISON_LESS_EQUAL;
     CHECK(d->CreateDepthStencilState(&z,&depthMode[i]));
     D3D11_BLEND_DESC bd={};auto& r=bd.RenderTarget[0];r.BlendEnable=TRUE;
     r.SrcBlend=r.SrcBlendAlpha=D3D11_BLEND_ONE;r.DestBlend=r.DestBlendAlpha=i?D3D11_BLEND_ONE:D3D11_BLEND_INV_SRC_ALPHA;
     r.BlendOp=r.BlendOpAlpha=D3D11_BLEND_OP_ADD;r.RenderTargetWriteMask=15;CHECK(d->CreateBlendState(&bd,&blend[i]));
   }
 }
 void begin(int w,int h){
   if(w!=width||h!=height){
    D3D11_TEXTURE2D_DESC t={};t.Width=w;t.Height=h;t.ArraySize=t.MipLevels=t.SampleDesc.Count=1;
    t.Format=DXGI_FORMAT_B8G8R8A8_UNORM;t.BindFlags=D3D11_BIND_RENDER_TARGET;
    CHECK(d->CreateTexture2D(&t,nullptr,&color));CHECK(d->CreateRenderTargetView(color.Get(),nullptr,&rt));
    t.BindFlags=0;t.Usage=D3D11_USAGE_STAGING;t.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
    CHECK(d->CreateTexture2D(&t,nullptr,&readback));
    t.Format=DXGI_FORMAT_D32_FLOAT;t.Usage=D3D11_USAGE_DEFAULT;t.CPUAccessFlags=0;t.BindFlags=D3D11_BIND_DEPTH_STENCIL;
    ComPtr<ID3D11Texture2D> z;CHECK(d->CreateTexture2D(&t,nullptr,&z));CHECK(d->CreateDepthStencilView(z.Get(),nullptr,&depth));
    width=w;height=h;
   }
   float clear[4]={};c->ClearRenderTargetView(rt.Get(),clear);c->ClearDepthStencilView(depth.Get(),D3D11_CLEAR_DEPTH,1,0);
   c->OMSetRenderTargets(1,rt.GetAddressOf(),depth.Get());
   D3D11_VIEWPORT vp={0,0,float(w),float(h),0,1};c->RSSetViewports(1,&vp);
   c->CSSetShader(cs.Get(),nullptr,0);c->VSSetShader(vs.Get(),nullptr,0);c->PSSetShader(ps.Get(),nullptr,0);
   c->CSSetConstantBuffers(0,1,cb.GetAddressOf());c->VSSetConstantBuffers(0,1,cb.GetAddressOf());c->PSSetConstantBuffers(0,1,cb.GetAddressOf());
   c->PSSetSamplers(0,1,sampler.GetAddressOf());c->IASetInputLayout(layout.Get());c->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
 }
 ComPtr<ID3D11ShaderResourceView> texture(const void* raw,int w,int h,DXGI_FORMAT format=DXGI_FORMAT_R8G8B8A8_UNORM){
  D3D11_TEXTURE2D_DESC t={};t.Width=w;t.Height=h;t.MipLevels=t.ArraySize=t.SampleDesc.Count=1;
  t.Format=format;t.Usage=D3D11_USAGE_IMMUTABLE;t.BindFlags=D3D11_BIND_SHADER_RESOURCE;
  D3D11_SUBRESOURCE_DATA data={raw,UINT(w*4),0};ComPtr<ID3D11Texture2D> tex;CHECK(d->CreateTexture2D(&t,&data,&tex));
  ComPtr<ID3D11ShaderResourceView> out;CHECK(d->CreateShaderResourceView(tex.Get(),nullptr,&out));return out;
 }
};
static std::unique_ptr<Engine> gpu;
API const char* gpu_error(){return err.c_str();}
API const char* gpu_adapter(){return gpu?gpu->adapter:"";}
API int gpu_init(const char* src){try{if(!gpu)gpu=std::make_unique<Engine>(src);return 1;} GUARD}
API int gpu_start(int w,int h,const float* z,int zw,int zh){try{if(!gpu||w<1||h<1||w>8192||h>8192)return 0;gpu->begin(w,h);
    ComPtr<ID3D11ShaderResourceView> depth;
    if(z && zw>0 && zh>0 && zw<=w && zh<=h)depth=gpu->texture(z,zw,zh,DXGI_FORMAT_R32_FLOAT);
    gpu->c->PSSetShaderResources(4,1,depth.GetAddressOf());
    return 1;} GUARD}
API int gpu_layer(const float* cfg,const void* lives,int count,int add,const void* tex,int w,int h,const void* norm,int nw,int nh,
                   const void* vb,int nv,const unsigned* ix,int ni){
 try{
  if(!gpu||!cfg||!lives||!tex||!norm||count<1||count>65536||std::min({w,h,nw,nh})<1||std::max({w,h,nw,nh})>8192)return 0;
  auto& g=*gpu;auto c=g.c.Get();
  bool mesh=cfg[9]==2;
  if(mesh&&(!vb||!ix||nv<1||nv>2000000||ni<3||ni>6000000))return 0;
  c->UpdateSubresource(g.cb.Get(),0,nullptr,cfg,0,0);
  D3D11_BOX box={0,0,0,UINT(16*count),1,1};
  c->UpdateSubresource(g.life.Get(),0,&box,lives,0,0);
  ID3D11ShaderResourceView* none=nullptr;c->VSSetShaderResources(1,1,&none);
  c->CSSetShaderResources(0,1,g.src.GetAddressOf());c->CSSetUnorderedAccessViews(0,1,g.uav.GetAddressOf(),nullptr);
  c->Dispatch((count+63)/64,1,1);
  ID3D11UnorderedAccessView* empty=nullptr;c->CSSetUnorderedAccessViews(0,1,&empty,nullptr);
  c->VSSetShaderResources(1,1,g.dst.GetAddressOf());
  auto color=g.texture(tex,w,h),normal=g.texture(norm,nw,nh);
  ID3D11ShaderResourceView* maps[]={color.Get(),normal.Get()};c->PSSetShaderResources(2,2,maps);
  c->OMSetBlendState(g.blend[!!add].Get(),nullptr,0xffffffff);c->OMSetDepthStencilState(g.depthMode[mesh].Get(),0);
  c->RSSetState(g.raster[cfg[87]==2].Get());
  UINT stride=48,offset=0;
  auto vertices=mesh?g.buf(48*nv,D3D11_BIND_VERTEX_BUFFER,0,vb):g.quad;
  c->IASetVertexBuffers(0,1,vertices.GetAddressOf(),&stride,&offset);
  if(mesh){
    auto indices=g.buf(4*ni,D3D11_BIND_INDEX_BUFFER,0,ix);c->IASetIndexBuffer(indices.Get(),DXGI_FORMAT_R32_UINT,0);
    c->DrawIndexedInstanced(ni,count,0,0,0);
  }else c->DrawInstanced(cfg[9]==1?6*UINT(std::clamp(cfg[82],1.f,5.f)):6,count,0,0);
  return 1;
 }GUARD
}
API int gpu_finish(void* target){
 try{
  if(!gpu||!target)return 0;auto& g=*gpu;auto c=g.c.Get();
  c->OMSetRenderTargets(0,nullptr,nullptr);c->CopyResource(g.readback.Get(),g.color.Get());
  D3D11_MAPPED_SUBRESOURCE m;CHECK(c->Map(g.readback.Get(),0,D3D11_MAP_READ,0,&m));
  for(int i=0;i<g.height;i++)memcpy((char*)target+i*g.width*4,(char*)m.pData+i*m.RowPitch,g.width*4);
  c->Unmap(g.readback.Get(),0);CHECK(g.d->GetDeviceRemovedReason());return 1;
 }GUARD
}
