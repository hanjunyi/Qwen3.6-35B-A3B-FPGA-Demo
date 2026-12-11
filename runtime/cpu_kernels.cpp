// Created by hanjunyi
// Native FP32 GDN reference accelerator. No FPGA access; no fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static thread_local std::string error;
static float sigmoid(float x) {
    float t=std::exp(-std::fabs(x));return x>=0?1.f/(1.f+t):t/(1.f+t);
}
struct GDNState {
    std::vector<float> conv,rate,dt,norm,state,history;
    // Per-step scratch owned by the session: avoid three heap allocations for
    // every GDN step (30 layers x every token). Fully overwritten each step.
    std::vector<float> mixed,q,k;
    uint64_t position=0;
    float eps;
    GDNState(const float* c,const float* a,const float* d,const float* n,float e):
        conv(c,c+8192*4),rate(32),dt(d,d+32),norm(n,n+128),
        state(32*128*128,0),history(3*8192,0),eps(e),
        mixed(8192),q(2048),k(2048) {
        for(int h=0;h<32;++h)rate[h]=std::exp(a[h]);
    }
};
extern "C" const char* q36_cpu_error(){return error.c_str();}
extern "C" void* q36_cpu_gdn_create(const float* c,const float* a,const float* d,const float* n,float eps){
    try{return new GDNState(c,a,d,n,eps);}catch(const std::exception& e){error=e.what();return nullptr;}
}
extern "C" void q36_cpu_gdn_destroy(void* p){delete static_cast<GDNState*>(p);}
extern "C" void q36_cpu_gdn_reset(void* p){
    auto& g=*static_cast<GDNState*>(p);std::fill(g.state.begin(),g.state.end(),0);
    std::fill(g.history.begin(),g.history.end(),0);g.position=0;
}
extern "C" void q36_cpu_gdn_state(void* p,float* out){
    auto& g=*static_cast<GDNState*>(p);std::memcpy(out,g.state.data(),g.state.size()*sizeof(float));
}
extern "C" int q36_cpu_gdn_snapshot(void* p,float* out){
    if(!p||!out)return -1;
    auto& g=*static_cast<GDNState*>(p);
    std::memcpy(out,g.state.data(),g.state.size()*sizeof(float));
    std::memcpy(out+g.state.size(),g.history.data(),g.history.size()*sizeof(float));
    return 0;
}
extern "C" int q36_cpu_gdn_restore(void* p,const float* in,uint64_t position){
    if(!p||!in)return -1;
    auto& g=*static_cast<GDNState*>(p);
    std::memcpy(g.state.data(),in,g.state.size()*sizeof(float));
    std::memcpy(g.history.data(),in+g.state.size(),g.history.size()*sizeof(float));g.position=position;
    return 0;
}
static int gdn_step(void* p,const float* raw,const float* z,
                    const float* a,const float* b,float* out,bool core_only){
    try {
        auto& g=*static_cast<GDNState*>(p);
        auto& mixed=g.mixed;auto& q=g.q;auto& k=g.k;
        for(int ch=0;ch<8192;++ch){
            float t=g.history[ch]*g.conv[ch*4];
            t+=g.history[8192+ch]*g.conv[ch*4+1];
            t+=g.history[16384+ch]*g.conv[ch*4+2];t+=raw[ch]*g.conv[ch*4+3];
            mixed[ch]=t*sigmoid(t);
        }
        std::memmove(g.history.data(),g.history.data()+8192,16384*sizeof(float));
        std::memcpy(g.history.data()+16384,raw,8192*sizeof(float));
        for(int h=0;h<16;++h){
            float qs=0,ks=0;
            for(int d=0;d<128;++d){float qv=mixed[h*128+d],kv=mixed[2048+h*128+d];qs+=qv*qv;ks+=kv*kv;}
            float qi=1.f/std::sqrt(qs+g.eps)/std::sqrt(128.f),ki=1.f/std::sqrt(ks+g.eps);
            for(int d=0;d<128;++d){q[h*128+d]=mixed[h*128+d]*qi;k[h*128+d]=mixed[2048+h*128+d]*ki;}
        }
        for(int h=0;h<32;++h){
            float t=a[h]+g.dt[h];float sp=std::max(t,0.f)+std::log1p(std::exp(-std::fabs(t)));
            float alpha=std::exp(-g.rate[h]*sp),beta=sigmoid(b[h]);
            float* s=g.state.data()+h*128*128;const float* key=k.data()+(h/2)*128;
            const float* query=q.data()+(h/2)*128;float delta[128]={0},y[128]={0};
            for(int i=0;i<128;++i)for(int j=0;j<128;++j){s[i*128+j]*=alpha;delta[j]+=s[i*128+j]*key[i];}
            for(int j=0;j<128;++j)delta[j]=beta*(mixed[4096+h*128+j]-delta[j]);
            for(int i=0;i<128;++i)for(int j=0;j<128;++j){s[i*128+j]+=key[i]*delta[j];y[j]+=s[i*128+j]*query[i];}
            float variance=0;for(int j=0;j<128;++j)variance+=y[j]*y[j];
            float inv=1.f/std::sqrt(variance/128.f+g.eps);
            for(int j=0;j<128;++j){float gate=z[h*128+j];out[h*128+j]=core_only?y[j]:y[j]*inv*g.norm[j]*gate*sigmoid(gate);}
        }
        for(int i=0;i<4096;++i)if(!std::isfinite(out[i]))throw std::runtime_error("Nonfinite native GDN output");
        ++g.position;return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_cpu_gdn_step(void* p,const float* raw,const float* z,
                               const float* a,const float* b,float* out){
    return gdn_step(p,raw,z,a,b,out,false);
}
extern "C" int q36_cpu_gdn_core(void* p,const float* raw,const float* a,const float* b,float* out){
    const float unused_gate[4096]={0};
    return gdn_step(p,raw,unused_gate,a,b,out,true);
}
