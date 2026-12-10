// Created by hanjunyi
// Native bridge for the host-managed cumulative attention graph. Six generated
// graph inputs (q0/q1 and four cumulative cache planes) are uploaded with the
// same q36_upload_feature layout used by the OHBM MVM weight lowering; CSR
// steps/model_run come from generated_fa_cumulative headers.
static constexpr uint64_t FA_CUM_Q0=0x0ff40000,FA_CUM_Q1=0x0ff50000;
static constexpr uint64_t FA_CUM_CACHE_BASE=0x0ff00000,FA_CUM_CACHE_STRIDE=0x8000;
static constexpr uint64_t FA_CUM_RUNTIME=0x0fb00000,FA_CUM_RUNTIME_STRIDE=0x20000;
static constexpr int FA_CUM_CACHE_CHANNELS=524288;

// Chunked equivalent of q36_upload_feature for the 32768 B/port cache plane.
// XDMA h2c rejects a single 32 KiB pwrite, so keep the exact same HBM layout
// and split it into 4096 B transfers from the same packed buffer.
static void q36_fa_cum_upload(Q36NativeIO& io,const float* x,int channels,uint64_t local) {
    const size_t groups=(channels+511)/512,n=groups*32;
    io.reserve(n);
    const size_t chunk=4096;
    for(int port=0;port<32;++port) {
        uint16_t* dst=reinterpret_cast<uint16_t*>(io.buffer+(local&4095));
        for(size_t g=0;g<groups;++g)for(int lane=0;lane<16;++lane) {
            size_t ch=g*512+port*16+lane;dst[g*16+lane]=ch<size_t(channels)?q36_half(x[ch]):0;
        }
        for(size_t off=0;off<n;off+=chunk)
            io.transfer_at(true,uint64_t(port)*(1ull<<28)+local+off,
                           std::min(chunk,n-off),(local&4095)+off);
    }
}

extern "C" int q36_fa_cumulative_io(HANDLE h,void* opaque,int last_token,
    const float* q0,const float* q1,const float* c0,const float* c1,
    const float* c2,const float* c3,float* out0,float* out1) {
    try {
        if(!h||!opaque||last_token<0||last_token>=2048||!q0||!q1||!c0||!c1||!c2||!c3||!out0||!out1)
            throw std::runtime_error("Invalid cumulative attention input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        uint64_t hbm[6]={FA_CUM_Q0,FA_CUM_Q1,
            FA_CUM_CACHE_BASE,FA_CUM_CACHE_BASE+FA_CUM_CACHE_STRIDE,
            FA_CUM_CACHE_BASE+2*FA_CUM_CACHE_STRIDE,FA_CUM_CACHE_BASE+3*FA_CUM_CACHE_STRIDE};
        q36_upload_feature(io,q0,2048,hbm[0]);
        q36_upload_feature(io,q1,2048,hbm[1]);
        const float* planes[4]={c0,c1,c2,c3};
        for(int i=0;i<4;++i)q36_fa_cum_upload(io,planes[i],FA_CUM_CACHE_CHANNELS,hbm[2+i]);
        uint64_t runtime[5];
        for(int i=0;i<5;++i)runtime[i]=FA_CUM_RUNTIME+uint64_t(i)*FA_CUM_RUNTIME_STRIDE;
        auto tick=std::chrono::steady_clock::now();
        q36_fa_cumulative_bind(h,1,last_token,hbm,runtime);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
        q36_receive_feature(io,out0,2048,runtime[3]);
        q36_receive_feature(io,out1,2048,runtime[4]);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Diagnostic: download one complete cache storage in q36_upload_feature channel
// order (32 ports x 32768 B, 4096 B chunks) so host code can locate where the
// generated kcache2hbm step actually placed known K/V values.
static void q36_fa_cum_download(Q36NativeIO& io,float* x,int channels,uint64_t local) {
    const size_t groups=(channels+511)/512,n=groups*32;
    io.reserve(n);
    const size_t chunk=4096;
    for(int port=0;port<32;++port) {
        for(size_t off=0;off<n;off+=chunk)
            io.transfer_at(false,uint64_t(port)*(1ull<<28)+local+off,
                           std::min(chunk,n-off),(local&4095)+off);
        const uint16_t* src=reinterpret_cast<const uint16_t*>(io.buffer+(local&4095));
        for(size_t g=0;g<groups;++g)for(int lane=0;lane<16;++lane) {
            size_t ch=g*512+port*16+lane;
            x[ch]=ch<size_t(channels)?q36_float(src[g*16+lane]):0.f;
        }
    }
}
extern "C" int q36_fa_cache_dump_plane(HANDLE h,void* opaque,int layer,int slot,float* plane) {
    try {
        if(!h||!opaque||slot<0||slot>=4||!plane)throw std::runtime_error("Invalid plane dump");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        uint64_t base=0x0fc00000+uint64_t(layer/4)*0x20000+uint64_t(slot)*0x8000;
        q36_fa_cum_download(io,plane,FA_CUM_CACHE_CHANNELS,base);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
