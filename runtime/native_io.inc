// Created by hanjunyi
// Native feature pack/unpack + all-port DMA + compiler-generated graph execution.
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <algorithm>

struct Q36NativeIO {
    int h2c=-1, c2h=-1;
    uint8_t* buffer=nullptr;
    size_t capacity=0;
    uint64_t calls=0, bytes=0;
    bool gdn_stage_padding_ready=false;
    bool kn_padding_ready=false;
    bool kn_witness_enabled=false; // Warm padding audit is explicit diagnostic.
    int kn_phase=0; // 0 cold, 1 warm
    uint64_t kn_generation=0;
    uint64_t kn_cold_calls=0,kn_warm_calls=0,kn_k_bytes=0,kn_k_beats=0,kn_witness_failures=0;
    // Engineering5-style per-window K padding audit: one 32 B HBM row is one
    // positive-zero witness window (128 rows per 4096 B port window).
    uint64_t kn_witness_windows=0,kn_witness_failed_windows=0;
    // Session-level positive-zero padding for narrow feature windows. This is
    // the portable analogue of engineering5's cold-position padding + first
    // consumer narrow read (A/B N32), without AUX descriptors or width fields.
    struct ZeroWindow { uint64_t local; size_t bytes; int active_ports; bool ready; };
    std::vector<ZeroWindow> zero_windows;
    bool zero_narrow_enabled=true, zero_init_active=false;
    uint64_t zero_cold_inits=0,zero_skipped_writes=0,zero_skipped_reads=0,zero_witness_failures=0;
    uint64_t narrow_read_skips=0; // Padding-only result ports not read back.
    double dma_seconds=0, exec_seconds=0;
    // Per-category DMA accounting for the expert I/O profile (diagnostic).
    enum : int { IO_OTHER=0, IO_FEATURE_UP=1, IO_RESULT_READ=2, IO_SCRATCH=3, IO_CATEGORIES=4 };
    int io_tag=IO_OTHER;
    uint64_t tag_calls[IO_CATEGORIES]={}, tag_bytes[IO_CATEGORIES]={};
    double tag_seconds[IO_CATEGORIES]={};
    ~Q36NativeIO() { if(h2c>=0)close(h2c); if(c2h>=0)close(c2h); free(buffer); }
    void reserve(size_t n) {
        if(capacity>=n+4096)return;
        void* next=nullptr;
        if(posix_memalign(&next,4096,n+4096))throw std::runtime_error("native DMA allocation failed");
        free(buffer);buffer=static_cast<uint8_t*>(next);capacity=n+4096;
    }
    void invalidate_zero_windows(uint64_t address,size_t n) {
        if(zero_init_active)return; // Cold initialization writes padding ports itself.
        const uint64_t local=address&((1ull<<28)-1);
        const int port=int(address>>28);
        for(auto& window:zero_windows) {
            if(port>=window.active_ports && local<window.local+window.bytes &&
               window.local<local+n)window.ready=false;
        }
    }
    void transfer(bool write,uint64_t address,size_t n) {
        if(write)invalidate_zero_windows(address,n);
        reserve(n);auto started=std::chrono::steady_clock::now();
        void* p=buffer+(address&4095);
        ssize_t count=write?pwrite(h2c,p,n,address):pread(c2h,p,n,address);
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        dma_seconds+=elapsed;
        ++tag_calls[io_tag];tag_bytes[io_tag]+=n;tag_seconds[io_tag]+=elapsed;
        if(count!=ssize_t(n))throw std::runtime_error("native DMA short transfer");
        ++calls;bytes+=n;
    }
    void transfer_at(bool write,uint64_t address,size_t n,size_t buffer_offset) {
        if(write)invalidate_zero_windows(address,n);
        reserve(buffer_offset+n+4096);auto started=std::chrono::steady_clock::now();
        void* p=buffer+buffer_offset;
        ssize_t count=write?pwrite(h2c,p,n,address):pread(c2h,p,n,address);
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        dma_seconds+=elapsed;
        ++tag_calls[io_tag];tag_bytes[io_tag]+=n;tag_seconds[io_tag]+=elapsed;
        if(count!=ssize_t(n))throw std::runtime_error("native DMA short transfer_at");
        ++calls;bytes+=n;
    }
};
struct Q36IOTag {
    Q36NativeIO& io;int previous;
    Q36IOTag(Q36NativeIO& ref,int tag):io(ref),previous(ref.io_tag){io.io_tag=tag;}
    ~Q36IOTag(){io.io_tag=previous;}
};
static int q36_active_ports(int channels) {
    if(channels<=0)return 0;
    return std::min(32,(channels+15)/16); // 16 FP16 lanes per port/group.
}
static bool q36_zero_window_bytes(const uint8_t* p,size_t n) {
    for(size_t i=0;i<n;++i)if(p[i])return false;
    return true;
}
static void q36_ensure_zero_padding(Q36NativeIO& io,uint64_t local,size_t bytes,int active_ports) {
    Q36NativeIO::ZeroWindow* found=nullptr;
    for(auto& window:io.zero_windows)
        if(window.local==local&&window.bytes==bytes&&window.active_ports==active_ports){found=&window;break;}
    if(!found){io.zero_windows.push_back({local,bytes,active_ports,false});found=&io.zero_windows.back();}
    if(found->ready)return;
    io.reserve(bytes);
    uint8_t* zeros=io.buffer+(local&4095);
    memset(zeros,0,bytes);
    io.zero_init_active=true;
    for(int port=active_ports;port<32;++port)
        io.transfer(true,uint64_t(port)*(1ull<<28)+local,bytes);
    // Cold padding witness is mandatory once per generation, as in engineering5.
    for(int port=active_ports;port<32;++port){
        io.transfer(false,uint64_t(port)*(1ull<<28)+local,bytes);
        if(!q36_zero_window_bytes(io.buffer+(local&4095),bytes)){
            io.zero_init_active=false;++io.zero_witness_failures;
            throw std::runtime_error("Narrow zero padding witness failed");
        }
    }
    io.zero_init_active=false;
    ++io.zero_cold_inits;found->ready=true;
}
static uint16_t q36_half(float x) {
    uint32_t u;memcpy(&u,&x,4);uint16_t sign=(u>>16)&0x8000;
    uint32_t exp=(u>>23)&255,m=u&0x7fffff;
    if(exp==255)return sign|0x7c00|(m?0x200:0);
    int e=int(exp)-127+15;
    if(e>=31)return sign|0x7c00;
    if(e<=0){
        if(e<-10)return sign;
        m|=0x800000;int shift=14-e;uint32_t mask=(1u<<shift)-1;
        uint32_t q=m>>shift,r=m&mask,half=1u<<(shift-1);
        if(r>half||(r==half&&(q&1)))++q;
        return sign|uint16_t(q);
    }
    uint32_t q=(uint32_t(e)<<10)|(m>>13),r=m&8191;
    if(r>4096||(r==4096&&(q&1)))++q;
    return sign|uint16_t(q);
}
static float q36_float(uint16_t h) {
    uint32_t sign=uint32_t(h&0x8000)<<16,exp=(h>>10)&31,m=h&1023,u;
    if(!exp){
        if(!m)u=sign;
        else {int e=-14;while(!(m&1024)){m<<=1;--e;}u=sign|(uint32_t(e+127)<<23)|((m&1023)<<13);}
    }else if(exp==31)u=sign|0x7f800000|(m<<13);
    else u=sign|((exp+112)<<23)|(m<<13);
    float x;memcpy(&x,&u,4);return x;
}
extern "C" void q36_test_half_pack(const float* x,uint16_t* out,size_t n) {
    for(size_t i=0;i<n;++i)out[i]=q36_half(x[i]);
}
extern "C" void q36_test_half_unpack(const uint16_t* x,float* out,size_t n) {
    for(size_t i=0;i<n;++i)out[i]=q36_float(x[i]);
}
static void q36_upload_feature(Q36NativeIO& io,const float* x,int channels,uint64_t local) {
    Q36IOTag tag(io,Q36NativeIO::IO_FEATURE_UP);
    const size_t groups=(channels+511)/512,n=groups*32;
    int ports=32;
    if(io.zero_narrow_enabled){
        ports=q36_active_ports(channels);
        if(ports<32)q36_ensure_zero_padding(io,local,n,ports);
        io.zero_skipped_writes+=32-ports;
    }
    io.reserve(n);
    for(int port=0;port<ports;++port) {
        uint16_t* dst=reinterpret_cast<uint16_t*>(io.buffer+(local&4095));
        for(size_t g=0;g<groups;++g)for(int lane=0;lane<16;++lane) {
            size_t ch=g*512+port*16+lane;dst[g*16+lane]=ch<size_t(channels)?q36_half(x[ch]):0;
        }
        io.transfer(true,uint64_t(port)*(1ull<<28)+local,n);
    }
}
static void q36_receive_feature(Q36NativeIO& io,float* x,int channels,uint64_t local) {
    Q36IOTag tag(io,Q36NativeIO::IO_RESULT_READ);
    const size_t groups=(channels+511)/512,n=groups*32;
    int ports=io.zero_narrow_enabled?q36_active_ports(channels):32;
    io.zero_skipped_reads+=32-ports;
    for(int port=0;port<ports;++port) {
        io.transfer(false,uint64_t(port)*(1ull<<28)+local,n);
        const uint16_t* src=reinterpret_cast<uint16_t*>(io.buffer+(local&4095));
        for(size_t g=0;g<groups;++g)for(int lane=0;lane<16;++lane) {
            size_t ch=g*512+port*16+lane;if(ch<size_t(channels))x[ch]=q36_float(src[g*16+lane]);
        }
    }
}
static void q36_clear_feature(Q36NativeIO& io,int channels,uint64_t local) {
    const size_t n=((channels+511)/512)*32;io.reserve(n);memset(io.buffer+(local&4095),0,n);
    for(int port=0;port<32;++port)io.transfer(true,uint64_t(port)*(1ull<<28)+local,n);
}
extern "C" void* q36_io_open() {
    auto* io=new Q36NativeIO;
    io->h2c=open("/dev/xdma0_h2c_0",O_RDWR|O_CLOEXEC);
    io->c2h=open("/dev/xdma0_c2h_0",O_RDWR|O_CLOEXEC);
    if(io->h2c<0||io->c2h<0){error="cannot open native DMA channels";delete io;return nullptr;}
    return io;
}
extern "C" void q36_io_close(void* p) { delete static_cast<Q36NativeIO*>(p); }
extern "C" void q36_io_stats(void* p,uint64_t* counts,double* seconds) {
    auto& io=*static_cast<Q36NativeIO*>(p);counts[0]=io.calls;counts[1]=io.bytes;
    seconds[0]=io.dma_seconds;seconds[1]=io.exec_seconds;
}
extern "C" void q36_io_breakdown(void* p,uint64_t* counts,double* seconds) {
    auto& io=*static_cast<Q36NativeIO*>(p);
    for(int i=0;i<Q36NativeIO::IO_CATEGORIES;++i) {
        counts[2*i]=io.tag_calls[i];counts[2*i+1]=io.tag_bytes[i];seconds[i]=io.tag_seconds[i];
    }
}
extern "C" void q36_kn_stats(void* p,uint64_t* counts) {
    auto& io=*static_cast<Q36NativeIO*>(p);
    counts[0]=io.kn_generation;counts[1]=io.kn_cold_calls;counts[2]=io.kn_warm_calls;
    counts[3]=io.kn_k_bytes;counts[4]=io.kn_k_beats;counts[5]=io.kn_witness_failures;
    counts[6]=io.kn_witness_windows;counts[7]=io.kn_witness_failed_windows;
}
extern "C" int q36_kn_set_witness(void* p,int enabled) {
    if(!p||enabled<0||enabled>1){error="Invalid K-narrow witness flag";return -1;}
    auto& io=*static_cast<Q36NativeIO*>(p);io.kn_witness_enabled=enabled!=0;return 0;
}
extern "C" int q36_set_zero_narrow(void* p,int enabled) {
    if(!p||enabled<0||enabled>1){error="Invalid zero padding narrow flag";return -1;}
    // Diagnostic A/B switch: disabled restores the original 32-port form.
    auto& io=*static_cast<Q36NativeIO*>(p);io.zero_narrow_enabled=enabled!=0;return 0;
}
extern "C" void q36_zero_stats(void* p,uint64_t* counts) {
    if(!p||!counts)return;
    auto& io=*static_cast<Q36NativeIO*>(p);
    counts[0]=io.zero_cold_inits;counts[1]=io.zero_skipped_writes;
    counts[2]=io.zero_skipped_reads;counts[3]=io.zero_witness_failures;
    uint64_t ready=0;for(const auto& window:io.zero_windows)ready+=window.ready;
    counts[4]=ready;counts[5]=io.zero_windows.size();counts[6]=io.narrow_read_skips;
}
extern "C" int q36_active_ports_probe(int channels) { return q36_active_ports(channels); }
extern "C" int q36_graph_io(HANDLE h,void* opaque,int graph,const uint64_t* parameters,
    const float* input,int chin,uint64_t input_address,const uint64_t* outputs,
    const int* channels,int count,float* result,int clear_output) {
    try {
        if(!h||!opaque||!parameters||!input||!outputs||!channels||!result||chin<=0||count<=0)
            throw std::runtime_error("invalid native graph I/O bindings");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        q36_upload_feature(io,input,chin,input_address);
        if(clear_output)for(int i=0;i<count;++i)q36_clear_feature(io,channels[i],outputs[i]);
        auto started=std::chrono::steady_clock::now();
        if(q36_run_backend_graph(h,graph,parameters,input_address,outputs))throw std::runtime_error("unknown native graph");
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        size_t offset=0;
        for(int i=0;i<count;++i){q36_receive_feature(io,result+offset,channels[i],outputs[i]);offset+=channels[i];}
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
