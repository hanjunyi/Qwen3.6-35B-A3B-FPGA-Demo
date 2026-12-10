// Created by hanjunyi
// K-narrow transport for staged GDN recurrence. Cold step supplies positive
// zero padding; warm steps keep the K-column on one active port and reuse the
// cold padding on all other ports. Generated graph bindings provide the starts.
static constexpr uint64_t KN_CONTROL=0x0e800000;
static constexpr size_t KN_CONTROL_BYTES=0x44000;
static constexpr size_t KN_TAIL_OFFSET=0x20000;
static constexpr size_t KN_TAIL_BYTES=0x4000;
static constexpr size_t KN_NONK_BYTES=KN_TAIL_OFFSET+KN_TAIL_BYTES;
static constexpr size_t KN_K_OFFSET=KN_NONK_BYTES;
static constexpr size_t KN_K_BYTES=KN_CONTROL_BYTES-KN_K_OFFSET;

extern "C" int q36_kn_set_phase(void* opaque,int warm,int cold_required) {
    try {
        if(!opaque||warm<0||warm>1||cold_required<0||cold_required>1)
            throw std::runtime_error("Invalid K-narrow phase");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        if(cold_required){
            if(io.kn_padding_ready)++io.kn_generation;
            io.kn_padding_ready=false;
        }
        // Padding belongs to the shared control window, not to one GDN layer.
        // The first call after invalidation is cold; later layers can be warm.
        io.kn_phase=(warm||io.kn_padding_ready)?1:0;
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

extern "C" int q36_kn_conv_silu_io(HANDLE h,void* opaque,int layer,int ring,
    const float* raw,const uint64_t* params,float* mixed) {
    try {
        if(!h||!opaque||layer<0||layer>=40||ring<0||ring>=3||!raw||!params||!mixed)
            throw std::runtime_error("Invalid K-narrow convolution");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        uint64_t history=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+2*32*C_HEAD;
        q36_upload_feature(io,raw,8192,0x0e500000);
        uint64_t inputs[4]={history+uint64_t(ring)*512,history+uint64_t((ring+1)%3)*512,
                            history+uint64_t((ring+2)%3)*512,0x0e500000};
        auto started=std::chrono::steady_clock::now();
        q36_kn_conv_silu_bind(h,inputs,0x0e510000,params);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,mixed,8192,0x0e510000);
        q36_upload_feature(io,raw,8192,history+uint64_t(ring)*512);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Host control image for one port. The alpha half-plane is a broadcast of 32
// scalar FP16 gates; convert each gate once and fill its 2048 half slots instead
// of calling q36_half 65536 times per port. The template is shared by all ports
// in the same recurrent call. Only bytes that are actually transferred are
// written: full control on cold / K-carrying port, nonK prefix on warm ports.
// Layout matches the generated graphs exactly; no arithmetic or CSR change.
extern "C" int q36_kn_pack_control(void* host_buffer,int port,int full,int k_port,
    const float* query,const float* key,const float* value,
    const float* alpha,const float* beta) {
    if(!host_buffer||port<0||port>=8||full<0||full>1||k_port<0||k_port>1||
       !query||!key||!value||!alpha||!beta)return -1;
    uint8_t* base=static_cast<uint8_t*>(host_buffer);
    uint16_t* alpha16=reinterpret_cast<uint16_t*>(base+KN_CONTROL_BYTES);
    for(int head=0;head<32;++head)
        std::fill_n(alpha16+head*2048,2048,q36_half(alpha[head]));
    uint16_t* halves=reinterpret_cast<uint16_t*>(base);
    memcpy(halves,alpha16,KN_TAIL_OFFSET);
    memset(base+KN_TAIL_OFFSET,0,KN_TAIL_BYTES);
    if(full)memset(base+KN_K_OFFSET,0,KN_K_BYTES);
    constexpr float SCALE=1024.f,Q_SCALE=16.f;
    for(int head=0;head<32;++head) {
        if(k_port)for(int row=0;row<128;++row)
            halves[KN_K_OFFSET/2+head*2048+row*16]=q36_half(key[head*128+row]);
        for(int lane=0;lane<16;++lane) {
            int d=head*128+port*16+lane,offset=head*16+lane;
            halves[KN_TAIL_OFFSET/2+offset]=q36_half(value[d]*SCALE);
            halves[(KN_TAIL_OFFSET+0x1000)/2+offset]=q36_half(key[d]);
            halves[(KN_TAIL_OFFSET+0x2000)/2+offset]=q36_half(beta[head]);
            halves[(KN_TAIL_OFFSET+0x3000)/2+offset]=q36_half(query[d]*Q_SCALE);
        }
    }
    return 0;
}
// Diagnostic byte-for-byte reference of the previous per-port loop. It is used
// only by the host packing regression and never by inference.
extern "C" int q36_kn_pack_control_reference(void* host_buffer,int port,
    const float* query,const float* key,const float* value,
    const float* alpha,const float* beta) {
    if(!host_buffer||port<0||port>=8||!query||!key||!value||!alpha||!beta)return -1;
    uint8_t* base=static_cast<uint8_t*>(host_buffer);
    memset(base,0,KN_CONTROL_BYTES);
    uint16_t* halves=reinterpret_cast<uint16_t*>(base);
    constexpr float SCALE=1024.f,Q_SCALE=16.f;
    for(int head=0;head<32;++head) {
        for(int row=0;row<128;++row)for(int lane=0;lane<16;++lane)
            halves[head*2048+row*16+lane]=q36_half(alpha[head]);
        if(port==0)for(int row=0;row<128;++row)
            halves[KN_K_OFFSET/2+head*2048+row*16]=q36_half(key[head*128+row]);
        for(int lane=0;lane<16;++lane) {
            int d=head*128+port*16+lane,offset=head*16+lane;
            halves[KN_TAIL_OFFSET/2+offset]=q36_half(value[d]*SCALE);
            halves[(KN_TAIL_OFFSET+0x1000)/2+offset]=q36_half(key[d]);
            halves[(KN_TAIL_OFFSET+0x2000)/2+offset]=q36_half(beta[head]);
            halves[(KN_TAIL_OFFSET+0x3000)/2+offset]=q36_half(query[d]*Q_SCALE);
        }
    }
    return 0;
}

static bool kn_zero_witness(Q36NativeIO& io,int port,uint64_t local,bool allow_lane0) {
    const size_t n=4096,row_bytes=32;
    io.transfer(false,uint64_t(port)*(1ull<<28)+local,n);
    const auto* p=io.buffer+(local&4095);
    size_t failed=0;
    // Engineering5 positive-zero window analogue: one 32 B HBM row is one
    // witness window (128 windows per 4096 B port window). lane0 may carry the
    // K-column value on the K-carrying port, so bytes 2..31 must stay zero.
    for(size_t row=0;row<n;row+=row_bytes) {
        ++io.kn_witness_windows;
        bool bad=false;
        for(size_t byte=allow_lane0?2:0;byte<row_bytes;++byte)
            if(p[row+byte]){bad=true;break;}
        if(bad)++failed;
    }
    io.kn_witness_failed_windows+=failed;
    return failed==0;
}

extern "C" int q36_kn_recurrent(HANDLE h,void* opaque,int layer,int bank,
    const float* query,const float* key,const float* value,const float* alpha,
    const float* beta,float* output) {
    try {
        if(!h||!opaque||layer<0||layer>=40||bank<0||bank>1||!query||!key||!value||!alpha||!beta||!output)
            throw std::runtime_error("Invalid K-narrow recurrent input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const bool warm=io.kn_phase!=0;
        const uint64_t decay=0x0e600000,outer=0x0e620000;
        const uint64_t prediction=0x0e640000,delta=0x0e641000,y=0x0e642000;
        io.reserve(KN_CONTROL_BYTES+KN_TAIL_OFFSET+4096);
        if(!warm||!io.kn_padding_ready) {
            auto* zeros=io.buffer+(KN_CONTROL&4095);
            memset(zeros,0,KN_CONTROL_BYTES);
            for(int port=0;port<32;++port)
                io.transfer(true,uint64_t(port)*(1ull<<28)+KN_CONTROL,KN_CONTROL_BYTES);
            for(int port=0;port<32;++port)
                if(!kn_zero_witness(io,port,KN_CONTROL+KN_K_OFFSET,false)){
                    ++io.kn_witness_failures;throw std::runtime_error("K-narrow cold padding witness failed");
                }
            io.kn_padding_ready=true;
        }
        for(int port=0;port<8;++port) {
            const bool full=!warm||port==0;
            if(q36_kn_pack_control(io.buffer,port,int(full),int(port==0),
                                   query,key,value,alpha,beta)){
                error="K-narrow control packing failed";return -1;
            }
            if(full){
                io.transfer(true,uint64_t(port)*(1ull<<28)+KN_CONTROL,KN_CONTROL_BYTES);
            }else{
                // alpha + value/key/beta/query are contiguous before K-column.
                io.transfer_at(true,uint64_t(port)*(1ull<<28)+KN_CONTROL,KN_NONK_BYTES,0);
            }
        }
        if(warm&&io.kn_witness_enabled){
            for(int port=1;port<8;++port)
                if(!kn_zero_witness(io,port,KN_CONTROL+KN_K_OFFSET,false)){
                    ++io.kn_witness_failures;throw std::runtime_error("K-narrow warm padding witness failed");
                }
            if(!kn_zero_witness(io,0,KN_CONTROL+KN_K_OFFSET,true)){
                ++io.kn_witness_failures;throw std::runtime_error("K-narrow warm lane witness failed");
            }
        }
        uint64_t old=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(bank)*32*C_HEAD;
        uint64_t next=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(1-bank)*32*C_HEAD;
        auto started=std::chrono::steady_clock::now();
        uint64_t inputs[3]={old,KN_CONTROL,0};q36_kn_decay_bind(h,inputs,decay);
        for(int head=0;head<32;++head) {
            uint64_t in[2]={KN_CONTROL+KN_TAIL_OFFSET+0x1000+uint64_t(head)*32,
                            decay+uint64_t(head)*C_HEAD};
            q36_kn_read_bind(h,in,prediction+uint64_t(head)*32);
        }
        uint64_t di[3]={KN_CONTROL+KN_TAIL_OFFSET,prediction,KN_CONTROL+KN_TAIL_OFFSET+0x2000};
        q36_kn_delta_bind(h,di,delta);
        for(int head=0;head<32;++head) {
            uint64_t in[2]={KN_CONTROL+KN_K_OFFSET+uint64_t(head)*C_HEAD,
                            delta+uint64_t(head)*32};
            q36_kn_outer_bind(h,in,outer+uint64_t(head)*C_HEAD);
        }
        uint64_t ui[2]={decay,outer};q36_kn_update_bind(h,ui,next);
        for(int head=0;head<32;++head) {
            uint64_t in[2]={KN_CONTROL+KN_TAIL_OFFSET+0x3000+uint64_t(head)*32,
                            next+uint64_t(head)*C_HEAD};
            q36_kn_read_bind(h,in,y+uint64_t(head)*32);
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        constexpr float SCALE=1024.f,Q_SCALE=16.f;
        for(int port=0;port<8;++port) {
            io.transfer(false,uint64_t(port)*(1ull<<28)+y,1024);
            const auto* src=reinterpret_cast<const uint16_t*>(io.buffer+(y&4095));
            for(int head=0;head<32;++head)for(int lane=0;lane<16;++lane)
                output[head*128+port*16+lane]=q36_float(src[head*16+lane])/(SCALE*Q_SCALE);
        }
        if(warm){++io.kn_warm_calls;io.kn_k_bytes+=KN_K_BYTES;io.kn_k_beats+=KN_K_BYTES/32;}
        else{++io.kn_cold_calls;io.kn_k_bytes+=8*KN_K_BYTES;io.kn_k_beats+=8*KN_K_BYTES/32;}
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
