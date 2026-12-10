// Created by hanjunyi
// Native bridge for the generated Qwen3.6 full-attention NPU graph.
// Host lays out/normalizes inputs, applies analytic partial-RoPE64 and the
// sigmoid output gate (QWEN3_LN_CPU_LAYERS-style precision path); NPU owns
// KV cache, QK, softmax and AV arithmetic.
static constexpr uint64_t FA_INPUT_BASE=0x0fa10000,FA_INPUT_STRIDE=0x1000;
static constexpr uint64_t FA_SCRATCH_BASE=0x0fa20000,FA_SCRATCH_STRIDE=0x20000;
static constexpr uint64_t FA_KV_BASE=0x0fc00000,FA_KV_LAYER_STRIDE=0x20000;

extern "C" int q36_fa_io(HANDLE h,void* opaque,int layer,int token,int last_token,
    const float* q0,const float* q1,const float* k0,const float* k1,
    const float* v0,const float* v1,float* out0,float* out1) {
    try {
        if(!h||!opaque||layer<0||layer>=40||token<=0||token>64||last_token<0||last_token+token>2048||
           !q0||!q1||!k0||!k1||!v0||!v1||!out0||!out1)
            throw std::runtime_error("Invalid full-attention NPU input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const float* inputs[6]={q0,k0,q1,k1,v0,v1};
        const int channels[6]={2048,256,2048,256,256,256};
        uint64_t hbm[6];
        for(int i=0;i<6;++i) {
            hbm[i]=FA_INPUT_BASE+uint64_t(i)*FA_INPUT_STRIDE;
            q36_upload_feature(io,inputs[i],channels[i],hbm[i]);
        }
        uint64_t runtime[5];
        for(int i=0;i<5;++i)runtime[i]=FA_SCRATCH_BASE+uint64_t(i)*FA_SCRATCH_STRIDE;
        uint64_t hbm_cache[4];
        for(int i=0;i<4;++i)
            hbm_cache[i]=FA_KV_BASE+uint64_t(layer/4)*FA_KV_LAYER_STRIDE+uint64_t(i)*0x8000;
        auto started=std::chrono::steady_clock::now();
        q36_fa_full_bind(h,token,last_token,hbm,runtime,hbm_cache);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,out0,2048,runtime[3]);
        q36_receive_feature(io,out1,2048,runtime[4]);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Diagnostic: set the same address binding, run one generated step, read back.
extern "C" int q36_fa_probe(HANDLE h,void* opaque,int layer,int step,int token,int last_token,
    uint64_t read_addr,int channels,float* output) {
    try {
        if(!h||!opaque||step<1||step>10||channels<=0||channels>8192||!output)
            throw std::runtime_error("Invalid full-attention probe");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        uint64_t hbm[6];for(int i=0;i<6;++i)hbm[i]=FA_INPUT_BASE+uint64_t(i)*FA_INPUT_STRIDE;
        uint64_t runtime[5];for(int i=0;i<5;++i)runtime[i]=FA_SCRATCH_BASE+uint64_t(i)*FA_SCRATCH_STRIDE;
        uint64_t hbm_cache[4];
        for(int i=0;i<4;++i)hbm_cache[i]=FA_KV_BASE+uint64_t(layer/4)*FA_KV_LAYER_STRIDE+uint64_t(i)*0x8000;
        q36_fa_full::hbm0=hbm[0];q36_fa_full::hbm1=hbm[1];q36_fa_full::hbm2=hbm[2];
        q36_fa_full::hbm3=hbm[3];q36_fa_full::hbm4=hbm[4];q36_fa_full::hbm5=hbm[5];
        q36_fa_full::runtime0=runtime[0];q36_fa_full::runtime1=runtime[1];
        q36_fa_full::runtime2=runtime[2];q36_fa_full::runtime3=runtime[3];
        q36_fa_full::runtime4=runtime[4];
        q36_fa_full::hbm_cache0=hbm_cache[0];q36_fa_full::hbm_cache1=hbm_cache[1];
        q36_fa_full::hbm_cache2=hbm_cache[2];q36_fa_full::hbm_cache3=hbm_cache[3];
        q36_fa_full::q0=hbm[0];q36_fa_full::k0=hbm[1];q36_fa_full::q1=hbm[2];
        q36_fa_full::k1=hbm[3];q36_fa_full::v0=hbm[4];q36_fa_full::v1=hbm[5];
        q36_fa_full::output_0=runtime[3];q36_fa_full::output_1=runtime[4];
        switch(step){
            case 1:q36_fa_full::kvcache2hbm_step_1(h,token,last_token);break;
            case 2:q36_fa_full::mvm_f16xf16_step_2(h,token,last_token);break;
            case 3:q36_fa_full::kvcache2hbm_step_3(h,token,last_token);break;
            case 4:q36_fa_full::mvm_f16xf16_step_4(h,token,last_token);break;
            case 5:q36_fa_full::elementwise_step_5(h,token,last_token);break;
            case 6:q36_fa_full::softmax_step_6(h,token,last_token);break;
            case 7:q36_fa_full::kvcache2hbm_step_7(h,token,last_token);break;
            case 8:q36_fa_full::mvm_f16xf16_step_8(h,token,last_token);break;
            case 9:q36_fa_full::kvcache2hbm_step_9(h,token,last_token);break;
            case 10:q36_fa_full::mvm_f16xf16_step_10(h,token,last_token);break;
        }
        q36_receive_feature(io,output,channels,read_addr);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Host-managed cumulative cache weight plane (item 4 diagnostic). Uploads a
// complete cache plane for one of the four generated cache storages before the
// generated kcache2hbm/vcache2hbm steps overwrite the current position.
extern "C" int q36_fa_cache_preload(HANDLE h,void* opaque,int layer,int slot,
    const float* plane,int channels) {
    try {
        if(!h||!opaque||!plane||slot<0||slot>=4||channels<=0||channels>524288)
            throw std::runtime_error("Invalid cumulative cache preload");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        uint64_t cache=FA_KV_BASE+uint64_t(layer/4)*FA_KV_LAYER_STRIDE+uint64_t(slot)*0x8000;
        q36_upload_feature(io,plane,channels,cache);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Diagnostic: read one (head,position) key/value row from a generated cache
// storage using the dlavm kvcache lowering layout (8 B/port/key, 4 dims/port,
// feature_out_head_stride=16384 B/head). No default-path behavior change.
extern "C" int q36_fa_cache_dump(HANDLE h,void* opaque,int layer,int slot,
    int head,int position,float* output) {
    try {
        if(!h||!opaque||slot<0||slot>=4||head<0||head>=2||position<0||position>=2048||!output)
            throw std::runtime_error("Invalid cache dump input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        uint64_t base=FA_KV_BASE+uint64_t(layer/4)*FA_KV_LAYER_STRIDE
                      +uint64_t(slot)*0x8000+uint64_t(head)*16384+uint64_t(position)*8;
        for(int port=0;port<32;++port) {
            io.transfer(false,uint64_t(port)*(1ull<<28)+base,8);
            const uint16_t* src=reinterpret_cast<const uint16_t*>(io.buffer+(base&4095));
            for(int d=0;d<4;++d)output[port*4+d]=q36_float(src[d]);
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Diagnostic: upload the six graph inputs for q36_fa_probe step-by-step runs.
extern "C" int q36_fa_probe_upload(HANDLE h,void* opaque,const float* q0,const float* q1,
    const float* k0,const float* k1,const float* v0,const float* v1) {
    try {
        if(!h||!opaque||!q0||!q1||!k0||!k1||!v0||!v1)throw std::runtime_error("Invalid probe upload");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const float* inputs[6]={q0,k0,q1,k1,v0,v1};
        const int channels[6]={2048,256,2048,256,256,256};
        for(int i=0;i<6;++i)
            q36_upload_feature(io,inputs[i],channels[i],FA_INPUT_BASE+uint64_t(i)*FA_INPUT_STRIDE);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Host-managed cumulative attention via generated-step scheduling (item 4).
// All seen Q/K/V are uploaded as a token batch with last_token=0, so the
// generated kcache2hbm steps rebuild the cache from scratch each call; only
// the last token's AV output is consumed by the host. No cumulative hardware
// cache state is trusted across launches.
extern "C" int q36_fa_batch_io(HANDLE h,void* opaque,int layer,int token,
    const float* q0,const float* q1,const float* k0,const float* k1,
    const float* v0,const float* v1,float* out0,float* out1) {
    try {
        if(!h||!opaque||layer<0||layer>=40||token<=0||token>32||
           !q0||!q1||!k0||!k1||!v0||!v1||!out0||!out1)
            throw std::runtime_error("Invalid batch attention input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const int big=16*token*128,small=2*token*128;
        const float* inputs[6]={q0,k0,q1,k1,v0,v1};
        const int channels[6]={big,small,big,small,small,small};
        uint64_t hbm[6];
        for(int i=0;i<6;++i){
            hbm[i]=FA_INPUT_BASE+uint64_t(i)*FA_INPUT_STRIDE;
            q36_upload_feature(io,inputs[i],channels[i],hbm[i]);
        }
        uint64_t runtime[5];
        for(int i=0;i<5;++i)runtime[i]=FA_SCRATCH_BASE+uint64_t(i)*FA_SCRATCH_STRIDE;
        uint64_t hbm_cache[4];
        for(int i=0;i<4;++i)
            hbm_cache[i]=FA_KV_BASE+uint64_t(layer/4)*FA_KV_LAYER_STRIDE+uint64_t(i)*0x8000;
        auto started=std::chrono::steady_clock::now();
        q36_fa_full_bind(h,token,0,hbm,runtime,hbm_cache);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,out0,big,runtime[3]);
        q36_receive_feature(io,out1,big,runtime[4]);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Diagnostic only: 30b-style per-slot generated graphs with static cache
// address plans. The validated production bridge stays q36_fa_full_bind.
extern "C" int q36_fa_slot_io(HANDLE h,void* opaque,int slot,int token,int last_token,
    const float* q0,const float* q1,const float* k0,const float* k1,
    const float* v0,const float* v1,float* out0,float* out1) {
    try {
        if(!h||!opaque||slot<0||slot>=10||token<=0||token>64||last_token<0||last_token+token>2048||
           !q0||!q1||!k0||!k1||!v0||!v1||!out0||!out1)
            throw std::runtime_error("Invalid per-slot attention input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const float* inputs[6]={q0,k0,q1,k1,v0,v1};
        const int channels[6]={2048,256,2048,256,256,256};
        uint64_t hbm[6];
        for(int i=0;i<6;++i){
            hbm[i]=FA_INPUT_BASE+uint64_t(i)*FA_INPUT_STRIDE;
            q36_upload_feature(io,inputs[i],channels[i],hbm[i]);
        }
        uint64_t runtime[5];
        for(int i=0;i<5;++i)runtime[i]=FA_SCRATCH_BASE+uint64_t(i)*FA_SCRATCH_STRIDE;
        auto started=std::chrono::steady_clock::now();
        q36_fa_slot_bind(h,slot,token,last_token,hbm,runtime);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,out0,2048,runtime[3]);
        q36_receive_feature(io,out1,2048,runtime[4]);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
