// Created by hanjunyi
// 30b-style resident full-attention chain: one native entry runs the generated
// q36_fa_full (10 CSR steps), q36_fa_gate (3 steps), and the o_proj MVM step in
// sequence with HBM-resident intermediates; only the final attention output is
// read back. All register configuration lives in the generated .h files.
static constexpr uint64_t FA_RES_GATE=0x0fb00000;
static constexpr uint64_t FA_RES_SCALE=0x0fb10000;
static constexpr uint64_t FA_RES_LUT=0x0fb20000;
static constexpr uint64_t FA_RES_BN=0x0fb30000;
static constexpr uint64_t FA_RES_SCRATCH=0x0fb40000;
static constexpr uint64_t FA_RES_CTX=0x0fac0000;
static constexpr uint64_t FA_RES_ATTN=0x0fae0000;

extern "C" int q36_fa_resident_io(HANDLE h,void* opaque,int layer,int token,int last_token,
    const float* q0,const float* q1,const float* k0,const float* k1,
    const float* v0,const float* v1,const float* gate,
    const uint64_t* params,float* attention) {
    try {
        if(!h||!opaque||layer<0||layer>=40||token<=0||token>64||last_token<0||last_token+token>2048||
           !q0||!q1||!k0||!k1||!v0||!v1||!gate||!params||!attention)
            throw std::runtime_error("Invalid resident attention input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const float* inputs[6]={q0,k0,q1,k1,v0,v1};
        const int channels[6]={2048,256,2048,256,256,256};
        uint64_t hbm[6];
        for(int i=0;i<6;++i) {
            hbm[i]=FA_INPUT_BASE+uint64_t(i)*FA_INPUT_STRIDE;
            q36_upload_feature(io,inputs[i],channels[i],hbm[i]);
        }
        q36_upload_feature(io,gate,4096,FA_RES_GATE);
        uint64_t runtime[5];
        for(int i=0;i<5;++i)runtime[i]=FA_SCRATCH_BASE+uint64_t(i)*FA_SCRATCH_STRIDE;
        runtime[4]=runtime[3]+128; // compact: two 2048-channel outputs -> one 4096-channel ctx
        uint64_t hbm_cache[4];
        for(int i=0;i<4;++i)
            hbm_cache[i]=FA_KV_BASE+uint64_t(layer/4)*FA_KV_LAYER_STRIDE+uint64_t(i)*0x8000;
        auto started=std::chrono::steady_clock::now();
        q36_fa_full_bind(h,token,last_token,hbm,runtime,hbm_cache);
        uint64_t gate_in[2]={runtime[3],FA_RES_GATE};
        uint64_t gate_p[3]={params[0],params[1],FA_RES_SCRATCH};
        uint64_t gate_out[1]={FA_RES_CTX};
        q36_fa_gate_bind(h,gate_in,gate_p,gate_out);
        uint64_t oproj_p[2]={params[2],params[3]};
        uint64_t oproj_out[1]={FA_RES_ATTN};
        if(q36_run_backend_graph(h,11,oproj_p,FA_RES_CTX,oproj_out))
            throw std::runtime_error("Missing o_proj graph");
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,attention,2048,FA_RES_ATTN);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Diagnostic: run only the FA core with the compact runtime3/4 binding and
// read back its two 2048-channel outputs, to verify the compact layout matches
// the original q36_fa_io before the gate/scale/o_proj chain is appended.
extern "C" int q36_fa_resident_core_io(HANDLE h,void* opaque,int layer,int token,int last_token,
    const float* q0,const float* q1,const float* k0,const float* k1,
    const float* v0,const float* v1,float* out0,float* out1) {
    try {
        if(!h||!opaque||!out0||!out1)throw std::runtime_error("Invalid resident core probe");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const float* inputs[6]={q0,k0,q1,k1,v0,v1};
        const int channels[6]={2048,256,2048,256,256,256};
        uint64_t hbm[6];
        for(int i=0;i<6;++i){hbm[i]=FA_INPUT_BASE+uint64_t(i)*FA_INPUT_STRIDE;
            q36_upload_feature(io,inputs[i],channels[i],hbm[i]);}
        uint64_t runtime[5];
        for(int i=0;i<5;++i)runtime[i]=FA_SCRATCH_BASE+uint64_t(i)*FA_SCRATCH_STRIDE;
        runtime[4]=runtime[3]+128;
        uint64_t hbm_cache[4];
        for(int i=0;i<4;++i)
            hbm_cache[i]=FA_KV_BASE+uint64_t(layer/4)*FA_KV_LAYER_STRIDE+uint64_t(i)*0x8000;
        q36_fa_full_bind(h,token,last_token,hbm,runtime,hbm_cache);
        q36_receive_feature(io,out0,2048,runtime[3]);
        q36_receive_feature(io,out1,2048,runtime[4]);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Diagnostic: bind q36_fa_gate symbols to the resident addresses, run only the
// sigmoid ACT step, and read back its 4096-channel result for layout checks.
extern "C" int q36_fa_resident_act_probe(HANDLE h,void* opaque,const float* gate,float* output) {
    try {
        if(!h||!opaque||!gate||!output)throw std::runtime_error("Invalid ACT probe");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        q36_upload_feature(io,gate,4096,FA_RES_GATE);
        q36_fa_gate::hbm1=FA_RES_GATE;q36_fa_gate::hbm2=FA_RES_LUT;
        q36_fa_gate::runtime0=FA_RES_CTX;q36_fa_gate::runtime1=FA_RES_SCRATCH;
        q36_fa_gate::activate_step_1(h);
        q36_receive_feature(io,output,4096,FA_RES_CTX);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
