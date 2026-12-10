// Created by hanjunyi
// Native bridge for the three NPU full-attention arithmetic offload graphs:
// kind0/1 512-wide padded per-head RMSNorm, kind2/3 qwen partial-RoPE64 on the
// first 128-dim subhead, kind4 sigmoid output gate * context.
// All CSR steps/model_run come from generated_fa_offload headers; the host only
// formats features, packs the analytic pew/LUT planes and reads results back.
// The [heads,1,128] rope graph uses the standard q36_upload_feature layout
// (groups of 512 channels, head groups packed into the 32 ports), verified
// against an identity/rotation pew plane by tools/probe_fa_rope.py.
static constexpr uint64_t FA_OFF_INPUT=0x0fe20000,FA_OFF_NORM_OUT=0x0fe30000;
static constexpr uint64_t FA_OFF_NORM_W=0x0fe40000,FA_OFF_NORM_W_STRIDE=0x1000;
static constexpr uint64_t FA_OFF_ROPE_OUT=0x0fe60000,FA_OFF_GATE_CTX=0x0fe80000;
static constexpr uint64_t FA_OFF_GATE_IN=0x0fe90000,FA_OFF_GATE_LUT=0x0fea0000;
static constexpr uint64_t FA_OFF_GATE_SCRATCH=0x0feb0000,FA_OFF_GATE_OUT=0x0fec0000;
static constexpr uint64_t FA_OFF_PEW=0x0fe00000;

extern "C" int q36_fa_offload(HANDLE h,void* opaque,int kind,int last_token,
    const float* first,const float* second,const uint64_t* params,float* result) {
    try {
        if(!h||!opaque||!first||!params||!result||last_token<0||last_token>=2048)
            throw std::runtime_error("Invalid full-attention offload input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        auto tick=std::chrono::steady_clock::now();
        switch(kind) {
            case 0: case 1: {
                const int rows=kind==0?16:2,channels=rows*512;
                q36_upload_feature(io,first,channels,params[0]);
                uint64_t in[1]={params[0]},p[1]={params[1]},out[1]={params[2]};
                if(kind==0)q36_fa_qnorm_bind(h,in,p,out);else q36_fa_knorm_bind(h,in,p,out);
                q36_receive_feature(io,result,channels,params[2]);
                break;
            }
            case 2: case 3: {
                const int heads=kind==2?16:2,channels=heads*128;
                q36_upload_feature(io,first,channels,params[0]);
                uint64_t in[1]={params[0]},p[1]={params[1]},out[1]={params[2]};
                if(kind==2)q36_fa_rope_q_bind(h,last_token,in,p,out);
                else q36_fa_rope_k_bind(h,last_token,in,p,out);
                q36_receive_feature(io,result,channels,params[2]);
                break;
            }
            case 4: {
                if(!second)throw std::runtime_error("Missing gate input");
                q36_upload_feature(io,first,8192,params[0]);
                q36_upload_feature(io,second,8192,params[1]);
                uint64_t in[2]={params[0],params[1]},p[2]={params[2],params[3]},
                         out[1]={params[4]};
                q36_fa_gate_mul_bind(h,in,p,out);
                q36_receive_feature(io,result,8192,params[4]);
                break;
            }
            default: throw std::runtime_error("Unknown full-attention offload kind");
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
