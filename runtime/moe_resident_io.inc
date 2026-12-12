// Created by hanjunyi
// 30b-style resident expert chain bridge: one native entry, one input upload,
// N generated model_run chains with device-resident intermediates, one result
// readback. All CSR configuration lives in generated_moe_resident/*.h; this
// bridge only binds addresses (weights/BN/ACT/scale planes) and dispatches.
static constexpr uint64_t MOE_RES_INPUT=0x0e900000;
static constexpr uint64_t MOE_RES_SCRATCH=0x0e910000;
static constexpr uint64_t MOE_RES_OUT=0x0e920000;
static constexpr uint64_t MOE_RES_LUT=0x0e930000;
static constexpr uint64_t MOE_RES_PLANES=0x0e940000;
static constexpr int MOE_RES_PLANGROUP_BYTES=352; // BN512 64 + scale 32 + BN2048 256
static constexpr int MOE_RES_PARAMS=11; // 8 constants + 3 device scratch rows

// reuse_input binds the chain input to the router graph's device-resident
// feature (compiler-derived Q36_ROUTER_FEATURE_ADDR), avoiding a second host
// upload of the identical scaled FP16 rows. reuse_addr must match the header.
static int q36_moe_resident_run(HANDLE h,Q36NativeIO& io,int count,int common_input,
    const float* inputs,const uint64_t* params,float* results,
    int reuse_input,uint64_t reuse_addr) {
    try {
        Q36ActiveDevice active(h);
        uint64_t input_base=MOE_RES_INPUT;
        if(reuse_input){
            if(common_input!=1||reuse_addr!=Q36_ROUTER_FEATURE_ADDR)
                throw std::runtime_error("Invalid device-resident feature reuse");
            input_base=Q36_ROUTER_FEATURE_ADDR;
        }else{
            q36_moe_upload_rows(io,inputs,common_input?1:count,2048,MOE_RES_INPUT);
        }
        auto started=std::chrono::steady_clock::now();
        for(int item=0;item<count;++item) {
            uint64_t in[1]={input_base+(common_input?0:uint64_t(item)*128)};
            uint64_t out[1]={MOE_RES_OUT+uint64_t(item)*128};
            uint64_t p[MOE_RES_PARAMS];
            for(int i=0;i<8;++i)p[i]=params[item*8+i];
            p[8]=MOE_RES_SCRATCH;
            p[9]=MOE_RES_SCRATCH+32;
            p[10]=MOE_RES_SCRATCH+64;
            q36_moe_resident_bind(h,in,p,out);
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_moe_receive_rows(io,results,count,2048,MOE_RES_OUT);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}

extern "C" int q36_moe_resident_io(HANDLE h,void* opaque,int count,int common_input,
    const float* inputs,const uint64_t* params,float* results,
    int reuse_input,uint64_t reuse_addr) {
    try {
        if(!h||!opaque||count<1||count>128||!inputs||!params||!results||
           (common_input!=0&&common_input!=1))
            throw std::runtime_error("Invalid resident MoE chain input");
        return q36_moe_resident_run(h,*static_cast<Q36NativeIO*>(opaque),count,common_input,
                                    inputs,params,results,reuse_input,reuse_addr);
    }catch(const std::exception& e){error=e.what();return -1;}
}

// Host-layout-free variant: build the 32-port BN/scale planes and the generated
// graph parameter bindings in native code instead of 9 x NumPy plane fills and
// 72 address computations per Python call. Bit-identical planes: identity_bn
// words are uint32(q36_half(gain)<<16), scale is FP16(2^8), down BN uses 1/2^8.
extern "C" int q36_moe_resident_fast_io(HANDLE h,void* opaque,int count,int common_input,
    const float* inputs,const uint64_t* weights,const float* factors,float* results,
    int reuse_input,uint64_t reuse_addr) {
    try {
        if(!h||!opaque||count<1||count>128||!inputs||!weights||!factors||!results||
           (common_input!=0&&common_input!=1))
            throw std::runtime_error("Invalid fast resident MoE chain input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const size_t bytes=(size_t)count*MOE_RES_PLANGROUP_BYTES;
        io.reserve(bytes+4096);
        const uint16_t scale_half=q36_half(256.f);
        const uint16_t inv_scale_half=q36_half(1.f/256.f);
        std::vector<uint64_t> params((size_t)count*8);
        for(int item=0;item<count;++item) {
            const size_t off=(size_t)item*MOE_RES_PLANGROUP_BYTES;
            params[item*8+0]=weights[item*3+0];              // gate_w
            params[item*8+1]=MOE_RES_PLANES+off;             // gate BN
            params[item*8+2]=MOE_RES_LUT;                    // SiLU LUT
            params[item*8+3]=weights[item*3+1];              // up_w
            params[item*8+4]=MOE_RES_PLANES+off;             // up BN
            params[item*8+5]=MOE_RES_PLANES+off+64;          // scale plane
            params[item*8+6]=weights[item*3+2];              // down_w
            params[item*8+7]=MOE_RES_PLANES+off+96;          // down BN
        }
        // One port's plane block at a time: reserve only count*352 bytes,
        // fill it and transfer before reusing the same DMA buffer.
        for(int port=0;port<32;++port) {
            auto* base=io.buffer+(MOE_RES_PLANES&4095);
            for(int item=0;item<count;++item) {
                const uint16_t inv_in=q36_half(1.f/factors[common_input?0:item]);
                const uint32_t bn_word=uint32_t(inv_in)<<16;
                const uint32_t down_word=uint32_t(inv_scale_half)<<16;
                auto* dst=base+(size_t)item*MOE_RES_PLANGROUP_BYTES;
                auto* bn=reinterpret_cast<uint32_t*>(dst);
                for(int w=0;w<16;++w)bn[w]=bn_word;
                auto* sc=reinterpret_cast<uint16_t*>(dst+64);
                for(int w=0;w<16;++w)sc[w]=scale_half;
                auto* db=reinterpret_cast<uint32_t*>(dst+96);
                for(int w=0;w<64;++w)db[w]=down_word;
            }
            io.transfer(true,uint64_t(port)*(1ull<<28)+MOE_RES_PLANES,bytes);
        }
        return q36_moe_resident_run(h,io,count,common_input,inputs,params.data(),
                                    results,reuse_input,reuse_addr);
    }catch(const std::exception& e){error=e.what();return -1;}
}
