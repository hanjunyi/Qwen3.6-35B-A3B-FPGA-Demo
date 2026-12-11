// Created by hanjunyi
// 30b-style resident expert chain bridge: one native entry, one input upload,
// N generated model_run chains with device-resident intermediates, one result
// readback. All CSR configuration lives in generated_moe_resident/*.h; this
// bridge only binds addresses (weights/BN/ACT/scale planes) and dispatches.
static constexpr uint64_t MOE_RES_INPUT=0x0e900000;
static constexpr uint64_t MOE_RES_SCRATCH=0x0e910000;
static constexpr uint64_t MOE_RES_OUT=0x0e920000;
static constexpr int MOE_RES_PARAMS=11; // 8 constants + 3 device scratch rows

// reuse_input binds the chain input to the router graph's device-resident
// feature (compiler-derived Q36_ROUTER_FEATURE_ADDR), avoiding a second host
// upload of the identical scaled FP16 rows. reuse_addr must match the header.
extern "C" int q36_moe_resident_io(HANDLE h,void* opaque,int count,int common_input,
    const float* inputs,const uint64_t* params,float* results,
    int reuse_input,uint64_t reuse_addr) {
    try {
        if(!h||!opaque||count<1||count>128||!inputs||!params||!results||
           (common_input!=0&&common_input!=1))
            throw std::runtime_error("Invalid resident MoE chain input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        // One feature upload for all items (or one shared input).
        const float* rows[1]={inputs};
        const int channels[1]={2048*(common_input?1:count)};
        (void)rows;(void)channels;
        // q36_moe_upload_rows handles the [row,group,lane] layout used by the
        // generated mvm_f16xi4 graph when the input has 2048 channels.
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
