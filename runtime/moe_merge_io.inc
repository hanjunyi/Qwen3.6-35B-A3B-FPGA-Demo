// Created by hanjunyi
// Native bridge for the generated MoE residual/gate merge graph. Four 2048-wide
// features plus the 128B sigmoid table; output read back once.
static constexpr uint64_t MOE_MERGE_INPUT=0x0ff60000,MOE_MERGE_INPUT_STRIDE=0x1000;
static constexpr uint64_t MOE_MERGE_LUT=0x0ff90000;
static constexpr uint64_t MOE_MERGE_SCRATCH=0x0fba0000,MOE_MERGE_SCRATCH_STRIDE=0x1000;
static constexpr uint64_t MOE_MERGE_OUTPUT=0x0fbb0000;

extern "C" int q36_moe_merge_io(HANDLE h,void* opaque,const float* hidden,
    const float* routed,const float* shared,const float* scalar,float* output) {
    try {
        if(!h||!opaque||!hidden||!routed||!shared||!scalar||!output)
            throw std::runtime_error("Invalid MoE merge input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        uint64_t inputs[4];
        const float* data[4]={hidden,routed,shared,scalar};
        for(int i=0;i<4;++i){
            inputs[i]=MOE_MERGE_INPUT+uint64_t(i)*MOE_MERGE_INPUT_STRIDE;
            q36_upload_feature(io,data[i],2048,inputs[i]);
        }
        uint64_t params[3]={MOE_MERGE_LUT,MOE_MERGE_SCRATCH,
                            MOE_MERGE_SCRATCH+MOE_MERGE_SCRATCH_STRIDE};
        uint64_t outputs[1]={MOE_MERGE_OUTPUT};
        auto tick=std::chrono::steady_clock::now();
        q36_moe_merge_bind(h,inputs,params,outputs);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
        q36_receive_feature(io,output,2048,outputs[0]);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
