// Created by hanjunyi
// Native bridge for the generated MoE ACT/MUL graph. gate/up rows are uploaded
// in the standard q36_upload_feature layout; the graph owns all CSR steps.
static constexpr uint64_t MOE_ACT_GATE=0x0e950000,MOE_ACT_UP=0x0e960000;
static constexpr uint64_t MOE_ACT_LUT=0x0e970000;
static constexpr uint64_t MOE_ACT_SCRATCH=0x0e980000,MOE_ACT_OUT=0x0e990000;
static constexpr int MOE_ACT_CHANNELS=8192,MOE_ACT_ITEMS=16;

extern "C" int q36_moe_act_mul_io(HANDLE h,void* opaque,int count,
    const float* gate,const float* up,float* products) {
    try {
        if(!h||!opaque||count<1||count>128||!gate||!up||!products)
            throw std::runtime_error("Invalid MoE ACT/MUL input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        // The generated graph has a fixed 8192-channel width (16 items).
        // Always upload/read the full plane so no stale HBM channels leak in.
        std::vector<float> plane(MOE_ACT_CHANNELS), result(MOE_ACT_CHANNELS);
        for(int first=0;first<count;first+=MOE_ACT_ITEMS) {
            const int n=std::min(MOE_ACT_ITEMS,count-first);
            const int channels=n*512;
            std::fill(plane.begin(),plane.end(),0.f);
            memcpy(plane.data(),gate+uint64_t(first)*512,size_t(channels)*sizeof(float));
            q36_upload_feature(io,plane.data(),MOE_ACT_CHANNELS,MOE_ACT_GATE);
            std::fill(plane.begin(),plane.end(),0.f);
            memcpy(plane.data(),up+uint64_t(first)*512,size_t(channels)*sizeof(float));
            q36_upload_feature(io,plane.data(),MOE_ACT_CHANNELS,MOE_ACT_UP);
            uint64_t inputs[2]={MOE_ACT_GATE,MOE_ACT_UP};
            uint64_t params[2]={MOE_ACT_LUT,MOE_ACT_SCRATCH};
            uint64_t outputs[1]={MOE_ACT_OUT};
            auto tick=std::chrono::steady_clock::now();
            q36_moe_act_mul_bind(h,inputs,params,outputs);
            io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
            q36_receive_feature(io,result.data(),MOE_ACT_CHANNELS,outputs[0]);
            memcpy(products+uint64_t(first)*512,result.data(),size_t(channels)*sizeof(float));
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
