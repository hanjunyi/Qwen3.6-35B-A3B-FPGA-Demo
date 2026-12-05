// Created by hanjunyi
extern "C" int q36_lm_native(HANDLE h,void* opaque,const float* input,uint64_t weight,
    uint64_t bn,uint64_t input_addr,uint64_t output_addr,int* token,float* logits) {
    try {
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        q36_upload_feature(io,input,2048,input_addr);
        q36_lm_head_argmax::hbm0=weight;q36_lm_head_argmax::hbm1=bn;
        q36_lm_head_argmax::runtime0=input_addr;q36_lm_head_argmax::runtime1=output_addr;
        auto started=std::chrono::steady_clock::now();
        q36_lm_head_argmax::model_run(h);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        *token=int(CSB_Read(h,40));
        if(logits)q36_receive_feature(io,logits,248320,output_addr);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_expert_native(HANDLE h,void* opaque,const float* input,
    const uint64_t* params,uint64_t input_addr,uint64_t output_addr,float* result) {
    try {
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        q36_expert_fused::hbm0=input_addr;
        q36_expert_fused::hbm1=params[0];q36_expert_fused::hbm2=params[1];
        q36_expert_fused::hbm3=params[2];q36_expert_fused::hbm4=params[3];
        q36_expert_fused::hbm5=params[4];q36_expert_fused::hbm6=params[5];q36_expert_fused::hbm7=params[6];
        q36_expert_fused::runtime3=output_addr;
        q36_upload_feature(io,input,2048,input_addr);
        auto started=std::chrono::steady_clock::now();q36_expert_fused::model_run(h);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,result,2048,output_addr);return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
