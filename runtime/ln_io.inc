// Created by hanjunyi
// Native bridge for the generated Qwen3.6 RMSNorm NPU graphs.
// LN weight/bias planes are uploaded once per (layer,kind) by the Python side.
static constexpr uint64_t LN_INPUT=0x0fd80000,LN_OUTPUT=0x0fd84000;

extern "C" int q36_ln_apply(HANDLE h,void* opaque,int kind,const float* x,
    uint64_t weight_addr,float* output) {
    try {
        if(!h||!opaque||kind<0||kind>2||!x||!output)throw std::runtime_error("Invalid LN input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const int channels[3]={2048,4096,512};
        q36_upload_feature(io,x,channels[kind],LN_INPUT);
        auto started=std::chrono::steady_clock::now();
        switch(kind){
            case 0:q36_ln_bind(h,LN_INPUT,weight_addr,LN_OUTPUT);break;
            case 1:q36_ln_head_q_bind(h,LN_INPUT,weight_addr,LN_OUTPUT);break;
            case 2:q36_ln_head_k_bind(h,LN_INPUT,weight_addr,LN_OUTPUT);break;
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,output,channels[kind],LN_OUTPUT);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
