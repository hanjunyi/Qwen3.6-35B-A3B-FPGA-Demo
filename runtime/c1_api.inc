// Created by hanjunyi
extern "C" int q36_c1_graph(HANDLE device,const uint64_t* inputs,const uint64_t* params,uint64_t output) {
    try {
        if(!device||!inputs||!params)throw std::runtime_error("Invalid C1 bindings");
        q36_c1_run(device,inputs,params,output);return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_c1_fused_graph(HANDLE device,const uint64_t* inputs,const uint64_t* params,uint64_t output) {
    try {
        if(!device||!inputs||!params)throw std::runtime_error("Invalid fused C1 bindings");
        q36_c1_fused_run(device,inputs,params,output);return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
