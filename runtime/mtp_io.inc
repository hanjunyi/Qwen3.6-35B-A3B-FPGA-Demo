// Created by hanjunyi
// Multi-token logits readback streams per-port, no fullFP32 logits matrix.
extern "C" int q36_mtp_norm_rows(HANDLE h,void* opaque,const float* hidden,int tokens,uint64_t norm,float* result) {
    try {
        if(!h||!opaque||!hidden||!result||tokens<1||tokens>9)throw std::runtime_error("Invalid MTP norm rows");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const uint64_t input=0x0ee00000,output=0x0e100000;const size_t bytes=4*tokens*32;
        io.reserve(bytes);
        for(int port=0;port<32;++port) {
            auto* dst=reinterpret_cast<uint16_t*>(io.buffer+(input&4095));
            for(int group=0;group<4;++group)for(int t=0;t<tokens;++t)for(int lane=0;lane<16;++lane)
                dst[(group*tokens+t)*16+lane]=q36_half(hidden[t*2048+group*512+port*16+lane]);
            io.transfer(true,uint64_t(port)*(1ull<<28)+input,bytes);
        }
        uint64_t params[1]={norm};auto started=std::chrono::steady_clock::now();
        if(q36_mtp_bind(h,0,tokens,params,input,output))throw std::runtime_error("Missing multirow norm graph");
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        for(int port=0;port<32;++port) {
            io.transfer(false,uint64_t(port)*(1ull<<28)+output,bytes);
            const auto* src=reinterpret_cast<const uint16_t*>(io.buffer+(output&4095));
            for(int group=0;group<4;++group)for(int t=0;t<tokens;++t)for(int lane=0;lane<16;++lane)
                result[t*2048+group*512+port*16+lane]=q36_float(src[(group*tokens+t)*16+lane]);
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_mtp_head_rows(HANDLE h,void* opaque,const float* hidden,int tokens,
    uint64_t weight,uint64_t bn,int* ids) {
    try {
        if(!h||!opaque||!hidden||!ids||tokens<1||tokens>9)throw std::runtime_error("Invalid MTP head rows");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const uint64_t input=0x0ee00000,output=0x0e000000;
        const int groups=4;
        const size_t bytes=size_t(groups)*tokens*32;io.reserve(bytes);
        for(int port=0;port<32;++port) {
            auto* dst=reinterpret_cast<uint16_t*>(io.buffer+(input&4095));
            for(int group=0;group<groups;++group)for(int t=0;t<tokens;++t)for(int lane=0;lane<16;++lane)
                dst[(group*tokens+t)*16+lane]=q36_half(hidden[t*2048+group*512+port*16+lane]);
            io.transfer(true,uint64_t(port)*(1ull<<28)+input,bytes);
        }
        uint64_t params[2]={weight,bn};auto started=std::chrono::steady_clock::now();
        if(q36_mtp_bind(h,1,tokens,params,input,output))throw std::runtime_error("Missing MTP head graph");
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        std::vector<float> maximum(tokens,-INFINITY);std::fill(ids,ids+tokens,-1);
        const int blocks=(248320+511)/512;const size_t out_bytes=size_t(blocks)*tokens*32;
        for(int port=0;port<32;++port) {
            io.transfer(false,uint64_t(port)*(1ull<<28)+output,out_bytes);
            const auto* src=reinterpret_cast<const uint16_t*>(io.buffer+(output&4095));
            for(int block=0;block<blocks;++block)for(int t=0;t<tokens;++t)for(int lane=0;lane<16;++lane) {
                int id=block*512+port*16+lane;if(id>=248320)continue;
                float score=q36_float(src[(block*tokens+t)*16+lane]);
                if(!std::isfinite(score))throw std::runtime_error("Nonfinite MTP verification logits");
                if(score>maximum[t]||(score==maximum[t]&&(ids[t]<0||id<ids[t]))) {maximum[t]=score;ids[t]=id;}
            }
        }
        for(int t=0;t<tokens;++t)if(ids[t]<0)throw std::runtime_error("Missing per-row MTP argmax");
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
