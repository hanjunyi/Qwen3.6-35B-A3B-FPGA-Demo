// Created by hanjunyi
// Experimental multi-head prediction/query for the K-narrow control layout.
// Included after gdn_kn_io.inc: reuse its constants, phase fields and witness.
extern "C" int q36_km_f2w_probe(HANDLE h,void* opaque,uint64_t input,uint64_t output,int split) {
    try {
        if(!h||!opaque||split<0||split>1)throw std::runtime_error("Invalid F2W probe");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        auto started=std::chrono::steady_clock::now();
        if(split)q36_kmf_split_bind(h,input,output);
        else q36_kmf_unsplit_bind(h,input,output);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_km_recurrent(HANDLE h,void* opaque,int layer,int bank,
    const float* query,const float* key,const float* value,const float* alpha,
    const float* beta,float* output) {
    try {
        if(!h||!opaque||layer<0||layer>=40||bank<0||bank>1||!query||!key||!value||!alpha||!beta||!output)
            throw std::runtime_error("Invalid multi-head K-narrow recurrent input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        Q36ActiveDevice active(h);
        const bool warm=io.kn_phase!=0;
        const uint64_t decay=0x0e600000,outer=0x0e620000;
        const uint64_t prediction=0x0e640000,delta=0x0e641000,y=0x0e642000;
        io.reserve(KN_CONTROL_BYTES+4096);
        if(!warm||!io.kn_padding_ready) {
            auto* zeros=io.buffer+(KN_CONTROL&4095);
            memset(zeros,0,KN_CONTROL_BYTES);
            for(int port=0;port<32;++port)
                io.transfer(true,uint64_t(port)*(1ull<<28)+KN_CONTROL,KN_CONTROL_BYTES);
            for(int port=0;port<32;++port)
                if(!kn_zero_witness(io,port,KN_CONTROL+KN_K_OFFSET,false)){
                    ++io.kn_witness_failures;throw std::runtime_error("K-narrow cold padding witness failed");
                }
            io.kn_padding_ready=true;
        }
        constexpr float SCALE=1024.f,Q_SCALE=16.f;
        for(int port=0;port<8;++port) {
            auto* p=io.buffer+(KN_CONTROL&4095);memset(p,0,KN_CONTROL_BYTES);
            auto* halves=reinterpret_cast<uint16_t*>(p);
            for(int head=0;head<32;++head) {
                for(int row=0;row<128;++row)for(int lane=0;lane<16;++lane)
                    halves[head*2048+row*16+lane]=q36_half(alpha[head]);
                if(port==0)for(int row=0;row<128;++row)
                    halves[KN_K_OFFSET/2+head*2048+row*16]=q36_half(key[head*128+row]);
                for(int lane=0;lane<16;++lane) {
                    int d=head*128+port*16+lane,offset=head*16+lane;
                    halves[KN_TAIL_OFFSET/2+offset]=q36_half(value[d]*SCALE);
                    halves[(KN_TAIL_OFFSET+0x1000)/2+offset]=q36_half(key[d]);
                    halves[(KN_TAIL_OFFSET+0x2000)/2+offset]=q36_half(beta[head]);
                    halves[(KN_TAIL_OFFSET+0x3000)/2+offset]=q36_half(query[d]*Q_SCALE);
                }
            }
            if(!warm){
                io.transfer(true,uint64_t(port)*(1ull<<28)+KN_CONTROL,KN_CONTROL_BYTES);
            }else if(port==0){
                io.transfer(true,KN_CONTROL,KN_CONTROL_BYTES);
            }else{
                io.transfer_at(true,uint64_t(port)*(1ull<<28)+KN_CONTROL,KN_NONK_BYTES,0);
            }
        }
        if(warm&&io.kn_witness_enabled){
            for(int port=1;port<8;++port)
                if(!kn_zero_witness(io,port,KN_CONTROL+KN_K_OFFSET,false)){
                    ++io.kn_witness_failures;throw std::runtime_error("K-narrow warm padding witness failed");
                }
            if(!kn_zero_witness(io,0,KN_CONTROL+KN_K_OFFSET,true)){
                ++io.kn_witness_failures;throw std::runtime_error("K-narrow warm lane witness failed");
            }
        }
        uint64_t old=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(bank)*32*C_HEAD;
        uint64_t next=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(1-bank)*32*C_HEAD;
        auto started=std::chrono::steady_clock::now();
        uint64_t decay_inputs[3]={old,KN_CONTROL,0};q36_kn_decay_bind(h,decay_inputs,decay);
        uint64_t read_inputs[2]={KN_CONTROL+KN_TAIL_OFFSET+0x1000,decay};
        q36_km_read_bind(h,read_inputs,prediction);
        uint64_t delta_inputs[3]={KN_CONTROL+KN_TAIL_OFFSET,prediction,
                                  KN_CONTROL+KN_TAIL_OFFSET+0x2000};
        q36_kn_delta_bind(h,delta_inputs,delta);
        for(int head=0;head<32;++head) {
            uint64_t in[2]={KN_CONTROL+KN_K_OFFSET+uint64_t(head)*C_HEAD,
                            delta+uint64_t(head)*32};
            q36_kn_outer_bind(h,in,outer+uint64_t(head)*C_HEAD);
        }
        uint64_t update_inputs[2]={decay,outer};q36_kn_update_bind(h,update_inputs,next);
        uint64_t query_inputs[2]={KN_CONTROL+KN_TAIL_OFFSET+0x3000,next};
        q36_km_read_bind(h,query_inputs,y);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        for(int port=0;port<8;++port) {
            io.transfer(false,uint64_t(port)*(1ull<<28)+y,1024);
            const auto* src=reinterpret_cast<const uint16_t*>(io.buffer+(y&4095));
            for(int head=0;head<32;++head)for(int lane=0;lane<16;++lane)
                output[head*128+port*16+lane]=q36_float(src[head*16+lane])/(SCALE*Q_SCALE);
        }
        if(warm){++io.kn_warm_calls;io.kn_k_bytes+=KN_K_BYTES;io.kn_k_beats+=KN_K_BYTES/32;}
        else{++io.kn_cold_calls;io.kn_k_bytes+=8*KN_K_BYTES;io.kn_k_beats+=8*KN_K_BYTES/32;}
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
