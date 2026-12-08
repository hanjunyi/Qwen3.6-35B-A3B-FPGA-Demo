// Created by hanjunyi
// Stage-batchedEW, safe per-headF2W/MVM; state physical layout identical to C.
extern "C" int q36_gf_conv_silu_io(HANDLE h,void* opaque,int layer,int ring,
    const float* raw,const uint64_t* params,float* mixed) {
    try {
        if(!h||!opaque||layer<0||layer>=40||ring<0||ring>=3||!raw||!params||!mixed)
            throw std::runtime_error("Invalid staged convolution");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        uint64_t history=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+2*32*C_HEAD;
        // Consume all old history before replacing the oldest frame. Raw is
        // uploaded to staging first, then copied from host to its history slot.
        q36_upload_feature(io,raw,8192,0x0e500000);
        uint64_t inputs[4]={history+uint64_t(ring)*512,history+uint64_t((ring+1)%3)*512,
                            history+uint64_t((ring+2)%3)*512,0x0e500000};
        auto started=std::chrono::steady_clock::now();
        q36_gf_conv_silu_bind(h,inputs,0x0e510000,params);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,mixed,8192,0x0e510000);
        q36_upload_feature(io,raw,8192,history+uint64_t(ring)*512);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_gf_recurrent(HANDLE h,void* opaque,int layer,int bank,
    const float* query,const float* key,const float* value,const float* alpha,
    const float* beta,float* output) {
    try {
        if(!h||!opaque||layer<0||layer>=40||bank<0||bank>1||!query||!key||!value||!alpha||!beta||!output)
            throw std::runtime_error("Invalid staged GDN recurrence");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const uint64_t control=0x0e800000,decay=0x0e600000,outer=0x0e620000;
        const uint64_t prediction=0x0e640000,delta=0x0e641000,y=0x0e642000;
        const size_t bytes=0x44000;io.reserve(bytes);
        io.kn_padding_ready=false;io.kn_phase=0; // Stage layout overwrites the shared control region.
        if(!io.gdn_stage_padding_ready) {
            memset(io.buffer+(control&4095),0,bytes);
            for(int port=8;port<32;++port)io.transfer(true,uint64_t(port)*(1ull<<28)+control,bytes);
            io.gdn_stage_padding_ready=true;
        }
        for(int port=0;port<8;++port) {
            auto* p=io.buffer+(control&4095);memset(p,0,bytes);
            auto* halves=reinterpret_cast<uint16_t*>(p);
            for(int head=0;head<32;++head) {
                for(int row=0;row<128;++row)for(int lane=0;lane<16;++lane) {
                    if(port<8)halves[head*2048+row*16+lane]=q36_half(alpha[head]);
                    if(port==0&&lane==0)halves[0x20000/2+head*2048+row*16]=q36_half(key[head*128+row]);
                }
                if(port<8)for(int lane=0;lane<16;++lane) {
                    int d=head*128+port*16+lane,offset=head*16+lane;
                    halves[0x40000/2+offset]=q36_half(value[d]*1024.f);
                    halves[0x41000/2+offset]=q36_half(key[d]);
                    halves[0x42000/2+offset]=q36_half(beta[head]);
                    halves[0x43000/2+offset]=q36_half(query[d]*16.f);
                }
            }
            io.transfer(true,uint64_t(port)*(1ull<<28)+control,bytes);
        }
        uint64_t old=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(bank)*32*C_HEAD;
        uint64_t next=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(1-bank)*32*C_HEAD;
        auto started=std::chrono::steady_clock::now();
        uint64_t inputs[3]={old,control,0};q36_gf_decay_bind(h,inputs,decay);
        for(int head=0;head<32;++head) {
            uint64_t in[2]={control+0x41000+uint64_t(head)*32,decay+uint64_t(head)*C_HEAD};
            q36_gf_read_bind(h,in,prediction+uint64_t(head)*32);
        }
        uint64_t di[3]={control+0x40000,prediction,control+0x42000};q36_gf_delta_bind(h,di,delta);
        for(int head=0;head<32;++head) {
            uint64_t in[2]={control+0x20000+uint64_t(head)*C_HEAD,delta+uint64_t(head)*32};
            q36_gf_outer_bind(h,in,outer+uint64_t(head)*C_HEAD);
        }
        uint64_t ui[2]={decay,outer};q36_gf_update_bind(h,ui,next);
        for(int head=0;head<32;++head) {
            uint64_t in[2]={control+0x43000+uint64_t(head)*32,next+uint64_t(head)*C_HEAD};
            q36_gf_read_bind(h,in,y+uint64_t(head)*32);
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        for(int port=0;port<8;++port) {
            io.transfer(false,uint64_t(port)*(1ull<<28)+y,1024);
            const auto* src=reinterpret_cast<const uint16_t*>(io.buffer+(y&4095));
            if(port<8)for(int head=0;head<32;++head)for(int lane=0;lane<16;++lane)
                output[head*128+port*16+lane]=q36_float(src[head*16+lane])/(1024.f*16.f);
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
