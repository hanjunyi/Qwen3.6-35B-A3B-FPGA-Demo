// Created by hanjunyi
// All-head controls uploaded once/port; every intermediate and state stays HBM.
static constexpr uint64_t C_STATE=0x0f000000, C_LAYER_STRIDE=0x00042000;
static constexpr uint64_t C_CONTROL=0x0e800000, C_Y=0x0e600000;
static constexpr size_t C_HEAD=4096, C_RECORD=8320;

extern "C" int q36_c_reset(HANDLE h,void* opaque,int layer) {
    try {
        if(!h||!opaque||layer<0||layer>=40)throw std::runtime_error("Invalid C state layer");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const size_t bytes=C_LAYER_STRIDE;io.reserve(bytes);
        const uint64_t base=C_STATE+uint64_t(layer)*C_LAYER_STRIDE;
        memset(io.buffer+(base&4095),0,bytes);
        for(int port=0;port<32;++port)io.transfer(true,uint64_t(port)*(1ull<<28)+base,bytes);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_c_conv(HANDLE h,void* opaque,int layer,int ring,
                          const float* raw,const uint64_t* taps,float* output) {
    try {
        if(!h||!opaque||layer<0||layer>=40||ring<0||ring>=3||!raw||!taps||!output)
            throw std::runtime_error("Invalid C convolution input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const uint64_t history=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+2*32*C_HEAD;
        const uint64_t raw_address=0x0e500000;
        q36_upload_feature(io,raw,8192,raw_address);
        uint64_t inputs[4]={history+uint64_t(ring)*512,history+uint64_t((ring+1)%3)*512,
                           history+uint64_t((ring+2)%3)*512,raw_address};
        uint64_t result[1]={0x0e510000};
        auto tick=std::chrono::steady_clock::now();q36_c_conv4_bind(h,inputs,taps,result);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
        q36_receive_feature(io,output,8192,result[0]);
        // Writing the current raw projection replaces the oldest history frame.
        q36_upload_feature(io,raw,8192,history+uint64_t(ring)*512);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_c_recurrent(HANDLE h,void* opaque,int layer,int bank,
    const float* query,const float* key,const float* value,const float* alpha,
    const float* beta,float* output) {
    try {
        if(!h||!opaque||layer<0||layer>=40||bank<0||bank>1||!query||!key||!value||!alpha||!beta||!output)
            throw std::runtime_error("Invalid C recurrent input");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const size_t n=32*C_RECORD;io.reserve(n);
        io.gdn_stage_padding_ready=false; // Original layout writes shared control region.
        io.kn_padding_ready=false;io.kn_phase=0; // K-narrow cold padding no longer valid.
        constexpr float SCALE=1024.f,Q_SCALE=16.f;
        for(int port=0;port<32;++port){
            auto* p=io.buffer+(C_CONTROL&4095);memset(p,0,n);
            for(int head=0;head<32;++head){
                uint16_t* dst=reinterpret_cast<uint16_t*>(p+head*C_RECORD);
                // alpha:128rows*512channels; only actual128 channels need alpha.
                // key_column:128rows, scalar in lane0 ofport0.
                for(int row=0;row<128;++row)for(int lane=0;lane<16;++lane){
                    if(port<8)dst[row*16+lane]=q36_half(alpha[head]);
                    if(port==0&&lane==0)dst[2048+row*16]=q36_half(key[head*128+row]);
                }
                for(int lane=0;lane<16;++lane)if(port<8){
                    int d=port*16+lane;
                    dst[4096+lane]=q36_half(value[head*128+d]*SCALE);
                    dst[4112+lane]=q36_half(key[head*128+d]);
                    dst[4128+lane]=q36_half(beta[head]);
                    dst[4144+lane]=q36_half(query[head*128+d]*Q_SCALE);
                }
            }
            io.transfer(true,uint64_t(port)*(1ull<<28)+C_CONTROL,n);
        }
        const uint64_t old=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(bank)*32*C_HEAD;
        const uint64_t next=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(1-bank)*32*C_HEAD;
        auto tick=std::chrono::steady_clock::now();
        for(int head=0;head<32;++head){
            const uint64_t control=C_CONTROL+uint64_t(head)*C_RECORD;
            // Order follows backend graph bindings: state,alpha,column,value,key,beta,query.
            uint64_t inputs[7]={old+head*C_HEAD,control,control+4096,control+8192,
                               control+8224,control+8256,control+8288};
            uint64_t outputs[2]={next+head*C_HEAD,C_Y+uint64_t(head)*32};
            q36_c_recurrence_bind(h,inputs,nullptr,outputs);
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
        // Row-major per-head output: only the eight active ports carry data.
        const int result_ports=io.zero_narrow_enabled?8:32;
        io.narrow_read_skips+=32-result_ports;
        for(int port=0;port<result_ports;++port){
            io.transfer(false,uint64_t(port)*(1ull<<28)+C_Y,1024);
            const auto* src=reinterpret_cast<const uint16_t*>(io.buffer+(C_Y&4095));
            if(port<8)for(int head=0;head<32;++head)for(int lane=0;lane<16;++lane)
                output[head*128+port*16+lane]=q36_float(src[head*16+lane])/(SCALE*Q_SCALE);
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_c_read_state(void* opaque,int layer,int bank,float* output){
    try{
        if(!opaque||layer<0||layer>=40||bank<0||bank>1||!output)throw std::runtime_error("Invalid C state diagnostic");
        auto& io=*static_cast<Q36NativeIO*>(opaque);const uint64_t base=C_STATE+uint64_t(layer)*C_LAYER_STRIDE+uint64_t(bank)*32*C_HEAD;
        // Diagnostic state readback has the same eight active result ports.
        const int result_ports=io.zero_narrow_enabled?8:32;
        io.narrow_read_skips+=32-result_ports;
        for(int port=0;port<result_ports;++port){
            io.transfer(false,uint64_t(port)*(1ull<<28)+base,32*C_HEAD);
            const auto* data=reinterpret_cast<const uint16_t*>(io.buffer+(base&4095));
            if(port<8)for(int head=0;head<32;++head)for(int i=0;i<128;++i)for(int lane=0;lane<16;++lane)
                output[head*128*128+i*128+port*16+lane]=q36_float(data[head*2048+i*16+lane])/1024.f;
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
