// Created by hanjunyi
// Exact existing MVM graphs, coalesced expert feature DMA. No LUT/CPU arithmetic.
// Scratch is serially owned by this call; does not overlap cache/C-state/params.
static constexpr uint64_t MOE_INPUT=0x0e900000, MOE_PAIR=0x0ea00000;
static constexpr uint64_t MOE_PRODUCT=0x0eb00000, MOE_DOWN=0x0ec00000;
static constexpr int MOE_MAX_BATCH=128;

static void q36_moe_pack_port(const float* rows,int count,int channels,int port,uint16_t* dst) {
    const int groups=(channels+511)/512;
    for(int row=0;row<count;++row)for(int group=0;group<groups;++group)
        for(int lane=0;lane<16;++lane) {
            const int ch=group*512+port*16+lane;
            dst[row*groups*16+group*16+lane]=ch<channels?q36_half(rows[row*channels+ch]):0;
        }
}
static void q36_moe_upload_rows(Q36NativeIO& io,const float* rows,int count,
                                int channels,uint64_t base) {
    const size_t groups=(channels+511)/512, stride=groups*32, bytes=count*stride;
    io.reserve(bytes);
    for(int port=0;port<32;++port) {
        auto* dst=reinterpret_cast<uint16_t*>(io.buffer+(base&4095));
        q36_moe_pack_port(rows,count,channels,port,dst);
        io.transfer(true,uint64_t(port)*(1ull<<28)+base,bytes);
    }
}
static void q36_moe_receive_rows(Q36NativeIO& io,float* rows,int count,
                                 int channels,uint64_t base) {
    const size_t groups=(channels+511)/512, bytes=count*groups*32;
    for(int port=0;port<32;++port) {
        io.transfer(false,uint64_t(port)*(1ull<<28)+base,bytes);
        const auto* src=reinterpret_cast<const uint16_t*>(io.buffer+(base&4095));
        for(int row=0;row<count;++row)for(size_t group=0;group<groups;++group)
            for(int lane=0;lane<16;++lane) {
                const size_t ch=group*512+port*16+lane;
                if(ch<size_t(channels))rows[row*channels+ch]=q36_float(src[row*groups*16+group*16+lane]);
            }
    }
}
static void q36_moe_clear(Q36NativeIO& io,size_t bytes,uint64_t base) {
    io.reserve(bytes);memset(io.buffer+(base&4095),0,bytes);
    for(int port=0;port<32;++port)io.transfer(true,uint64_t(port)*(1ull<<28)+base,bytes);
}
extern "C" int q36_moe_gate_up_batch(HANDLE h,void* opaque,const float* inputs,
    const uint64_t* params,int count,int common_input,int clear,float* pairs) {
    try {
        if(!h||!opaque||!inputs||!params||!pairs||count<1||count>MOE_MAX_BATCH||
            (common_input!=0&&common_input!=1))throw std::runtime_error("Invalid MoE gate/up batch");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        q36_moe_upload_rows(io,inputs,common_input?1:count,2048,MOE_INPUT);
        if(clear)q36_moe_clear(io,size_t(count)*64,MOE_PAIR);
        auto started=std::chrono::steady_clock::now();
        for(int item=0;item<count;++item) {
            uint64_t outputs[2]={MOE_PAIR+uint64_t(item)*64,MOE_PAIR+uint64_t(item)*64+32};
            if(q36_run_backend_graph(h,2,params+item*4,
                MOE_INPUT+(common_input?0:uint64_t(item)*128),outputs))
                throw std::runtime_error("Missing MoE gate/up graph");
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        // two512 features per item have the same per-port layout as a1024 row.
        q36_moe_receive_rows(io,pairs,count,1024,MOE_PAIR);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
extern "C" int q36_moe_down_batch(HANDLE h,void* opaque,const float* products,
    const uint64_t* params,int count,int clear,float* results) {
    try {
        if(!h||!opaque||!products||!params||!results||count<1||count>MOE_MAX_BATCH)
            throw std::runtime_error("Invalid MoE down batch");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        q36_moe_upload_rows(io,products,count,512,MOE_PRODUCT);
        if(clear)q36_moe_clear(io,size_t(count)*128,MOE_DOWN);
        auto started=std::chrono::steady_clock::now();
        for(int item=0;item<count;++item) {
            uint64_t outputs[1]={MOE_DOWN+uint64_t(item)*128};
            if(q36_run_backend_graph(h,8,params+item*2,MOE_PRODUCT+uint64_t(item)*32,outputs))
                throw std::runtime_error("Missing MoE down graph");
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_moe_receive_rows(io,results,count,2048,MOE_DOWN);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
// Optional old MoE weighted down + rank-orderedFP16 sum. No CPU down readback
// until routed sum and separate shared output are complete. Pingpong avoids
// assumptions about hardware in-place EW support.
extern "C" int q36_moe_down_sum(HANDLE h,void* opaque,const float* products,
    const uint64_t* params,int clear,float* results) {
    try {
        if(!h||!opaque||!products||!params||!results)throw std::runtime_error("Invalid MoE down sum");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        q36_moe_upload_rows(io,products,9,512,MOE_PRODUCT);
        if(clear)q36_moe_clear(io,9*128,MOE_DOWN);
        auto started=std::chrono::steady_clock::now();
        uint64_t sum=MOE_DOWN;
        for(int item=0;item<9;++item) {
            // Last rank-add writes0x0ed00000. Shared down writes its adjacent
            // row; one contiguous read retrieves both, rather than64syscalls.
            uint64_t outputs[1]={item==8?0x0ed00000+128:MOE_DOWN+uint64_t(item)*128};
            if(q36_run_backend_graph(h,8,params+item*2,MOE_PRODUCT+uint64_t(item)*32,outputs))
                throw std::runtime_error("Missing MoE down graph");
            if(item>0&&item<8) {
                uint64_t next=0x0ed00000+uint64_t((item-1)&1)*4096;
                q36_moe_add_bind(h,sum,outputs[0],next);sum=next;
            }
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_moe_receive_rows(io,results,2,2048,sum);
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
// Host-only packing regression; identical layout to q36_moe_upload_rows.
extern "C" void q36_test_moe_pack(const float* rows,int count,int channels,uint16_t* result) {
    const int groups=(channels+511)/512;
    for(int port=0;port<32;++port)
        q36_moe_pack_port(rows,count,channels,port,result+port*count*groups*16);
}
