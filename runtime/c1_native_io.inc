// Created by hanjunyi
// One native call uploads all rows, executes fused output consumer, reads attention.
static void q36_c1_upload_rows(Q36NativeIO& io,const float* x,uint64_t local) {
    io.reserve(1024);
    for(int port=0;port<32;++port){
        uint16_t* out=reinterpret_cast<uint16_t*>(io.buffer+(local&4095));
        for(int row=0;row<32;++row)for(int lane=0;lane<16;++lane)
            out[row*16+lane]=q36_half(x[row*512+port*16+lane]);
        io.transfer(true,uint64_t(port)*(1ull<<28)+local,1024);
    }
}
extern "C" int q36_c1_fused_io(HANDLE h,void* opaque,const float* y,const float* z,const float* correction,
                               const uint64_t* params,float* attention){
    try{
        if(!h||!opaque||!y||!z||!correction||!params||!attention)throw std::runtime_error("Invalid C1 native I/O");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        uint64_t inputs[3]={0x0e400000,0x0e410000,0x0e430000};
        q36_c1_upload_rows(io,y,inputs[0]);q36_c1_upload_rows(io,z,inputs[1]);q36_c1_upload_rows(io,correction,inputs[2]);
        auto started=std::chrono::steady_clock::now();q36_c1_fused_run(h,inputs,params,0x0e440000);
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        q36_receive_feature(io,attention,2048,0x0e440000);return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
