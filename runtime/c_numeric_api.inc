// Created by hanjunyi
// Native upload/run/read bridge for all scheme-C numeric graphs.
extern "C" int q36_c_numeric(HANDLE h,void* opaque,int kind,const float* first,const float* second,
                              const uint64_t* params,float* result){
    try{
        if(!h||!opaque||!first||!params||!result||kind<0||kind>3||((kind==2||kind==3)&&!second))
            throw std::runtime_error("Invalid C numeric call");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        const uint64_t a=0x0e400000,b=0x0e410000,out=0x0e420000;
        // Dedicated 32-channel gate inputs keep narrow zero-padding windows away
        // from the 8192-channel activation uploads that reuse a/b every step.
        const uint64_t gate_a=0x0e450000,gate_b=0x0e460000;
        uint64_t inputs[2]={a,b},outputs[2]={out,0x0e430000};
        if(kind==0)q36_upload_feature(io,first,8192,a);
        else if(kind==1||kind==3){q36_c1_upload_rows(io,first,a);if(second)q36_c1_upload_rows(io,second,b);}
        else if(kind==2){inputs[0]=gate_a;inputs[1]=gate_b;
            q36_upload_feature(io,first,32,gate_a);q36_upload_feature(io,second,32,gate_b);}
        else throw std::runtime_error("Unknown C numeric graph");
        auto tick=std::chrono::steady_clock::now();
        switch(kind){
            case 0:q36_c_activate_bind(h,inputs,params,outputs);break;
            case 1:q36_c_l2norm_bind(h,inputs,params,outputs);break;
            case 2:q36_c_gates_bind(h,inputs,params,outputs);break;
            case 3:q36_c_gated_norm_bind(h,inputs,params,outputs);break;
        }
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
        if(kind==0)q36_receive_feature(io,result,8192,out);
        else if(kind==1||kind==3){
            // Engineering5 first-consumer narrow read analogue: only the eight
            // active ports carry result channels; the other 24 are padding.
            const int result_ports=io.zero_narrow_enabled?8:32;
            io.narrow_read_skips+=32-result_ports;
            for(int port=0;port<result_ports;++port){
                io.transfer(false,uint64_t(port)*(1ull<<28)+out,1024);
                const auto* p=reinterpret_cast<const uint16_t*>(io.buffer+(out&4095));
                if(port<8)for(int row=0;row<32;++row)for(int lane=0;lane<16;++lane)
                    result[row*128+port*16+lane]=q36_float(p[row*16+lane]);
            }
        }else{
            q36_receive_feature(io,result,32,outputs[0]);q36_receive_feature(io,result+32,32,outputs[1]);
        }
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
