// Created by hanjunyi
#pragma once
#include "q36_c1_fused_out.h"
static void q36_c1_fused_run(HANDLE& device,const uint64_t* inputs,const uint64_t* params,uint64_t output) {
q36_c1_fused_out::hbm0=inputs[0];
q36_c1_fused_out::hbm2=inputs[1];
q36_c1_fused_out::hbm4=inputs[2];
q36_c1_fused_out::hbm1=params[0];
q36_c1_fused_out::hbm3=params[1];
q36_c1_fused_out::hbm5=params[2];
q36_c1_fused_out::hbm6=params[3];
q36_c1_fused_out::runtime3=output;
q36_c1_fused_out::model_run(device);
}
