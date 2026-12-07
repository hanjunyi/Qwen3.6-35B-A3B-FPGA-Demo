// Created by hanjunyi
#pragma once
#include "q36_c1_gated_norm.h"
static void q36_c1_run(HANDLE& device,const uint64_t* inputs,const uint64_t* params,uint64_t output) {
q36_c1_gated_norm::hbm0=inputs[0];
q36_c1_gated_norm::hbm2=inputs[1];
q36_c1_gated_norm::hbm1=params[0];
q36_c1_gated_norm::hbm3=params[1];
q36_c1_gated_norm::runtime2=output;
q36_c1_gated_norm::model_run(device);
}
