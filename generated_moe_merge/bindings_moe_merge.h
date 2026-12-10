// Created by hanjunyi
#pragma once
#include "q36_moe_merge.h"
static void q36_moe_merge_bind(HANDLE& device,const uint64_t* inputs,
  const uint64_t* params,const uint64_t* outputs) {
q36_moe_merge::hbm0=inputs[0];
q36_moe_merge::hbm1=inputs[1];
q36_moe_merge::hbm2=inputs[2];
q36_moe_merge::hbm3=inputs[3];
q36_moe_merge::hbm4=params[0];
q36_moe_merge::runtime0=params[1];
q36_moe_merge::runtime1=outputs[0];
q36_moe_merge::runtime2=params[2];
q36_moe_merge::hidden=inputs[0];
q36_moe_merge::routed=inputs[1];
q36_moe_merge::shared=inputs[2];
q36_moe_merge::scalar=inputs[3];
q36_moe_merge::output=outputs[0];
q36_moe_merge::output_0=outputs[0];
q36_moe_merge::model_run(device);
}
