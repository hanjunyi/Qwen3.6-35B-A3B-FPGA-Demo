// Created by hanjunyi
#pragma once
#include "q36_moe_act_mul.h"
static void q36_moe_act_mul_bind(HANDLE& device,const uint64_t* inputs,
  const uint64_t* params,const uint64_t* outputs) {
q36_moe_act_mul::hbm0=inputs[0];
q36_moe_act_mul::hbm2=inputs[1];
q36_moe_act_mul::hbm1=params[0];
q36_moe_act_mul::runtime0=outputs[0];
q36_moe_act_mul::runtime1=params[1];
q36_moe_act_mul::gate=inputs[0];
q36_moe_act_mul::up=inputs[1];
q36_moe_act_mul::output=outputs[0];
q36_moe_act_mul::output_0=outputs[0];
q36_moe_act_mul::model_run(device);
}
