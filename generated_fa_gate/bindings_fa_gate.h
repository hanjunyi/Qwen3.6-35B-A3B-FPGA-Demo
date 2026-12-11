// Created by hanjunyi
#pragma once
#include "q36_fa_gate.h"
static void q36_fa_gate_bind(HANDLE& device,const uint64_t* inputs,
  const uint64_t* params,const uint64_t* outputs) {
q36_fa_gate::hbm0=inputs[0];
q36_fa_gate::hbm1=inputs[1];
q36_fa_gate::hbm2=params[0];
q36_fa_gate::hbm3=params[1];
q36_fa_gate::runtime0=outputs[0];
q36_fa_gate::runtime1=params[2];
q36_fa_gate::ctx=inputs[0];
q36_fa_gate::gate=inputs[1];
q36_fa_gate::output=outputs[0];
q36_fa_gate::output_0=outputs[0];
q36_fa_gate::model_run(device);
}
