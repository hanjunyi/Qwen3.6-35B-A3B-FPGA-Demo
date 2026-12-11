// Created by hanjunyi
#pragma once
#include "q36_moe_resident.h"
static void q36_moe_resident_bind(HANDLE& device,const uint64_t* inputs,
  const uint64_t* params,const uint64_t* outputs) {
q36_moe_resident::hbm0=inputs[0];
q36_moe_resident::hbm1=params[0];
q36_moe_resident::hbm2=params[1];
q36_moe_resident::hbm3=params[2];
q36_moe_resident::hbm4=params[3];
q36_moe_resident::hbm5=params[4];
q36_moe_resident::hbm6=params[5];
q36_moe_resident::hbm7=params[6];
q36_moe_resident::hbm8=params[7];
q36_moe_resident::runtime3=outputs[0];
q36_moe_resident::runtime0=params[8];
q36_moe_resident::runtime1=params[9];
q36_moe_resident::runtime2=params[10];
q36_moe_resident::x=inputs[0];
q36_moe_resident::output=outputs[0];
q36_moe_resident::output_0=outputs[0];
q36_moe_resident::model_run(device);
}
