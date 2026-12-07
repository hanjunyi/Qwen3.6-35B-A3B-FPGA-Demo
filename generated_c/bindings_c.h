// Created by hanjunyi
#pragma once
#include "q36_c_recurrence.h"
#include "q36_c_conv4.h"
#include "q36_c_l2norm.h"
#include "q36_c_activate.h"
#include "q36_c_gates.h"
#include "q36_c_gated_norm.h"
static void q36_c_recurrence_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_c_recurrence::hbm0=inputs[0];
q36_c_recurrence::hbm1=inputs[1];
q36_c_recurrence::hbm2=inputs[2];
q36_c_recurrence::hbm3=inputs[3];
q36_c_recurrence::hbm4=inputs[4];
q36_c_recurrence::hbm5=inputs[5];
q36_c_recurrence::hbm6=inputs[6];
q36_c_recurrence::runtime4=outputs[0];
q36_c_recurrence::runtime2=outputs[1];
q36_c_recurrence::model_run(device);
}
static void q36_c_conv4_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_c_conv4::hbm0=inputs[0];
q36_c_conv4::hbm2=inputs[1];
q36_c_conv4::hbm4=inputs[2];
q36_c_conv4::hbm6=inputs[3];
q36_c_conv4::hbm1=params[0];
q36_c_conv4::hbm3=params[1];
q36_c_conv4::hbm5=params[2];
q36_c_conv4::hbm7=params[3];
q36_c_conv4::runtime0=outputs[0];
q36_c_conv4::model_run(device);
}
static void q36_c_l2norm_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_c_l2norm::hbm0=inputs[0];
q36_c_l2norm::hbm1=params[0];
q36_c_l2norm::runtime0=outputs[0];
q36_c_l2norm::model_run(device);
}
static void q36_c_activate_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_c_activate::hbm0=inputs[0];
q36_c_activate::hbm1=params[0];
q36_c_activate::runtime1=outputs[0];
q36_c_activate::model_run(device);
}
static void q36_c_gates_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_c_gates::hbm0=inputs[0];
q36_c_gates::hbm5=inputs[1];
q36_c_gates::hbm1=params[0];
q36_c_gates::hbm2=params[1];
q36_c_gates::hbm3=params[2];
q36_c_gates::hbm4=params[3];
q36_c_gates::hbm6=params[4];
q36_c_gates::runtime1=outputs[0];
q36_c_gates::runtime0=outputs[1];
q36_c_gates::model_run(device);
}
static void q36_c_gated_norm_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_c_gated_norm::hbm0=inputs[0];
q36_c_gated_norm::hbm2=inputs[1];
q36_c_gated_norm::hbm1=params[0];
q36_c_gated_norm::hbm3=params[1];
q36_c_gated_norm::runtime1=outputs[0];
q36_c_gated_norm::model_run(device);
}
