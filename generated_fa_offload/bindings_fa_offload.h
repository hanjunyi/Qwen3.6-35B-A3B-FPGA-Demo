// Created by hanjunyi
#pragma once
#include "q36_fa_qnorm.h"
#include "q36_fa_knorm.h"
#include "q36_fa_rope_q.h"
#include "q36_fa_rope_k.h"
#include "q36_fa_gate_mul.h"
static void q36_fa_qnorm_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_fa_qnorm::hbm0=inputs[0];
q36_fa_qnorm::hbm1=params[0];
q36_fa_qnorm::runtime0=outputs[0];
q36_fa_qnorm::in=inputs[0];
q36_fa_qnorm::output=outputs[0];
q36_fa_qnorm::output_0=outputs[0];
q36_fa_qnorm::model_run(device);
}
static void q36_fa_knorm_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_fa_knorm::hbm0=inputs[0];
q36_fa_knorm::hbm1=params[0];
q36_fa_knorm::runtime0=outputs[0];
q36_fa_knorm::in=inputs[0];
q36_fa_knorm::output=outputs[0];
q36_fa_knorm::output_0=outputs[0];
q36_fa_knorm::model_run(device);
}
static void q36_fa_rope_q_bind(HANDLE& device,int last_token,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_fa_rope_q::hbm0=inputs[0];
q36_fa_rope_q::hbm1=params[0];
q36_fa_rope_q::runtime0=outputs[0];
q36_fa_rope_q::in=inputs[0];
q36_fa_rope_q::output=outputs[0];
q36_fa_rope_q::output_0=outputs[0];
q36_fa_rope_q::model_run(device,last_token);
}
static void q36_fa_rope_k_bind(HANDLE& device,int last_token,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_fa_rope_k::hbm0=inputs[0];
q36_fa_rope_k::hbm1=params[0];
q36_fa_rope_k::runtime0=outputs[0];
q36_fa_rope_k::in=inputs[0];
q36_fa_rope_k::output=outputs[0];
q36_fa_rope_k::output_0=outputs[0];
q36_fa_rope_k::model_run(device,last_token);
}
static void q36_fa_gate_mul_bind(HANDLE& device,const uint64_t* inputs,const uint64_t* params,const uint64_t* outputs) {
q36_fa_gate_mul::hbm0=inputs[0];
q36_fa_gate_mul::hbm1=inputs[1];
q36_fa_gate_mul::hbm2=params[0];
q36_fa_gate_mul::runtime1=outputs[0];
q36_fa_gate_mul::context=inputs[0];
q36_fa_gate_mul::gate=inputs[1];
q36_fa_gate_mul::output=outputs[0];
q36_fa_gate_mul::output_0=outputs[0];
q36_fa_gate_mul::runtime0=params[1];
q36_fa_gate_mul::model_run(device);
}
