// Created by hanjunyi
#pragma once
#include "q36_ln.h"
#include "q36_ln_head_q.h"
#include "q36_ln_head_k.h"
static void q36_ln_bind(HANDLE& device,uint64_t input,uint64_t weight,uint64_t output) {
q36_ln::hbm0=input;
q36_ln::hbm1=weight;
q36_ln::runtime0=output;
q36_ln::input=input;
q36_ln::output=output;
q36_ln::output_0=output;
q36_ln::model_run(device);
}
static void q36_ln_head_q_bind(HANDLE& device,uint64_t input,uint64_t weight,uint64_t output) {
q36_ln_head_q::hbm0=input;
q36_ln_head_q::hbm1=weight;
q36_ln_head_q::runtime0=output;
q36_ln_head_q::input=input;
q36_ln_head_q::output=output;
q36_ln_head_q::output_0=output;
q36_ln_head_q::model_run(device);
}
static void q36_ln_head_k_bind(HANDLE& device,uint64_t input,uint64_t weight,uint64_t output) {
q36_ln_head_k::hbm0=input;
q36_ln_head_k::hbm1=weight;
q36_ln_head_k::runtime0=output;
q36_ln_head_k::input=input;
q36_ln_head_k::output=output;
q36_ln_head_k::output_0=output;
q36_ln_head_k::model_run(device);
}
