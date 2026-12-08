// Created by hanjunyi
#pragma once
#include "q36_kn_decay.h"
#include "q36_kn_read.h"
#include "q36_kn_delta.h"
#include "q36_kn_outer.h"
#include "q36_kn_update.h"
#include "q36_kn_conv_silu.h"
static void q36_kn_decay_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {
q36_kn_decay::hbm0=inputs[0];
q36_kn_decay::hbm1=inputs[1];
q36_kn_decay::runtime0=output;
q36_kn_decay::model_run(device);
}
static void q36_kn_read_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {
q36_kn_read::hbm0=inputs[0];
q36_kn_read::hbm1=inputs[1];
q36_kn_read::runtime0=output;
q36_kn_read::model_run(device);
}
static void q36_kn_delta_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {
q36_kn_delta::hbm0=inputs[0];
q36_kn_delta::hbm1=inputs[1];
q36_kn_delta::hbm2=inputs[2];
q36_kn_delta::runtime1=output;
q36_kn_delta::model_run(device);
}
static void q36_kn_outer_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {
q36_kn_outer::hbm0=inputs[0];
q36_kn_outer::hbm1=inputs[1];
q36_kn_outer::runtime0=output;
q36_kn_outer::model_run(device);
}
static void q36_kn_update_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {
q36_kn_update::hbm0=inputs[0];
q36_kn_update::hbm1=inputs[1];
q36_kn_update::runtime0=output;
q36_kn_update::model_run(device);
}
static void q36_kn_conv_silu_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {
q36_kn_conv_silu::hbm0=inputs[0];
q36_kn_conv_silu::hbm2=inputs[1];
q36_kn_conv_silu::hbm4=inputs[2];
q36_kn_conv_silu::hbm6=inputs[3];
q36_kn_conv_silu::hbm1=params[0];
q36_kn_conv_silu::hbm3=params[1];
q36_kn_conv_silu::hbm5=params[2];
q36_kn_conv_silu::hbm7=params[3];
q36_kn_conv_silu::hbm8=params[4];
q36_kn_conv_silu::runtime2=output;
q36_kn_conv_silu::model_run(device);
}
