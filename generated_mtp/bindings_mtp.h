// Created by hanjunyi
#pragma once
#include "q36_mtp_norm_1.h"
#include "q36_mtp_head_1.h"
#include "q36_mtp_norm_2.h"
#include "q36_mtp_head_2.h"
#include "q36_mtp_norm_3.h"
#include "q36_mtp_head_3.h"
#include "q36_mtp_norm_4.h"
#include "q36_mtp_head_4.h"
#include "q36_mtp_norm_5.h"
#include "q36_mtp_head_5.h"
#include "q36_mtp_norm_6.h"
#include "q36_mtp_head_6.h"
#include "q36_mtp_norm_7.h"
#include "q36_mtp_head_7.h"
#include "q36_mtp_norm_8.h"
#include "q36_mtp_head_8.h"
#include "q36_mtp_norm_9.h"
#include "q36_mtp_head_9.h"
static int q36_mtp_bind(HANDLE& device,int kind,int tokens,const uint64_t* params,uint64_t input,uint64_t output) {
switch(kind*10+tokens) {
case 1: {
q36_mtp_norm_1::hbm1=params[0];
q36_mtp_norm_1::hbm0=input;
q36_mtp_norm_1::runtime0=output;
q36_mtp_norm_1::model_run(device);return 0;
}
case 11: {
q36_mtp_head_1::hbm1=params[0];
q36_mtp_head_1::hbm2=params[1];
q36_mtp_head_1::hbm0=input;
q36_mtp_head_1::runtime0=output;
q36_mtp_head_1::model_run(device);return 0;
}
case 2: {
q36_mtp_norm_2::hbm1=params[0];
q36_mtp_norm_2::hbm0=input;
q36_mtp_norm_2::runtime0=output;
q36_mtp_norm_2::model_run(device);return 0;
}
case 12: {
q36_mtp_head_2::hbm1=params[0];
q36_mtp_head_2::hbm2=params[1];
q36_mtp_head_2::hbm0=input;
q36_mtp_head_2::runtime0=output;
q36_mtp_head_2::model_run(device);return 0;
}
case 3: {
q36_mtp_norm_3::hbm1=params[0];
q36_mtp_norm_3::hbm0=input;
q36_mtp_norm_3::runtime0=output;
q36_mtp_norm_3::model_run(device);return 0;
}
case 13: {
q36_mtp_head_3::hbm1=params[0];
q36_mtp_head_3::hbm2=params[1];
q36_mtp_head_3::hbm0=input;
q36_mtp_head_3::runtime0=output;
q36_mtp_head_3::model_run(device);return 0;
}
case 4: {
q36_mtp_norm_4::hbm1=params[0];
q36_mtp_norm_4::hbm0=input;
q36_mtp_norm_4::runtime0=output;
q36_mtp_norm_4::model_run(device);return 0;
}
case 14: {
q36_mtp_head_4::hbm1=params[0];
q36_mtp_head_4::hbm2=params[1];
q36_mtp_head_4::hbm0=input;
q36_mtp_head_4::runtime0=output;
q36_mtp_head_4::model_run(device);return 0;
}
case 5: {
q36_mtp_norm_5::hbm1=params[0];
q36_mtp_norm_5::hbm0=input;
q36_mtp_norm_5::runtime0=output;
q36_mtp_norm_5::model_run(device);return 0;
}
case 15: {
q36_mtp_head_5::hbm1=params[0];
q36_mtp_head_5::hbm2=params[1];
q36_mtp_head_5::hbm0=input;
q36_mtp_head_5::runtime0=output;
q36_mtp_head_5::model_run(device);return 0;
}
case 6: {
q36_mtp_norm_6::hbm1=params[0];
q36_mtp_norm_6::hbm0=input;
q36_mtp_norm_6::runtime0=output;
q36_mtp_norm_6::model_run(device);return 0;
}
case 16: {
q36_mtp_head_6::hbm1=params[0];
q36_mtp_head_6::hbm2=params[1];
q36_mtp_head_6::hbm0=input;
q36_mtp_head_6::runtime0=output;
q36_mtp_head_6::model_run(device);return 0;
}
case 7: {
q36_mtp_norm_7::hbm1=params[0];
q36_mtp_norm_7::hbm0=input;
q36_mtp_norm_7::runtime0=output;
q36_mtp_norm_7::model_run(device);return 0;
}
case 17: {
q36_mtp_head_7::hbm1=params[0];
q36_mtp_head_7::hbm2=params[1];
q36_mtp_head_7::hbm0=input;
q36_mtp_head_7::runtime0=output;
q36_mtp_head_7::model_run(device);return 0;
}
case 8: {
q36_mtp_norm_8::hbm1=params[0];
q36_mtp_norm_8::hbm0=input;
q36_mtp_norm_8::runtime0=output;
q36_mtp_norm_8::model_run(device);return 0;
}
case 18: {
q36_mtp_head_8::hbm1=params[0];
q36_mtp_head_8::hbm2=params[1];
q36_mtp_head_8::hbm0=input;
q36_mtp_head_8::runtime0=output;
q36_mtp_head_8::model_run(device);return 0;
}
case 9: {
q36_mtp_norm_9::hbm1=params[0];
q36_mtp_norm_9::hbm0=input;
q36_mtp_norm_9::runtime0=output;
q36_mtp_norm_9::model_run(device);return 0;
}
case 19: {
q36_mtp_head_9::hbm1=params[0];
q36_mtp_head_9::hbm2=params[1];
q36_mtp_head_9::hbm0=input;
q36_mtp_head_9::runtime0=output;
q36_mtp_head_9::model_run(device);return 0;
}
default:return -1;
}
}
