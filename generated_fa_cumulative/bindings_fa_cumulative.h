// Created by hanjunyi
#pragma once
#include "q36_fa_cumulative.h"
static void q36_fa_cumulative_bind(HANDLE& device,int token,int last_token,
  const uint64_t* hbm,const uint64_t* runtime) {
q36_fa_cumulative::hbm0=hbm[0];
q36_fa_cumulative::hbm1=hbm[1];
q36_fa_cumulative::hbm2=hbm[2];
q36_fa_cumulative::hbm3=hbm[3];
q36_fa_cumulative::hbm4=hbm[4];
q36_fa_cumulative::hbm5=hbm[5];
q36_fa_cumulative::runtime0=runtime[0];
q36_fa_cumulative::runtime1=runtime[1];
q36_fa_cumulative::runtime2=runtime[2];
q36_fa_cumulative::runtime3=runtime[3];
q36_fa_cumulative::runtime4=runtime[4];
q36_fa_cumulative::q0=hbm[0];
q36_fa_cumulative::kc0=hbm[1];
q36_fa_cumulative::q1=hbm[2];
q36_fa_cumulative::kc1=hbm[3];
q36_fa_cumulative::vc0=hbm[4];
q36_fa_cumulative::vc1=hbm[5];
q36_fa_cumulative::output_0=runtime[3];
q36_fa_cumulative::output_1=runtime[4];
q36_fa_cumulative::model_run(device,token,last_token);
}
