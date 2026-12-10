// Created by hanjunyi
#pragma once
#include "q36_fa_full.h"
static void q36_fa_full_bind(HANDLE& device,int token,int last_token,
  const uint64_t* hbm,const uint64_t* runtime,const uint64_t* hbm_cache) {
q36_fa_full::hbm0=hbm[0];
q36_fa_full::hbm1=hbm[1];
q36_fa_full::hbm2=hbm[2];
q36_fa_full::hbm3=hbm[3];
q36_fa_full::hbm4=hbm[4];
q36_fa_full::hbm5=hbm[5];
q36_fa_full::runtime0=runtime[0];
q36_fa_full::runtime1=runtime[1];
q36_fa_full::runtime2=runtime[2];
q36_fa_full::runtime3=runtime[3];
q36_fa_full::runtime4=runtime[4];
q36_fa_full::hbm_cache0=hbm_cache[0];
q36_fa_full::hbm_cache1=hbm_cache[1];
q36_fa_full::hbm_cache2=hbm_cache[2];
q36_fa_full::hbm_cache3=hbm_cache[3];
q36_fa_full::q0=hbm[0];
q36_fa_full::k0=hbm[1];
q36_fa_full::q1=hbm[2];
q36_fa_full::k1=hbm[3];
q36_fa_full::v0=hbm[4];
q36_fa_full::v1=hbm[5];
q36_fa_full::output_0=runtime[3];
q36_fa_full::output_1=runtime[4];
q36_fa_full::model_run(device,token,last_token);
}
