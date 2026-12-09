// Created by hanjunyi
#pragma once
#include "q36_km_read.h"
#include "q36_kmf_unsplit.h"
#include "q36_kmf_split.h"
static void q36_km_read_bind(HANDLE& device,const uint64_t* inputs,uint64_t output,const uint64_t* params=nullptr) {
q36_km_read::hbm0=inputs[0];
q36_km_read::hbm1=inputs[1];
q36_km_read::runtime0=output;
q36_km_read::model_run(device);
}
static void q36_kmf_unsplit_bind(HANDLE& device,uint64_t input,uint64_t output) {
q36_kmf_unsplit::hbm0=input;q36_kmf_unsplit::hbm_cache0=output;q36_kmf_unsplit::model_run(device);
}
static void q36_kmf_split_bind(HANDLE& device,uint64_t input,uint64_t output) {
q36_kmf_split::hbm0=input;q36_kmf_split::hbm_cache0=output;q36_kmf_split::model_run(device);
}
