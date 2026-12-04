// Created by hanjunyi
#pragma once

namespace qwen36_linear_4096_2048 {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000021000;
// runtime storage define
uint64_t runtime0 = 0x00e000000;
uint64_t runtime1 = 0x00e000100;

uint64_t input = runtime0;

uint64_t output = runtime1;
uint64_t output_0 = runtime1;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void linear_weight_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/linear_weight_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm0 + (port * 268435456))), 135168);
  }
}
static void linear_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/linear_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm1 + (port * 268435456))), 256);
  }
}

static void load_params(HANDLE& h2cx, char* prefix) {
  linear_weight_load_param(h2cx, prefix);
  linear_bn_load_param(h2cx, prefix);
}

static void mvm_f16xi4_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 2; ch += 1) {
      uint64_t feature_in_addr = (runtime0 + (32 * w));
      uint64_t wt_base_addr = (hbm0 + (67584 * ch));
      uint64_t feature_out_addr = ((runtime1 + (32 * w)) + (32 * ((ch * 1024) / 512)));
      uint64_t BN_base_addr = (hbm1 + (32 * ((ch * 1024) / 256)));
      CSB_Write(device, 2, 4096);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 1) ? 1024 : 1024));
      CSB_Write(device, 8, (ch * 1024));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 16896);
      CSB_Write(device, 13, ((uint32_t)feature_out_addr));
      CSB_Write(device, 14, 0);
      CSB_Write(device, 15, 0);
      CSB_Write(device, 16, (((ch ? 1 : 0) * 2) + 4));
      CSB_Write(device, 17, 1);
      CSB_Write(device, 18, 0);
      CSB_Write(device, 19, 65792);
      CSB_Write(device, 20, 65792);
      CSB_Write(device, 21, 0);
      CSB_Write(device, 22, 11536384);
      CSB_Write(device, 23, 7340160);
      CSB_Write(device, 24, 2048);
      CSB_Write(device, 25, ((uint32_t)BN_base_addr));
      CSB_Write(device, 26, 0);
      CSB_Write(device, 27, 0);
      CSB_Write(device, 28, 0);
      CSB_Write(device, 29, 32);
      CSB_Write(device, 30, 32);
      CSB_Write(device, 31, 32);
      CSB_Write(device, 32, 32);
      CSB_Write(device, 33, ((uint32_t)(((BN_base_addr & 1095216660480) >> 8) + ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)))));
      CSB_Write(device, 34, 31);
#ifdef PRINT_STEP
      printf("start mvm_f16xi4_step_1\n");
#endif
      while (CSB_Read(device, 1) != 1) {}
    }
  }
}

static void model_run(HANDLE& device) {
  mvm_f16xi4_step_1(device);
}
};
