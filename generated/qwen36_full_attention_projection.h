// Created by hanjunyi
#pragma once

namespace qwen36_full_attention_projection {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000042000;
uint64_t hbm2 = 0x000042400;
uint64_t hbm3 = 0x000046600;
uint64_t hbm4 = 0x000046640;
uint64_t hbm5 = 0x00004a840;
// runtime storage define
uint64_t runtime0 = 0x00e000000;
uint64_t runtime1 = 0x00e000080;
uint64_t runtime2 = 0x00e000280;
uint64_t runtime3 = 0x00e0002a0;

uint64_t input = runtime0;

uint64_t output_0 = runtime1;
uint64_t output_1 = runtime2;
uint64_t output_2 = runtime3;

static void q_weight_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/q_weight_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm0 + (port * 268435456))), 270336);
  }
}
static void q_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/q_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm1 + (port * 268435456))), 1024);
  }
}
static void k_weight_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/k_weight_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm2 + (port * 268435456))), 16896);
  }
}
static void k_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/k_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm3 + (port * 268435456))), 64);
  }
}
static void v_weight_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/v_weight_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm4 + (port * 268435456))), 16896);
  }
}
static void v_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/v_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm5 + (port * 268435456))), 64);
  }
}

static void load_params(HANDLE& h2cx, char* prefix) {
  q_weight_load_param(h2cx, prefix);
  q_bn_load_param(h2cx, prefix);
  k_weight_load_param(h2cx, prefix);
  k_bn_load_param(h2cx, prefix);
  v_weight_load_param(h2cx, prefix);
  v_bn_load_param(h2cx, prefix);
}

static void mvm_f16xi4_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 8; ch += 1) {
      uint64_t feature_in_addr = (runtime0 + (32 * w));
      uint64_t wt_base_addr = (hbm0 + (33792 * ch));
      uint64_t feature_out_addr = ((runtime1 + (32 * w)) + (32 * ((ch * 1024) / 512)));
      uint64_t BN_base_addr = (hbm1 + (32 * ((ch * 1024) / 256)));
      CSB_Write(device, 2, 2048);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 7) ? 1024 : 1024));
      CSB_Write(device, 8, (ch * 1024));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 8448);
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
static void mvm_f16xi4_step_2(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 1; ch += 1) {
      uint64_t feature_in_addr = (runtime0 + (32 * w));
      uint64_t wt_base_addr = (hbm2 + (16896 * ch));
      uint64_t feature_out_addr = ((runtime2 + (32 * w)) + (32 * ((ch * 512) / 512)));
      uint64_t BN_base_addr = (hbm3 + (32 * ((ch * 512) / 256)));
      CSB_Write(device, 2, 2048);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 0) ? 512 : 512));
      CSB_Write(device, 8, (ch * 512));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 8448);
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
      printf("start mvm_f16xi4_step_2\n");
#endif
      while (CSB_Read(device, 1) != 1) {}
    }
  }
}
static void mvm_f16xi4_step_3(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 1; ch += 1) {
      uint64_t feature_in_addr = (runtime0 + (32 * w));
      uint64_t wt_base_addr = (hbm4 + (16896 * ch));
      uint64_t feature_out_addr = ((runtime3 + (32 * w)) + (32 * ((ch * 512) / 512)));
      uint64_t BN_base_addr = (hbm5 + (32 * ((ch * 512) / 256)));
      CSB_Write(device, 2, 2048);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 0) ? 512 : 512));
      CSB_Write(device, 8, (ch * 512));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 8448);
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
      printf("start mvm_f16xi4_step_3\n");
#endif
      while (CSB_Read(device, 1) != 1) {}
    }
  }
}

static void model_run(HANDLE& device) {
  mvm_f16xi4_step_1(device);
  mvm_f16xi4_step_2(device);
  mvm_f16xi4_step_3(device);
}
};
