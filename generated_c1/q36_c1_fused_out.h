// Created by hanjunyi
#pragma once

namespace q36_c1_fused_out {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000000400;
uint64_t hbm2 = 0x000000440;
uint64_t hbm3 = 0x000000840;
uint64_t hbm4 = 0x0000008c0;
uint64_t hbm5 = 0x000000cc0;
uint64_t hbm6 = 0x000084cc0;
// runtime storage define
uint64_t runtime0 = 0x00e000000;
uint64_t runtime1 = 0x00e000400;
uint64_t runtime2 = 0x00e000800;
uint64_t runtime3 = 0x00e000c00;

uint64_t y = hbm0;
uint64_t z = hbm2;
uint64_t epsilon_correction = hbm4;

uint64_t output = runtime3;
uint64_t output_0 = runtime3;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void norm_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/norm_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm1 + (port * 268435456))), 64);
  }
}
static void silu_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 1; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/silu_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm3 + (port * 268435456))), 128);
  }
}
static void out_weight_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/out_weight_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm5 + (port * 268435456))), 540672);
  }
}
static void out_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/out_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm6 + (port * 268435456))), 256);
  }
}

static void load_params(HANDLE& h2cx, char* prefix) {
  norm_load_param(h2cx, prefix);
  silu_load_param(h2cx, prefix);
  out_weight_load_param(h2cx, prefix);
  out_bn_load_param(h2cx, prefix);
}

static void norm_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm0 + ((w * 32) * 32));
    uint64_t wt_base_addr = hbm1;
    uint64_t feature_out_addr = (runtime0 + ((w * 32) * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 1024);
    CSB_Write(device, 133, 1024);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 1024);
    CSB_Write(device, 136, 1024);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, 1);
    CSB_Write(device, 139, ((w < 0) ? 32 : 32));
    CSB_Write(device, 140, 0);
    CSB_Write(device, 141, 196608);
    CSB_Write(device, 142, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 143, 65793);
    CSB_Write(device, 144, 0);
    CSB_Write(device, 145, 32);
#ifdef PRINT_STEP
    printf("start norm_step_1\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void activate_step_2(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm2 + ((w * 32) * 32));
    uint64_t wt_base_addr = hbm3;
    uint64_t feature_out_addr = (runtime1 + ((w * 32) * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 1024);
    CSB_Write(device, 133, 1024);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 1024);
    CSB_Write(device, 136, 1024);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, 1);
    CSB_Write(device, 139, ((w < 0) ? 32 : 32));
    CSB_Write(device, 140, (w ? 2 : 1));
    CSB_Write(device, 141, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 142, 0);
    CSB_Write(device, 143, 0);
    CSB_Write(device, 144, 0);
    CSB_Write(device, 145, 16);
#ifdef PRINT_STEP
    printf("start activate_step_2\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_3(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + ((w * 32) * 32));
    uint64_t wt_base_addr = (runtime1 + ((w * 32) * 32));
    uint64_t feature_out_addr = (runtime2 + ((w * 32) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 1024);
    CSB_Write(device, 133, 1024);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 1024);
    CSB_Write(device, 136, 1024);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, ((w < 0) ? 32 : 32));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 1024);
    CSB_Write(device, 142, 1024);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_3\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_4(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime2 + ((w * 32) * 32));
    uint64_t wt_base_addr = (hbm4 + ((w * 32) * 32));
    uint64_t feature_out_addr = (runtime0 + ((w * 32) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 1024);
    CSB_Write(device, 133, 1024);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 1024);
    CSB_Write(device, 136, 1024);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, ((w < 0) ? 32 : 32));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 1024);
    CSB_Write(device, 142, 1024);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_4\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void mvm_f16xi4_step_5(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 8; ch += 1) {
      uint64_t feature_in_addr = (runtime0 + (32 * w));
      uint64_t wt_base_addr = (hbm5 + (67584 * ch));
      uint64_t feature_out_addr = ((runtime3 + (32 * w)) + (32 * ((ch * 256) / 512)));
      uint64_t BN_base_addr = (hbm6 + (32 * ((ch * 256) / 256)));
      CSB_Write(device, 2, 16384);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 7) ? 256 : 256));
      CSB_Write(device, 8, (ch * 256));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 67584);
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
      printf("start mvm_f16xi4_step_5\n");
#endif
      while (CSB_Read(device, 1) != 1) {}
    }
  }
}

static void model_run(HANDLE& device) {
  norm_step_1(device);
  activate_step_2(device);
  elementwise_step_3(device);
  elementwise_step_4(device);
  mvm_f16xi4_step_5(device);
}
};
