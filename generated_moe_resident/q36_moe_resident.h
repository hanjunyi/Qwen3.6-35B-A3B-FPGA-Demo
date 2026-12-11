// Created by hanjunyi
#pragma once

namespace q36_moe_resident {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000000080;
uint64_t hbm2 = 0x000004280;
uint64_t hbm3 = 0x0000042c0;
uint64_t hbm4 = 0x000004340;
uint64_t hbm5 = 0x000008540;
uint64_t hbm6 = 0x000008580;
uint64_t hbm7 = 0x0000085a0;
uint64_t hbm8 = 0x00000cda0;
// runtime storage define
uint64_t runtime0 = 0x00e000000;
uint64_t runtime1 = 0x00e000020;
uint64_t runtime2 = 0x00e000040;
uint64_t runtime3 = 0x00e000060;

uint64_t x = hbm0;

uint64_t output = runtime3;
uint64_t output_0 = runtime3;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void gate_w_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/gate_w_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm1 + (port * 268435456))), 16896);
  }
}
static void gate_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/gate_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm2 + (port * 268435456))), 64);
  }
}
static void silu_lut_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 1; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/silu_lut_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm3 + (port * 268435456))), 128);
  }
}
static void up_w_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/up_w_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm4 + (port * 268435456))), 16896);
  }
}
static void up_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/up_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm5 + (port * 268435456))), 64);
  }
}
static void scale_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/scale_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm6 + (port * 268435456))), 32);
  }
}
static void down_w_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/down_w_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm7 + (port * 268435456))), 18432);
  }
}
static void down_bn_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/down_bn_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm8 + (port * 268435456))), 128);
  }
}

static void load_params(HANDLE& h2cx, char* prefix) {
  gate_w_load_param(h2cx, prefix);
  gate_bn_load_param(h2cx, prefix);
  silu_lut_load_param(h2cx, prefix);
  up_w_load_param(h2cx, prefix);
  up_bn_load_param(h2cx, prefix);
  scale_load_param(h2cx, prefix);
  down_w_load_param(h2cx, prefix);
  down_bn_load_param(h2cx, prefix);
}

static void mvm_f16xi4_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 1; ch += 1) {
      uint64_t feature_in_addr = (hbm0 + (32 * w));
      uint64_t wt_base_addr = (hbm1 + (16896 * ch));
      uint64_t feature_out_addr = ((runtime0 + (32 * w)) + (32 * ((ch * 512) / 512)));
      uint64_t BN_base_addr = (hbm2 + (32 * ((ch * 512) / 256)));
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
      printf("start mvm_f16xi4_step_1\n");
#endif
      while (CSB_Read(device, 1) != 1) {}
    }
  }
}
static void activate_step_2(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + (w * 32));
    uint64_t wt_base_addr = hbm3;
    uint64_t feature_out_addr = (runtime1 + (w * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, 1);
    CSB_Write(device, 139, ((w < 0) ? 1 : 1));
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
    uint64_t feature_in_addr = (runtime0 + (w * 32));
    uint64_t wt_base_addr = (runtime1 + (w * 32));
    uint64_t feature_out_addr = (runtime2 + (w * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, ((w < 0) ? 1 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_3\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void mvm_f16xi4_step_4(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 1; ch += 1) {
      uint64_t feature_in_addr = (hbm0 + (32 * w));
      uint64_t wt_base_addr = (hbm4 + (16896 * ch));
      uint64_t feature_out_addr = ((runtime0 + (32 * w)) + (32 * ((ch * 512) / 512)));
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
      printf("start mvm_f16xi4_step_4\n");
#endif
      while (CSB_Read(device, 1) != 1) {}
    }
  }
}
static void elementwise_step_5(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime2 + (w * 32));
    uint64_t wt_base_addr = (runtime0 + (w * 32));
    uint64_t feature_out_addr = (runtime1 + (w * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, ((w < 0) ? 1 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_5\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_6(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime1 + (w * 32));
    uint64_t wt_base_addr = (hbm6 + (w * 32));
    uint64_t feature_out_addr = (runtime2 + (w * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 512);
    CSB_Write(device, 138, ((w < 0) ? 1 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_6\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void mvm_f16xi4_step_7(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 2; ch += 1) {
      uint64_t feature_in_addr = (runtime2 + (32 * w));
      uint64_t wt_base_addr = (hbm7 + (9216 * ch));
      uint64_t feature_out_addr = ((runtime3 + (32 * w)) + (32 * ((ch * 1024) / 512)));
      uint64_t BN_base_addr = (hbm8 + (32 * ((ch * 1024) / 256)));
      CSB_Write(device, 2, 512);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 1) ? 1024 : 1024));
      CSB_Write(device, 8, (ch * 1024));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 2304);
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
      CSB_Write(device, 24, 512);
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
      printf("start mvm_f16xi4_step_7\n");
#endif
      while (CSB_Read(device, 1) != 1) {}
    }
  }
}

static void model_run(HANDLE& device) {
  mvm_f16xi4_step_1(device);
  activate_step_2(device);
  elementwise_step_3(device);
  mvm_f16xi4_step_4(device);
  elementwise_step_5(device);
  elementwise_step_6(device);
  mvm_f16xi4_step_7(device);
}
};
