// Created by hanjunyi
#pragma once

namespace q36_kn_conv_silu {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000000200;
uint64_t hbm2 = 0x000000400;
uint64_t hbm3 = 0x000000600;
uint64_t hbm4 = 0x000000800;
uint64_t hbm5 = 0x000000a00;
uint64_t hbm6 = 0x000000c00;
uint64_t hbm7 = 0x000000e00;
uint64_t hbm8 = 0x000001000;
// runtime storage define
uint64_t runtime0 = 0x00e000000;
uint64_t runtime1 = 0x00e000200;
uint64_t runtime2 = 0x00e000400;

uint64_t hist0 = hbm0;
uint64_t hist1 = hbm2;
uint64_t hist2 = hbm4;
uint64_t raw = hbm6;

uint64_t output = runtime2;
uint64_t output_0 = runtime2;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void tap0_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/tap0_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm1 + (port * 268435456))), 512);
  }
}
static void tap1_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/tap1_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm3 + (port * 268435456))), 512);
  }
}
static void tap2_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/tap2_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm5 + (port * 268435456))), 512);
  }
}
static void tap3_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/tap3_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm7 + (port * 268435456))), 512);
  }
}
static void sigmoid_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 1; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/sigmoid_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm8 + (port * 268435456))), 128);
  }
}

static void load_params(HANDLE& h2cx, char* prefix) {
  tap0_load_param(h2cx, prefix);
  tap1_load_param(h2cx, prefix);
  tap2_load_param(h2cx, prefix);
  tap3_load_param(h2cx, prefix);
  sigmoid_load_param(h2cx, prefix);
}

static void elementwise_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm0 + ((w * 64) * 32));
    uint64_t wt_base_addr = (hbm1 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime0 + ((w * 64) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_1\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_2(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm2 + ((w * 64) * 32));
    uint64_t wt_base_addr = (hbm3 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime1 + ((w * 64) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_2\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_3(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + ((w * 64) * 32));
    uint64_t wt_base_addr = (runtime1 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime2 + ((w * 64) * 32));
    CSB_Write(device, 130, 0);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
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
static void elementwise_step_4(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm4 + ((w * 64) * 32));
    uint64_t wt_base_addr = (hbm5 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime0 + ((w * 64) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_4\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_5(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime2 + ((w * 64) * 32));
    uint64_t wt_base_addr = (runtime0 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime1 + ((w * 64) * 32));
    CSB_Write(device, 130, 0);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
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
    uint64_t feature_in_addr = (hbm6 + ((w * 64) * 32));
    uint64_t wt_base_addr = (hbm7 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime2 + ((w * 64) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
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
static void elementwise_step_7(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime1 + ((w * 64) * 32));
    uint64_t wt_base_addr = (runtime2 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime0 + ((w * 64) * 32));
    CSB_Write(device, 130, 0);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_7\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void activate_step_8(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + ((w * 64) * 32));
    uint64_t wt_base_addr = hbm8;
    uint64_t feature_out_addr = (runtime1 + ((w * 64) * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, 1);
    CSB_Write(device, 139, ((w < 0) ? 64 : 1));
    CSB_Write(device, 140, (w ? 2 : 1));
    CSB_Write(device, 141, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 142, 0);
    CSB_Write(device, 143, 0);
    CSB_Write(device, 144, 0);
    CSB_Write(device, 145, 16);
#ifdef PRINT_STEP
    printf("start activate_step_8\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_9(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + ((w * 64) * 32));
    uint64_t wt_base_addr = (runtime1 + ((w * 64) * 32));
    uint64_t feature_out_addr = (runtime2 + ((w * 64) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 8192);
    CSB_Write(device, 138, ((w < 0) ? 64 : 1));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 32);
    CSB_Write(device, 142, 32);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_9\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}

static void model_run(HANDLE& device) {
  elementwise_step_1(device);
  elementwise_step_2(device);
  elementwise_step_3(device);
  elementwise_step_4(device);
  elementwise_step_5(device);
  elementwise_step_6(device);
  elementwise_step_7(device);
  activate_step_8(device);
  elementwise_step_9(device);
}
};
