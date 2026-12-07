// Created by hanjunyi
#pragma once

namespace q36_c_gates {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000000020;
uint64_t hbm2 = 0x000000040;
uint64_t hbm3 = 0x0000000c0;
uint64_t hbm4 = 0x0000000e0;
uint64_t hbm5 = 0x000000160;
uint64_t hbm6 = 0x000000180;
// runtime storage define
uint64_t runtime0 = 0x00ee00000;
uint64_t runtime1 = 0x00ee00020;

uint64_t a = hbm0;
uint64_t b = hbm5;

uint64_t output_0 = runtime1;
uint64_t output_1 = runtime0;

static void dt_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/dt_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm1 + (port * 268435456))), 32);
  }
}
static void softplus_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 1; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/softplus_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm2 + (port * 268435456))), 128);
  }
}
static void negative_rate_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/negative_rate_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm3 + (port * 268435456))), 32);
  }
}
static void exp_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 1; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/exp_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm4 + (port * 268435456))), 128);
  }
}
static void sigmoid_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 1; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/sigmoid_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm6 + (port * 268435456))), 128);
  }
}

static void load_params(HANDLE& h2cx, char* prefix) {
  dt_load_param(h2cx, prefix);
  softplus_load_param(h2cx, prefix);
  negative_rate_load_param(h2cx, prefix);
  exp_load_param(h2cx, prefix);
  sigmoid_load_param(h2cx, prefix);
}

static void elementwise_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm0 + (w * 32));
    uint64_t wt_base_addr = (hbm1 + (w * 32));
    uint64_t feature_out_addr = (runtime0 + (w * 32));
    CSB_Write(device, 130, 0);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 32);
    CSB_Write(device, 138, ((w < 0) ? 1 : 1));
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
static void activate_step_2(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + (w * 32));
    uint64_t wt_base_addr = hbm2;
    uint64_t feature_out_addr = (runtime1 + (w * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 32);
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
    uint64_t feature_in_addr = (runtime1 + (w * 32));
    uint64_t wt_base_addr = (hbm3 + (w * 32));
    uint64_t feature_out_addr = (runtime0 + (w * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 32);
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
static void activate_step_4(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + (w * 32));
    uint64_t wt_base_addr = hbm4;
    uint64_t feature_out_addr = (runtime1 + (w * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 32);
    CSB_Write(device, 138, 1);
    CSB_Write(device, 139, ((w < 0) ? 1 : 1));
    CSB_Write(device, 140, (w ? 2 : 1));
    CSB_Write(device, 141, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 142, 0);
    CSB_Write(device, 143, 0);
    CSB_Write(device, 144, 0);
    CSB_Write(device, 145, 16);
#ifdef PRINT_STEP
    printf("start activate_step_4\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void activate_step_5(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm5 + (w * 32));
    uint64_t wt_base_addr = hbm6;
    uint64_t feature_out_addr = (runtime0 + (w * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 32);
    CSB_Write(device, 138, 1);
    CSB_Write(device, 139, ((w < 0) ? 1 : 1));
    CSB_Write(device, 140, (w ? 2 : 1));
    CSB_Write(device, 141, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 142, 0);
    CSB_Write(device, 143, 0);
    CSB_Write(device, 144, 0);
    CSB_Write(device, 145, 16);
#ifdef PRINT_STEP
    printf("start activate_step_5\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}

static void model_run(HANDLE& device) {
  elementwise_step_1(device);
  activate_step_2(device);
  elementwise_step_3(device);
  activate_step_4(device);
  activate_step_5(device);
}
};
