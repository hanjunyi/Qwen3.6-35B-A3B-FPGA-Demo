// Created by hanjunyi
#pragma once

namespace q36_c_l2norm {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000000400;
// runtime storage define
uint64_t runtime0 = 0x00ee00000;

uint64_t qk_augmented = hbm0;

uint64_t output = runtime0;
uint64_t output_0 = runtime0;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void l2_gain_load_param(HANDLE& h2cx, char* prefix) {
  for (uint64_t port = 0; port < 32; port += 1) {
    char real_path[256];
    sprintf(real_path, "%s/l2_gain_%02lu.bin", prefix, port);
    DDR_Write_bin(h2cx, real_path, ((uint64_t)(hbm1 + (port * 268435456))), 64);
  }
}

static void load_params(HANDLE& h2cx, char* prefix) {
  l2_gain_load_param(h2cx, prefix);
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

static void model_run(HANDLE& device) {
  norm_step_1(device);
}
};
