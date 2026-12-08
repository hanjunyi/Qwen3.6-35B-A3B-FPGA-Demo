// Created by hanjunyi
#pragma once

namespace q36_gf_delta {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000000400;
uint64_t hbm2 = 0x000000800;
// runtime storage define
uint64_t runtime0 = 0x00e000000;
uint64_t runtime1 = 0x00e000400;

uint64_t value = hbm0;
uint64_t prediction = hbm1;
uint64_t beta = hbm2;

uint64_t output = runtime1;
uint64_t output_0 = runtime1;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void load_params() {

}

static void elementwise_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm0 + ((w * 32) * 32));
    uint64_t wt_base_addr = (hbm1 + ((w * 32) * 32));
    uint64_t feature_out_addr = (runtime0 + ((w * 32) * 32));
    CSB_Write(device, 130, 1);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 1024);
    CSB_Write(device, 133, 1024);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 1024);
    CSB_Write(device, 136, 1024);
    CSB_Write(device, 137, 128);
    CSB_Write(device, 138, ((w < 0) ? 32 : 32));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 1024);
    CSB_Write(device, 142, 1024);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_1\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void elementwise_step_2(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + ((w * 32) * 32));
    uint64_t wt_base_addr = (hbm2 + ((w * 32) * 32));
    uint64_t feature_out_addr = (runtime1 + ((w * 32) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 1024);
    CSB_Write(device, 133, 1024);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 1024);
    CSB_Write(device, 136, 1024);
    CSB_Write(device, 137, 128);
    CSB_Write(device, 138, ((w < 0) ? 32 : 32));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 1024);
    CSB_Write(device, 142, 1024);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_2\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}

static void model_run(HANDLE& device) {
  elementwise_step_1(device);
  elementwise_step_2(device);
}
};
