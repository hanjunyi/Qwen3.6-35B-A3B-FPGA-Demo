// Created by hanjunyi
#pragma once

namespace q36_kn_update {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000020000;
// runtime storage define
uint64_t runtime0 = 0x00e000000;

uint64_t decayed = hbm0;
uint64_t outer = hbm1;

uint64_t output = runtime0;
uint64_t output_0 = runtime0;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void load_params() {

}

static void elementwise_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm0 + ((w * 4096) * 32));
    uint64_t wt_base_addr = (hbm1 + ((w * 4096) * 32));
    uint64_t feature_out_addr = (runtime0 + ((w * 4096) * 32));
    CSB_Write(device, 130, 0);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 131072);
    CSB_Write(device, 133, 131072);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 131072);
    CSB_Write(device, 136, 131072);
    CSB_Write(device, 137, 128);
    CSB_Write(device, 138, ((w < 0) ? 4096 : 4096));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 131072);
    CSB_Write(device, 142, 131072);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_1\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}

static void model_run(HANDLE& device) {
  elementwise_step_1(device);
}
};
