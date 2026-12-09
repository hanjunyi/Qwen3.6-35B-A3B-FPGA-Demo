// Created by hanjunyi
#pragma once

namespace q36_kmf_unsplit {
// hbm storage define
uint64_t hbm0 = 0x000000000;
// hbm_cache storage define
uint64_t hbm_cache0 = 0x00ef00000;

uint64_t state = hbm0;

uint64_t output = hbm_cache0;
uint64_t output_0 = hbm_cache0;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void load_params() {

}

static void kvcache2hbm_step_1(HANDLE& device) {
  uint64_t feature_in_addr = hbm0;
  uint64_t feature_out_addr = hbm_cache0;
  CSB_Write(device, 130, (((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr));
  CSB_Write(device, 135, 1024);
  CSB_Write(device, 136, 256);
  CSB_Write(device, 137, 128);
  CSB_Write(device, 138, 1);
  CSB_Write(device, 139, 128);
  CSB_Write(device, 140, 32);
  CSB_Write(device, 141, 0);
  CSB_Write(device, 142, 2);
  CSB_Write(device, 143, 2052);
  CSB_Write(device, 144, 0);
  CSB_Write(device, 145, 64);
#ifdef PRINT_STEP
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
}

static void model_run(HANDLE& device) {
  kvcache2hbm_step_1(device);
}
};
