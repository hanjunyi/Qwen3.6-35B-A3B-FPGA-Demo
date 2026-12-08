// Created by hanjunyi
#pragma once

namespace q36_gf_outer {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000001000;
// runtime storage define
uint64_t runtime0 = 0x00e000000;
// hbm_cache storage define
uint64_t hbm_cache0 = 0x00ef00000;

uint64_t column = hbm0;
uint64_t delta = hbm1;

uint64_t output = runtime0;
uint64_t output_0 = runtime0;
int wrap_output(HANDLE& device) {
  return CSB_Read(device, 40);
}

static void load_params() {

}

static void kvcache2hbm_step_1(HANDLE& device) {
  uint64_t feature_in_addr = hbm1;
  uint64_t feature_out_addr = hbm_cache0;
  CSB_Write(device, 130, (((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr));
  CSB_Write(device, 132, 32);
  CSB_Write(device, 133, 32);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr));
  CSB_Write(device, 135, 256);
  CSB_Write(device, 136, 64);
  CSB_Write(device, 137, 128);
  CSB_Write(device, 138, 1);
  CSB_Write(device, 139, 1);
  CSB_Write(device, 140, 1);
  CSB_Write(device, 141, 0);
  CSB_Write(device, 142, 2);
  CSB_Write(device, 143, 260);
  CSB_Write(device, 144, 0);
  CSB_Write(device, 145, 64);
#ifdef PRINT_STEP
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
}
static void mvm_f16xf16_step_2(HANDLE& device) {
  for (int h = 0; h < 1; h += 1) {
    for (int w = 0; w < 1; w += 1) {
      for (int ch = 0; ch < 1; ch += 1) {
        uint64_t feature_in_addr = ((hbm0 + (32 * (w * 128))) + (h * 4096));
        uint64_t wt_base_addr = ((hbm_cache0 + (((64 * ch) * 128) / 32)) + (h * 256));
        uint64_t feature_out_addr = ((runtime0 + (32 * (w * 128))) + ((h * 4096) / 1));
        CSB_Write(device, 2, 32);
        CSB_Write(device, 3, ((w < 0) ? 128 : 128));
        CSB_Write(device, 4, 1);
        CSB_Write(device, 5, ((w < 0) ? 128 : 128));
        CSB_Write(device, 6, 1);
        CSB_Write(device, 7, ((ch < 0) ? 128 : 128));
        CSB_Write(device, 8, (ch * 128));
        CSB_Write(device, 9, 128);
        CSB_Write(device, 10, ((uint32_t)feature_in_addr));
        CSB_Write(device, 11, ((uint32_t)wt_base_addr));
        CSB_Write(device, 12, 512);
        CSB_Write(device, 13, ((uint32_t)feature_out_addr));
        CSB_Write(device, 14, 0);
        CSB_Write(device, 15, 0);
        CSB_Write(device, 16, ((ch ? 1 : 0) * 2));
        CSB_Write(device, 17, 4);
        CSB_Write(device, 18, 253952);
        CSB_Write(device, 19, 65792);
        CSB_Write(device, 20, 65792);
        CSB_Write(device, 21, 0);
        CSB_Write(device, 22, 0);
        CSB_Write(device, 23, 0);
        CSB_Write(device, 24, 0);
        CSB_Write(device, 25, 0);
        CSB_Write(device, 26, 64);
        CSB_Write(device, 27, 260);
        CSB_Write(device, 28, 2);
        CSB_Write(device, 29, 4096);
        CSB_Write(device, 30, 4096);
        CSB_Write(device, 31, 4096);
        CSB_Write(device, 32, 4096);
        CSB_Write(device, 33, ((uint32_t)((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16))));
        CSB_Write(device, 34, 15);
#ifdef PRINT_STEP
        printf("start mvm_f16xf16_step_2\n");
#endif
        while (CSB_Read(device, 1) != 1) {}
      }
    }
  }
}

static void model_run(HANDLE& device) {
  kvcache2hbm_step_1(device);
  mvm_f16xf16_step_2(device);
}
};
