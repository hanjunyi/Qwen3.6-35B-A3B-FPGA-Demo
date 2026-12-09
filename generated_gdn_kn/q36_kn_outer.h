// Created by hanjunyi
#pragma once

namespace q36_kn_outer {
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
  CSB_Write_Burst_16(130, (((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)), ((uint32_t)feature_in_addr), 32, 32, ((uint32_t)feature_out_addr), 256, 64, 128, 1, 1, 1, 0, 2, 260, 0, 64);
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
        CSB_Write_Burst_33(2, 32, ((w < 0) ? 128 : 128), 1, ((w < 0) ? 128 : 128), 1, ((ch < 0) ? 128 : 128), (ch * 128), 128, ((uint32_t)feature_in_addr), ((uint32_t)wt_base_addr), 512, ((uint32_t)feature_out_addr), 0, 0, ((ch ? 1 : 0) * 2), 4, 253952, 65792, 65792, 0, 0, 0, 0, 0, 64, 260, 2, 4096, 4096, 4096, 4096, ((uint32_t)((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16))), 15);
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
