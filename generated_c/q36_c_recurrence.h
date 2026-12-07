// Created by hanjunyi
#pragma once

namespace q36_c_recurrence {
// hbm storage define
uint64_t hbm0 = 0x000000000;
uint64_t hbm1 = 0x000001000;
uint64_t hbm2 = 0x000002000;
uint64_t hbm3 = 0x000003000;
uint64_t hbm4 = 0x000003020;
uint64_t hbm5 = 0x000003040;
uint64_t hbm6 = 0x000003060;
// hbm_cache storage define
uint64_t hbm_cache0 = 0x00ef00000;
uint64_t hbm_cache1 = 0x00ef00400;
uint64_t hbm_cache2 = 0x00ef00500;
// runtime storage define
uint64_t runtime0 = 0x00ee00000;
uint64_t runtime1 = 0x00ee01000;
uint64_t runtime2 = 0x00ee01020;
uint64_t runtime3 = 0x00ee01040;
uint64_t runtime4 = 0x00ee02040;

uint64_t state = hbm0;
uint64_t alpha = hbm1;
uint64_t key_column = hbm2;
uint64_t value = hbm3;
uint64_t key = hbm4;
uint64_t beta = hbm5;
uint64_t query = hbm6;

uint64_t output_0 = runtime4;
uint64_t output_1 = runtime2;

static void load_params() {

}

static void elementwise_step_1(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm0 + ((w * 128) * 32));
    uint64_t wt_base_addr = (hbm1 + ((w * 128) * 32));
    uint64_t feature_out_addr = (runtime0 + ((w * 128) * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 4096);
    CSB_Write(device, 133, 4096);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 4096);
    CSB_Write(device, 136, 4096);
    CSB_Write(device, 137, 128);
    CSB_Write(device, 138, ((w < 0) ? 128 : 128));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 4096);
    CSB_Write(device, 142, 4096);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_1\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void kvcache2hbm_step_2(HANDLE& device) {
  uint64_t feature_in_addr = runtime0;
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
  CSB_Write(device, 140, 1);
  CSB_Write(device, 141, 0);
  CSB_Write(device, 142, 2);
  CSB_Write(device, 143, 260);
  CSB_Write(device, 144, 0);
  CSB_Write(device, 145, 64);
#ifdef PRINT_STEP
  printf("start kvcache2hbm_step_2\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
}
static void mvm_f16xf16_step_3(HANDLE& device) {
  for (int h = 0; h < 1; h += 1) {
    for (int w = 0; w < 1; w += 1) {
      for (int ch = 0; ch < 1; ch += 1) {
        uint64_t feature_in_addr = ((hbm4 + (32 * w)) + (h * 32));
        uint64_t wt_base_addr = ((hbm_cache0 + (((256 * ch) * 128) / 32)) + (h * 1024));
        uint64_t feature_out_addr = ((runtime1 + (32 * w)) + ((h * 32) / 1));
        CSB_Write(device, 2, 128);
        CSB_Write(device, 3, ((w < 0) ? 1 : 1));
        CSB_Write(device, 4, 1);
        CSB_Write(device, 5, ((w < 0) ? 1 : 1));
        CSB_Write(device, 6, 1);
        CSB_Write(device, 7, ((ch < 0) ? 128 : 128));
        CSB_Write(device, 8, (ch * 128));
        CSB_Write(device, 9, 128);
        CSB_Write(device, 10, ((uint32_t)feature_in_addr));
        CSB_Write(device, 11, ((uint32_t)wt_base_addr));
        CSB_Write(device, 12, 2048);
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
        CSB_Write(device, 26, 256);
        CSB_Write(device, 27, 260);
        CSB_Write(device, 28, 2);
        CSB_Write(device, 29, 32);
        CSB_Write(device, 30, 32);
        CSB_Write(device, 31, 32);
        CSB_Write(device, 32, 32);
        CSB_Write(device, 33, ((uint32_t)((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16))));
        CSB_Write(device, 34, 15);
#ifdef PRINT_STEP
        printf("start mvm_f16xf16_step_3\n");
#endif
        while (CSB_Read(device, 1) != 1) {}
      }
    }
  }
}
static void elementwise_step_4(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (hbm3 + (w * 32));
    uint64_t wt_base_addr = (runtime1 + (w * 32));
    uint64_t feature_out_addr = (runtime2 + (w * 32));
    CSB_Write(device, 130, 1);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 128);
    CSB_Write(device, 138, ((w < 0) ? 1 : 1));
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
    uint64_t feature_in_addr = (runtime2 + (w * 32));
    uint64_t wt_base_addr = (hbm5 + (w * 32));
    uint64_t feature_out_addr = (runtime1 + (w * 32));
    CSB_Write(device, 130, 2);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 32);
    CSB_Write(device, 133, 32);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 32);
    CSB_Write(device, 136, 32);
    CSB_Write(device, 137, 128);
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
static void kvcache2hbm_step_6(HANDLE& device) {
  uint64_t feature_in_addr = runtime1;
  uint64_t feature_out_addr = hbm_cache1;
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
  printf("start kvcache2hbm_step_6\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
}
static void mvm_f16xf16_step_7(HANDLE& device) {
  for (int h = 0; h < 1; h += 1) {
    for (int w = 0; w < 1; w += 1) {
      for (int ch = 0; ch < 1; ch += 1) {
        uint64_t feature_in_addr = ((hbm2 + (32 * (w * 128))) + (h * 4096));
        uint64_t wt_base_addr = ((hbm_cache1 + (((64 * ch) * 128) / 32)) + (h * 256));
        uint64_t feature_out_addr = ((runtime3 + (32 * (w * 128))) + ((h * 4096) / 1));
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
        printf("start mvm_f16xf16_step_7\n");
#endif
        while (CSB_Read(device, 1) != 1) {}
      }
    }
  }
}
static void elementwise_step_8(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime0 + ((w * 128) * 32));
    uint64_t wt_base_addr = (runtime3 + ((w * 128) * 32));
    uint64_t feature_out_addr = (runtime4 + ((w * 128) * 32));
    CSB_Write(device, 130, 0);
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 4096);
    CSB_Write(device, 133, 4096);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 4096);
    CSB_Write(device, 136, 4096);
    CSB_Write(device, 137, 128);
    CSB_Write(device, 138, ((w < 0) ? 128 : 128));
    CSB_Write(device, 139, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 140, ((uint32_t)wt_base_addr));
    CSB_Write(device, 141, 4096);
    CSB_Write(device, 142, 4096);
    CSB_Write(device, 145, 2);
#ifdef PRINT_STEP
    printf("start elementwise_step_8\n");
#endif
    while (CSB_Read(device, 129) != 1) {}
  }
}
static void kvcache2hbm_step_9(HANDLE& device) {
  uint64_t feature_in_addr = runtime4;
  uint64_t feature_out_addr = hbm_cache2;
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
  CSB_Write(device, 140, 1);
  CSB_Write(device, 141, 0);
  CSB_Write(device, 142, 2);
  CSB_Write(device, 143, 260);
  CSB_Write(device, 144, 0);
  CSB_Write(device, 145, 64);
#ifdef PRINT_STEP
  printf("start kvcache2hbm_step_9\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
}
static void mvm_f16xf16_step_10(HANDLE& device) {
  for (int h = 0; h < 1; h += 1) {
    for (int w = 0; w < 1; w += 1) {
      for (int ch = 0; ch < 1; ch += 1) {
        uint64_t feature_in_addr = ((hbm6 + (32 * w)) + (h * 32));
        uint64_t wt_base_addr = ((hbm_cache2 + (((256 * ch) * 128) / 32)) + (h * 1024));
        uint64_t feature_out_addr = ((runtime2 + (32 * w)) + ((h * 32) / 1));
        CSB_Write(device, 2, 128);
        CSB_Write(device, 3, ((w < 0) ? 1 : 1));
        CSB_Write(device, 4, 1);
        CSB_Write(device, 5, ((w < 0) ? 1 : 1));
        CSB_Write(device, 6, 1);
        CSB_Write(device, 7, ((ch < 0) ? 128 : 128));
        CSB_Write(device, 8, (ch * 128));
        CSB_Write(device, 9, 128);
        CSB_Write(device, 10, ((uint32_t)feature_in_addr));
        CSB_Write(device, 11, ((uint32_t)wt_base_addr));
        CSB_Write(device, 12, 2048);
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
        CSB_Write(device, 26, 256);
        CSB_Write(device, 27, 260);
        CSB_Write(device, 28, 2);
        CSB_Write(device, 29, 32);
        CSB_Write(device, 30, 32);
        CSB_Write(device, 31, 32);
        CSB_Write(device, 32, 32);
        CSB_Write(device, 33, ((uint32_t)((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16))));
        CSB_Write(device, 34, 15);
#ifdef PRINT_STEP
        printf("start mvm_f16xf16_step_10\n");
#endif
        while (CSB_Read(device, 1) != 1) {}
      }
    }
  }
}

static void model_run(HANDLE& device) {
  elementwise_step_1(device);
  kvcache2hbm_step_2(device);
  mvm_f16xf16_step_3(device);
  elementwise_step_4(device);
  elementwise_step_5(device);
  kvcache2hbm_step_6(device);
  mvm_f16xf16_step_7(device);
  elementwise_step_8(device);
  kvcache2hbm_step_9(device);
  mvm_f16xf16_step_10(device);
}
};
