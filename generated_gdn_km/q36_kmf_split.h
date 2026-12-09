// Created by hanjunyi
#pragma once

namespace q36_kmf_split {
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
  uint64_t feature_in_addr_h0 = hbm0;
  uint64_t feature_out_addr_h0 = hbm_cache0;
  CSB_Write(device, 130, (((feature_in_addr_h0 & 1095216660480) >> 32) + ((feature_out_addr_h0 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h0));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h0));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h1 = (hbm0 + 4096);
  uint64_t feature_out_addr_h1 = (hbm_cache0 + 1024);
  CSB_Write(device, 130, (((feature_in_addr_h1 & 1095216660480) >> 32) + ((feature_out_addr_h1 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h1));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h1));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h2 = (hbm0 + 8192);
  uint64_t feature_out_addr_h2 = (hbm_cache0 + 2048);
  CSB_Write(device, 130, (((feature_in_addr_h2 & 1095216660480) >> 32) + ((feature_out_addr_h2 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h2));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h2));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h3 = (hbm0 + 12288);
  uint64_t feature_out_addr_h3 = (hbm_cache0 + 3072);
  CSB_Write(device, 130, (((feature_in_addr_h3 & 1095216660480) >> 32) + ((feature_out_addr_h3 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h3));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h3));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h4 = (hbm0 + 16384);
  uint64_t feature_out_addr_h4 = (hbm_cache0 + 4096);
  CSB_Write(device, 130, (((feature_in_addr_h4 & 1095216660480) >> 32) + ((feature_out_addr_h4 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h4));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h4));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h5 = (hbm0 + 20480);
  uint64_t feature_out_addr_h5 = (hbm_cache0 + 5120);
  CSB_Write(device, 130, (((feature_in_addr_h5 & 1095216660480) >> 32) + ((feature_out_addr_h5 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h5));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h5));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h6 = (hbm0 + 24576);
  uint64_t feature_out_addr_h6 = (hbm_cache0 + 6144);
  CSB_Write(device, 130, (((feature_in_addr_h6 & 1095216660480) >> 32) + ((feature_out_addr_h6 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h6));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h6));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h7 = (hbm0 + 28672);
  uint64_t feature_out_addr_h7 = (hbm_cache0 + 7168);
  CSB_Write(device, 130, (((feature_in_addr_h7 & 1095216660480) >> 32) + ((feature_out_addr_h7 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h7));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h7));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h8 = (hbm0 + 32768);
  uint64_t feature_out_addr_h8 = (hbm_cache0 + 8192);
  CSB_Write(device, 130, (((feature_in_addr_h8 & 1095216660480) >> 32) + ((feature_out_addr_h8 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h8));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h8));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h9 = (hbm0 + 36864);
  uint64_t feature_out_addr_h9 = (hbm_cache0 + 9216);
  CSB_Write(device, 130, (((feature_in_addr_h9 & 1095216660480) >> 32) + ((feature_out_addr_h9 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h9));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h9));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h10 = (hbm0 + 40960);
  uint64_t feature_out_addr_h10 = (hbm_cache0 + 10240);
  CSB_Write(device, 130, (((feature_in_addr_h10 & 1095216660480) >> 32) + ((feature_out_addr_h10 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h10));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h10));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h11 = (hbm0 + 45056);
  uint64_t feature_out_addr_h11 = (hbm_cache0 + 11264);
  CSB_Write(device, 130, (((feature_in_addr_h11 & 1095216660480) >> 32) + ((feature_out_addr_h11 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h11));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h11));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h12 = (hbm0 + 49152);
  uint64_t feature_out_addr_h12 = (hbm_cache0 + 12288);
  CSB_Write(device, 130, (((feature_in_addr_h12 & 1095216660480) >> 32) + ((feature_out_addr_h12 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h12));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h12));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h13 = (hbm0 + 53248);
  uint64_t feature_out_addr_h13 = (hbm_cache0 + 13312);
  CSB_Write(device, 130, (((feature_in_addr_h13 & 1095216660480) >> 32) + ((feature_out_addr_h13 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h13));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h13));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h14 = (hbm0 + 57344);
  uint64_t feature_out_addr_h14 = (hbm_cache0 + 14336);
  CSB_Write(device, 130, (((feature_in_addr_h14 & 1095216660480) >> 32) + ((feature_out_addr_h14 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h14));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h14));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h15 = (hbm0 + 61440);
  uint64_t feature_out_addr_h15 = (hbm_cache0 + 15360);
  CSB_Write(device, 130, (((feature_in_addr_h15 & 1095216660480) >> 32) + ((feature_out_addr_h15 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h15));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h15));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h16 = (hbm0 + 65536);
  uint64_t feature_out_addr_h16 = (hbm_cache0 + 16384);
  CSB_Write(device, 130, (((feature_in_addr_h16 & 1095216660480) >> 32) + ((feature_out_addr_h16 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h16));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h16));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h17 = (hbm0 + 69632);
  uint64_t feature_out_addr_h17 = (hbm_cache0 + 17408);
  CSB_Write(device, 130, (((feature_in_addr_h17 & 1095216660480) >> 32) + ((feature_out_addr_h17 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h17));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h17));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h18 = (hbm0 + 73728);
  uint64_t feature_out_addr_h18 = (hbm_cache0 + 18432);
  CSB_Write(device, 130, (((feature_in_addr_h18 & 1095216660480) >> 32) + ((feature_out_addr_h18 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h18));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h18));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h19 = (hbm0 + 77824);
  uint64_t feature_out_addr_h19 = (hbm_cache0 + 19456);
  CSB_Write(device, 130, (((feature_in_addr_h19 & 1095216660480) >> 32) + ((feature_out_addr_h19 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h19));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h19));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h20 = (hbm0 + 81920);
  uint64_t feature_out_addr_h20 = (hbm_cache0 + 20480);
  CSB_Write(device, 130, (((feature_in_addr_h20 & 1095216660480) >> 32) + ((feature_out_addr_h20 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h20));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h20));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h21 = (hbm0 + 86016);
  uint64_t feature_out_addr_h21 = (hbm_cache0 + 21504);
  CSB_Write(device, 130, (((feature_in_addr_h21 & 1095216660480) >> 32) + ((feature_out_addr_h21 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h21));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h21));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h22 = (hbm0 + 90112);
  uint64_t feature_out_addr_h22 = (hbm_cache0 + 22528);
  CSB_Write(device, 130, (((feature_in_addr_h22 & 1095216660480) >> 32) + ((feature_out_addr_h22 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h22));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h22));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h23 = (hbm0 + 94208);
  uint64_t feature_out_addr_h23 = (hbm_cache0 + 23552);
  CSB_Write(device, 130, (((feature_in_addr_h23 & 1095216660480) >> 32) + ((feature_out_addr_h23 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h23));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h23));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h24 = (hbm0 + 98304);
  uint64_t feature_out_addr_h24 = (hbm_cache0 + 24576);
  CSB_Write(device, 130, (((feature_in_addr_h24 & 1095216660480) >> 32) + ((feature_out_addr_h24 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h24));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h24));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h25 = (hbm0 + 102400);
  uint64_t feature_out_addr_h25 = (hbm_cache0 + 25600);
  CSB_Write(device, 130, (((feature_in_addr_h25 & 1095216660480) >> 32) + ((feature_out_addr_h25 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h25));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h25));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h26 = (hbm0 + 106496);
  uint64_t feature_out_addr_h26 = (hbm_cache0 + 26624);
  CSB_Write(device, 130, (((feature_in_addr_h26 & 1095216660480) >> 32) + ((feature_out_addr_h26 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h26));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h26));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h27 = (hbm0 + 110592);
  uint64_t feature_out_addr_h27 = (hbm_cache0 + 27648);
  CSB_Write(device, 130, (((feature_in_addr_h27 & 1095216660480) >> 32) + ((feature_out_addr_h27 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h27));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h27));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h28 = (hbm0 + 114688);
  uint64_t feature_out_addr_h28 = (hbm_cache0 + 28672);
  CSB_Write(device, 130, (((feature_in_addr_h28 & 1095216660480) >> 32) + ((feature_out_addr_h28 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h28));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h28));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h29 = (hbm0 + 118784);
  uint64_t feature_out_addr_h29 = (hbm_cache0 + 29696);
  CSB_Write(device, 130, (((feature_in_addr_h29 & 1095216660480) >> 32) + ((feature_out_addr_h29 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h29));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h29));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h30 = (hbm0 + 122880);
  uint64_t feature_out_addr_h30 = (hbm_cache0 + 30720);
  CSB_Write(device, 130, (((feature_in_addr_h30 & 1095216660480) >> 32) + ((feature_out_addr_h30 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h30));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h30));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
  uint64_t feature_in_addr_h31 = (hbm0 + 126976);
  uint64_t feature_out_addr_h31 = (hbm_cache0 + 31744);
  CSB_Write(device, 130, (((feature_in_addr_h31 & 1095216660480) >> 32) + ((feature_out_addr_h31 & 1095216660480) >> 24)));
  CSB_Write(device, 131, ((uint32_t)feature_in_addr_h31));
  CSB_Write(device, 132, 4096);
  CSB_Write(device, 133, 4096);
  CSB_Write(device, 134, ((uint32_t)feature_out_addr_h31));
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
  printf("start kvcache2hbm_step_1\n");
#endif
  while (CSB_Read(device, 129) != 1) {}
}

static void model_run(HANDLE& device) {
  kvcache2hbm_step_1(device);
}
};
