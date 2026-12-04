// Created by hanjunyi
#pragma once
#include "qwen36_scheme_a.h"
static int q36_run_backend_graph(HANDLE& device, int graph, const uint64_t* params,
                                 uint64_t input_address, const uint64_t* outputs) {
  switch (graph) {
    case 0: {
      qwen36_gdn_projection::hbm0 = params[0];
      qwen36_gdn_projection::hbm1 = params[1];
      qwen36_gdn_projection::hbm2 = params[2];
      qwen36_gdn_projection::hbm3 = params[3];
      qwen36_gdn_projection::hbm4 = params[4];
      qwen36_gdn_projection::hbm5 = params[5];
      qwen36_gdn_projection::hbm6 = params[6];
      qwen36_gdn_projection::hbm7 = params[7];
      qwen36_gdn_projection::runtime0 = input_address;
      qwen36_gdn_projection::runtime1 = outputs[0];
      qwen36_gdn_projection::runtime2 = outputs[1];
      qwen36_gdn_projection::runtime3 = outputs[2];
      qwen36_gdn_projection::runtime4 = outputs[3];
      qwen36_gdn_projection::model_run(device);
      return 0;
    }
    case 1: {
      qwen36_full_attention_projection::hbm0 = params[0];
      qwen36_full_attention_projection::hbm1 = params[1];
      qwen36_full_attention_projection::hbm2 = params[2];
      qwen36_full_attention_projection::hbm3 = params[3];
      qwen36_full_attention_projection::hbm4 = params[4];
      qwen36_full_attention_projection::hbm5 = params[5];
      qwen36_full_attention_projection::runtime0 = input_address;
      qwen36_full_attention_projection::runtime1 = outputs[0];
      qwen36_full_attention_projection::runtime2 = outputs[1];
      qwen36_full_attention_projection::runtime3 = outputs[2];
      qwen36_full_attention_projection::model_run(device);
      return 0;
    }
    case 2: {
      qwen36_moe_gate_up::hbm0 = params[0];
      qwen36_moe_gate_up::hbm1 = params[1];
      qwen36_moe_gate_up::hbm2 = params[2];
      qwen36_moe_gate_up::hbm3 = params[3];
      qwen36_moe_gate_up::runtime0 = input_address;
      qwen36_moe_gate_up::runtime1 = outputs[0];
      qwen36_moe_gate_up::runtime2 = outputs[1];
      qwen36_moe_gate_up::model_run(device);
      return 0;
    }
    case 3: {
      qwen36_linear_128_512::hbm0 = params[0];
      qwen36_linear_128_512::hbm1 = params[1];
      qwen36_linear_128_512::runtime0 = input_address;
      qwen36_linear_128_512::runtime1 = outputs[0];
      qwen36_linear_128_512::model_run(device);
      return 0;
    }
    case 4: {
      qwen36_linear_512_512::hbm0 = params[0];
      qwen36_linear_512_512::hbm1 = params[1];
      qwen36_linear_512_512::runtime0 = input_address;
      qwen36_linear_512_512::runtime1 = outputs[0];
      qwen36_linear_512_512::model_run(device);
      return 0;
    }
    case 5: {
      qwen36_linear_2048_32::hbm0 = params[0];
      qwen36_linear_2048_32::hbm1 = params[1];
      qwen36_linear_2048_32::runtime0 = input_address;
      qwen36_linear_2048_32::runtime1 = outputs[0];
      qwen36_linear_2048_32::model_run(device);
      return 0;
    }
    case 6: {
      qwen36_linear_2048_256::hbm0 = params[0];
      qwen36_linear_2048_256::hbm1 = params[1];
      qwen36_linear_2048_256::runtime0 = input_address;
      qwen36_linear_2048_256::runtime1 = outputs[0];
      qwen36_linear_2048_256::model_run(device);
      return 0;
    }
    case 7: {
      qwen36_linear_2048_512::hbm0 = params[0];
      qwen36_linear_2048_512::hbm1 = params[1];
      qwen36_linear_2048_512::runtime0 = input_address;
      qwen36_linear_2048_512::runtime1 = outputs[0];
      qwen36_linear_2048_512::model_run(device);
      return 0;
    }
    case 8: {
      qwen36_linear_512_2048::hbm0 = params[0];
      qwen36_linear_512_2048::hbm1 = params[1];
      qwen36_linear_512_2048::runtime0 = input_address;
      qwen36_linear_512_2048::runtime1 = outputs[0];
      qwen36_linear_512_2048::model_run(device);
      return 0;
    }
    case 9: {
      qwen36_linear_2048_8192::hbm0 = params[0];
      qwen36_linear_2048_8192::hbm1 = params[1];
      qwen36_linear_2048_8192::runtime0 = input_address;
      qwen36_linear_2048_8192::runtime1 = outputs[0];
      qwen36_linear_2048_8192::model_run(device);
      return 0;
    }
    case 10: {
      qwen36_linear_2048_4096::hbm0 = params[0];
      qwen36_linear_2048_4096::hbm1 = params[1];
      qwen36_linear_2048_4096::runtime0 = input_address;
      qwen36_linear_2048_4096::runtime1 = outputs[0];
      qwen36_linear_2048_4096::model_run(device);
      return 0;
    }
    case 11: {
      qwen36_linear_4096_2048::hbm0 = params[0];
      qwen36_linear_4096_2048::hbm1 = params[1];
      qwen36_linear_4096_2048::runtime0 = input_address;
      qwen36_linear_4096_2048::runtime1 = outputs[0];
      qwen36_linear_4096_2048::model_run(device);
      return 0;
    }
    case 12: {
      qwen36_linear_2048_1024::hbm0 = params[0];
      qwen36_linear_2048_1024::hbm1 = params[1];
      qwen36_linear_2048_1024::runtime0 = input_address;
      qwen36_linear_2048_1024::runtime1 = outputs[0];
      qwen36_linear_2048_1024::model_run(device);
      return 0;
    }
    default: return -1;
  }
}
