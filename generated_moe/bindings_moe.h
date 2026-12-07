// Created by hanjunyi
#pragma once
#include "q36_moe_add.h"
static void q36_moe_add_bind(HANDLE& device,uint64_t left,uint64_t right,uint64_t output) {
q36_moe_add::hbm0=left;
q36_moe_add::hbm1=right;
q36_moe_add::runtime0=output;
q36_moe_add::model_run(device);
}
