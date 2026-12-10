<!-- Created by hanjunyi -->
# 第十七次：MoE 对齐按 `MOE_ALIGNMENT_AUDIT.md` 建议顺序推进（新增未提交）

按用户要求一次做完建议顺序的 5 项。核对范围只含 `MoE_Flow_Release`（30b）与本工程，未引入工程4/工程5（无 MoE 架构）；旧工程只读、远端不动、不改 bitstream/驱动，不自动 commit/push。

## 1. 逐槽缓存校验（30b `QWEN3_EXPERT_CACHE_VERIFY` 类比）— 已做

`runtime/expert_cache.py` 新增 `verify(layer,slots,reader=None)`：把每个占用槽的 HBM 记录读回，与 `ExpertStore.read` 的 indexed SSD 记录逐字节比对（只比 `record_bytes` 有效部分），统计 `verify_calls/verify_slots/verify_bytes/verify_mismatches`，不一致立即 poison session、不静默跳过。CLI `--expert-cache-verify-limit N`（默认0关）对前 N 次 load 做限次诊断，对齐 30b 的"前几步/前两层"用法；`run.json` 的 `expert_cache_stats` 自动带上计数。工具 `tools/verify_expert_cache.py` 对 4 层各 8 槽做完整读回。

证据 `evidence/expert_cache_verify_v1.json`：**32 槽、53,477,376 B 读回、0 mismatch，PASS**。

## 2. NPU ACT/MUL（30b `ops->act`/`ops->elem_mul` 默认链类比）— 已做，实验路径

30b 默认走生成步 `ops->act`/`ops->elem_mul`，`ACT_CPU`/`MUL_CPU` 是注释掉的调试开关、`FAST_MoE` 生效；本工程默认仍是 CPU `silu(gate)*up`（`runtime/linear.py::_expert_products`）。本轮：

- Compiler `script/only_hbm/qwen36_moe_act.py` 生成 `output_moe_act/q36_moe_act_mul.h`（`activate(silu) -> mul(gate,act) -> mul(act,up)`，8192 通道 = 16 个 512 宽 item），bindings + manifest `q36-moe-act-v1`，export 到 `generated_moe_act/`。
- Demo `runtime/moe_act_io.inc`（每次上传/读取完整 8192 通道平面，避免残留通道串入）、`runtime/moe_act.py::MoeAct`、`--moe-npu-act` 开关（默认关，要求 FPGA native I/O 与 batch/device 后端）；`FPGALinear._expert_products` 在有 `self.act` 时走 NPU 图，否则原 CPU SiLU。
- 16 段 ACT 表近似 FP32 SiLU（与 30b `ops->act` 同类），**不宣称逐位精确**，沿用 `--moe-backend device` 的 1% relative-L2 门槛。

证据：`evidence/moe_act_ab_v1.json` 四层同板 A/B **PASS，最差 0.005165**；`runs/moe_act_long_v1` 长生成（64 token）**23 个 ID/EOS 与当前默认基线逐位一致、text 一致**，decode **1.705 TPS**、prefill **1.561 TPS**（默认基线 1.909/1.665）。本机 CPU 较强所以更慢，价值在低配板减少 host 算术；不设默认。

## 3. merge 图修正 + prefill 覆盖 + 末 token 收敛 — 已做

- Compiler `qwen36_moe_merge.py` 去掉 `activate(sigmoid)`：新图 `add(add(hidden,routed),mul(shared,scalar))` 三步，scalar 输入改为 **host FP32 精确 sigmoid 广播到 2048 通道**，消除 16 段 ACT 造成的末 token 漂移。`generated_moe_merge/` 与 `runtime/moe_merge.py`/`moe_merge_io.inc` 同步更新（不再上传 LUT）。
- `runtime/model.py::prefill` 的最终 residual 合并改为逐行 `self.merge.apply(...)`，`--moe-npu-merge` 现在覆盖 prefill 与 decode；默认仍 host 合并。
- 契约 `tests/test_alignment_wave13.py` 更新为新图（无 activate、3 步 elementwise、manifest 记 `scalar_sigmoid`）。

证据：`evidence/moe_merge_exact_v1.json` 单层 8 token A/B 最差 **0.000713**（原 0.004595，降到 FP16 舍入量级）；`runs/moe_merge_exact_long_v1` 长生成 **IDs/EOS/text 与当前默认基线完全一致**（wave13 的 `！`/`。` 末 token 差异已收敛），decode **1.602 TPS**、prefill **1.424 TPS**（逐行 merge 的 native 调用开销，默认关闭不受影响）。实验路径、不设默认。

## 4. 核实 30b routing 后决定 top8 设备化 — 核对结论：不做

只读核对 `MoE_Flow_Release/multi_block_gptq_261012_generate_time.cpp`：`g_routing_fn[slot](user, run_token)`（3830 行）确实是 **router MVM 生成步**，但 `routing_index`/`moe_routing_index` 是 host 从 `router_dma().transfer(c2h, ..., moegate_in)` 读回 logits 后计算并 `memcpy` 进全局数组（1382–1433 行），`HBM_softmax_MoEGate_test` 是 `tests/HBM_softmax_MoEGate_test.cpp` 的 testbench（248/1862 行），不是运行时设备 top8。**30b 的专家选择本身也在 host**，与本工程 CPU `top8(logits)` 一致；生成 top8 图没有对齐收益，本轮不做。

## 5. 跨 block 常驻数据流 / FAST_MoE — 核对结论：不做，单独评估

`FAST_MoE` 的 `single_token_fast = (run_token==1)` 与 `moe_down_acc_demap_fast`/`moe_down_write_old_layout_fast` 是 decode 时避免 host 读回、把 MoE 结果以 old-layout 写回 `moe_out_base`；`QGM_BIND_g_slot_moe_out`/`g_slot_resid_base`/`ELEMENTWISE2` 是 **48 slot 静态地址计划**。本工程是单图 runtime 绑定 + `hbm_layout` 地址计算，且 8GiB 窗口 / 16.89GiB 权重限制与 GDN 侧已评估的 AUX-like 项相同；导入静态 per-slot 计划会改主线且没有同板收益证据，按既有约束不做。若以后拿到 30b 式的 per-slot 生成头与地址计划再单独评估。

## 6. 回归与约束

`/tmp/vkn_wave17/SUMMARY.json`：`CHECKS_PASSED_FOR_REQUESTED_SCOPE`（新 `tests/test_moe_alignment_wave17.py` 4 项契约、`expert_cache_verify`/`moe_act_ab`/`moe_merge_ab` 板级步骤、原有全部主机/板级步骤与 2prompt 对话）。`tools/verify_full_c.py --skip-board` 主机回归也通过。所有新开关默认关闭、新路径 `RESEARCH_ONLY`/`production_promoted=false`；生成头主线仍是 `adr -> infer_type -> backend.build -> get_source`，无 LayerGraph/JSON 回调/手写 CSR 模型图。部署需带 `generated_moe_act/` 与新 runtime 源。共享锁有限等待、不 kill、不删锁，不 commit/push。
