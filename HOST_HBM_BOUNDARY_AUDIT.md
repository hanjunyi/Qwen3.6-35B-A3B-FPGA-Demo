<!-- Created by hanjunyi -->
# 全链路「读回 host → CPU 处理 → 再上传 HBM」边界盘点

日期：2026-12-11。用户要求把这类边界全部按第22次"30b 式生成头内连续 CSR"方式优化掉。本文件逐条盘点**默认执行路径**（`--no-mtp`，`gdn_backend=numpy`，`attention_backend=device`，`moe_backend=batch --moe-prefill-groups`，`--expert-slots 86`，`QWEN3_LN_CPU_LAYERS=30`，`--moe-resident-chain` 默认开），给出状态、可行性、证据与下一阶段优先级；不伪装成"全部做完"。

盘点方法：`grep` 全部 `q36_receive_feature/q36_moe_receive_rows/q36_upload_feature/q36_moe_upload_rows/read_ports` 调用点，按 `runtime/model.py::layer/prefill`、`runtime/linear.py`、`runtime/fa.py`、`runtime/mtp.py`、`runtime/speculative.py` 的调用链归位。

## 0. 结论摘要

- **已优化掉**：decode 的 MoE 专家链（第22次，7-step 融合头 + 一次 native 入口，IDs/text 一致、decode +5.9%、dma_calls -4.3%）。
- **本轮尝试并实测否决**：prefill 多 token 专家批走同一融合链 —— 启动数暴增导致更慢，保留 `--moe-resident-prefill`（默认关）作为诊断。
- **#5 已实现但验收不通过**：本轮按用户授权做了 FA gate→o_proj 的 30b 式连续链，逐段隔离都正确但整链与 host 路径差约 12%、整网 IDs/text 分叉、DMA +29%，保留 `--fa-resident` 默认关闭的诊断开关，详细证据见 `WAVE23_FA_RESIDENT.md`。
- **其余边界**：要么需要新的生成图 + 接口改动（LN→投影、MTP 层），要么属于 CPU 决策/跨 token 状态（GDN、路由 top8、投机校验、残差 FP32 累加），不能"直接改"而不改变数值或触发历史失败路径。全部列在下面，附理由与证据。

## 1. 逐条清单

| # | 边界（读回 → CPU → 上传） | 代码位置 | 状态 | 可行性/理由 |
|---|---|---|---|---|
| 1 | decode MoE 专家链：gate/up 输出读回 pairs → CPU `silu(gate)*up`/`_scaled` → 上传 products → down | 原 `runtime/linear.py::_expert_products` + `runtime/moe_batch_io.inc` | **已优化**（第22次）：`q36_moe_resident.h` 7 steps、中间留 `MOE_RES_SCRATCH`，一次入口上传输入 + 一次读回结果；二进制缩放用精确 2 次幂 BN gain/scale 平面在设备内等价实现，ACT 用 optimal 表保输出一致 | 已完成，见 `WAVE22_RESIDENT_CHAIN.md` |
| 2 | prefill 多 token 同专家：`q36_moe_gate_up_batch` 读回 pairs → CPU `_expert_products` → `moe_down_batch` 上传 products | `runtime/moe_batch_io.inc:49-79`、`runtime/linear.py::_expert_products` | **本轮做了扩展并实测否决**：`q36_moe_resident_io` 放宽到 count≤128、`common_input=0`，`MoeResident` 逐行 BN/scale 平面；实测 dma_calls 631833→627993 但 dma_s 17.912→18.485、prefill 1.729→1.678、decode 2.041→1.946（启动数 = count×7，count 可到128 → 896 starts/批，超过省下的两次搬运）。保留 `--moe-resident-prefill`（**默认关**） | 结构上已可融合，但当前 bitstream 每 step 一次 start/done 握手，宽批量下不划算。若要推广需 RTL 允许一次 start 多 step 或减少 step 数 |
| 3 | NPU LN 输出读回 → 作为投影输入上传 | `runtime/ln_io.inc::q36_ln_apply`（`q36_receive_feature(LN_OUTPUT)`）→ `runtime/native_io.inc::q36_graph_io` / `optimized_io.inc` 上传 | **未做**：可生成 `nn.rms_norm → 4/3× nn.mvm_f16xi4` 一张融合图，LN 输出留 runtime 直接当 MVM 输入地址 | 可行但收益小：仅 `QWEN3_LN_CPU_LAYERS=30` 时的 9 层 + OutLayer，约 9×23 token×64 calls ≈13k/660k=2% DMA。需新生成图 + 改 `Decoder._ln`/`FPGALinear.group` 接口。下一阶段低优先 |
| 4 | 投影输出读回 → CPU GDN mixer（方案A FP32）→ `out_proj` 上传 | `runtime/model.py::layer`：`q36_gdn_projection` 结果 → `self.mixers[layer].step()` → `linear(...out_proj)` | **明确不做**：要消掉必须把 GDN 上设备（C-family 后端），历史验证 CPU 严格精度门 FAIL（hidden≈4.96%、state≈2.72% vs 0.1%），且 C 整网比 A 慢（历史 decode 0.306 vs 0.655 TPS）；用户已接受方案 A 的 CPU FP32 GDN 精度边界。不是"少搬运"能等价替换的 | 需新 bitstream/状态精度能力，风险高于收益；见 `C_DEVELOPMENT_LOG.md`、`GDN_REMAINING_ALIGNMENT_EVALUATION.md` 第十一波 |
| 5 | FA：`q36_fa_io` 读回 o0/o1 → CPU Q/K norm、partial_rope、sigmoid gate、concat → `o_proj` 上传 → `q36_graph_io` 读回 attention | `runtime/fa_io.inc:34-35`、`runtime/fa.py::DeviceFullAttention.step`、`runtime/model.py::layer` 的 `o_proj` | **已实现、验收不通过**：`generated_fa_gate` 3-step + 一次 native 入口串 `q36_fa_full`(10 step) + gate/scale EW + o_proj MVM，`--fa-resident` 默认关；逐段隔离正确但整链 vs host 约 12% 偏差、IDs/text 分叉、dma_calls +29% | 失败证据与隔离链见 `WAVE23_FA_RESIDENT.md`；需 RTL/VCS 级跨图 stride 对拍或新的 layout 算子，属独立大改 |
| 6 | 残差/加权和/共享 gate：`hidden+attention`、`routed += outputs[rank]*weight`、`sigmoid(scalar)`、`hidden+routed+shared*sigmoid(scalar)` | `runtime/model.py::layer/prefill` | **未做（数值风险）**：`--moe-npu-merge` 图已把最后一项设备化（实验，默认关；早期 16 段 ACT 近似 sigmoid 造成末 token 漂移，改 host 精确 sigmoid 广播才收敛）；`--moe-backend device` 用设备 FP16 累加替代 FP32 加权和，微测 0.106%~0.278% 误差 | 这些是 FP32 精确累加边界，改成设备 FP16 会累积误差并改变 greedy 输出；需要独立精度验收，不擅改 |
| 7 | LM head / argmax：上传 normalized → LM head 图 → 读回 token/argmax | `runtime/optimized_io.inc::q36_lm_native`、`runtime/fpga.py::lm_head` | **不可省**：读回的是标量 token（或 argmax/少量 logits），EOS 判断与输出必须回 host 决策；不是大数据搬运 | 结构性必需 |
| 8 | MTP 层：`MTPPredictor._step` 内 norm/FC/attention/MoE 激活/路由多次 host 边界 | `runtime/mtp.py`、`runtime/mtp_io.inc` | **未做**：MTP 默认开启，需把 MTP 层整条执行链生成图化（多行 LN/head 已有 `q36_mtp_head_rows` 等局部图） | 独立大改，需新生成图 + 状态/回退语义；下一阶段 |
| 9 | 投机解码校验/回退：`SpeculativeDecoder` 读 hidden、checkpoint/restore | `runtime/speculative.py`、`runtime/state_checkpoint.py` | **不可省**：greedy 校验、首拒绝停止、GDN/KV 回退是控制流决策，必须 host | 结构性必需 |
| 10 | C-family / staged GDN 后端与诊断入口的读回 | `runtime/c_numeric_api.inc`、`gdn_kn_io.inc`、`gdn_stage_io.inc`、`fa_cumulative_io.inc`、`fa_offload_io.inc`、`moe_act_io.inc` 等 | 非默认路径（实验/诊断后端或开关默认关），不属本次默认基线；各自已有局部连续图链 | 不计入 |

## 2. 本轮实际改动与证据

- `runtime/moe_resident_io.inc`：count 上限 9→128，支持 `common_input=0` 的 prefill 多行输入/输出；仍是一次上传 + count 次 7-step `model_run` + 一次读回。
- `runtime/moe_resident.py`：`MoeResident(provider,prefill_enabled=False)`；`apply` 支持逐行 `_scaled` 与逐 item BN/scale 平面（count×352 B/port 一次上传）；`not common_input and not prefill_enabled` 时返回 None 交回原精确 batch 路径。
- `runtime/linear.py` / `tools/generate.py`：`resident_prefill` 参数与 `--moe-resident-prefill`（默认关），`run.json.optimization.moe_resident_prefill` 记账。
- 证据：`runs/moe_resident_prefill_v1`（prefill 链开）vs `/tmp/moe_resident_ab_v1/resident`（decode-only 链）：dma_s 18.485 vs 17.912、decode 1.946 vs 2.041、prefill 1.678 vs 1.729；默认关闭后 `runs/moe_resident_default_check` 恢复 dma_calls 631833（与第22次一致），IDs/text 与基线一致。
- 全套回归 `/tmp/vkn_wave22/SUMMARY.json` PASS；本轮新增契约后复跑见回答。

## 3. 下一阶段优先级（按收益/风险）

1. **#5 收敛数值**：先做 RTL/VCS 级 4096 通道跨图 stride 对拍（已实现链保留作诊断），IDs/text 逐位一致后再谈推广。
2. **#3 LN→投影融合**（收益约 2% DMA，改动小，可先做试点）。
3. **#8 MTP 层整链图化**（默认 MTP 开启，影响面大）。
4. #2 若要推广需 RTL 支持"一次 start 多 step"或减少每 item step 数；#4/#6 需精度能力/独立验收；#7/#9 结构性必需，不做。

旧工程/工程6/Quant/远端只读，不改 bitstream/驱动/系统配置，共享锁有限等待、不 kill 他人进程；不 commit/push。

## Wave 29 更新：router 图特征 → 专家链的重复上传已消除

新识别的边界：`q36_graph_io` 为 router MVM 上传 `_scaled(normalized)` 到
`runtime0`（`qwen36_linear_2048_256` 的输入符号）后，紧接着的 7 步常驻专家链
又把同一份 FP16 行上传一次。Compiler 从标准 backend.build manifest 导出地址宏，
Demo 把链输入绑到该地址并跳过上传，三层校验（manifest/头/HAL）保证不静默复用。
decode +4.6%、IDs/text 逐位一致、dma_calls -28160；详见 `WAVE29_FEATURE_REUSE.md`。
#1（decode 专家链）内部边界进一步收敛；#3、#5、#6 的结论不变。
