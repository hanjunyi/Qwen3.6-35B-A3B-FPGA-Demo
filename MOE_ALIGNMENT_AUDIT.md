<!-- Created by hanjunyi -->
# MoE 与 qwen3-30b-a3b 工程对齐状态核对

日期：2026-12-10。范围：本机 `Qwen3.6-35B-A3B-FPGA-Demo` 的 MoE 路径 vs `MoE_Flow_Release/multi_block_gptq_261012_generate_time.cpp`、`qwen3_expert_cache.h`、`qwen3_expert_store.h`，并对照 `MOE_OPTIMIZATIONS.md`、`MOE_SPEEDUP_LOG.md`、`MOE_REMAINING_ALIGNMENT.md`、`WAVE13/14/15/16` 的记录。本轮**只做只读核对与清单化，不改代码、不提交/推送**；按用户要求不引入工程4/工程5（无 MoE 架构）信息。

## 1. 已对齐（有实现与证据）

| 30b 能力 | 本机状态 | 位置/证据 |
|---|---|---|
| 专家缓存 + 策略 Lru/Lfu/WindowLfu/DecayLfu，8..128 槽，pin Top8、低频 miss bypass、tag 成功后提交 | **已对齐并扩展** | `runtime/expert_policy.py`/`expert_cache.py`；默认 decay_lfu/24 槽，最大86；shared expert 常驻且不占 routed 配额（30b 无 shared，本机新增） |
| 全局 8 staging 槽、连续目标槽按 port 整块上传、DMA/读缓冲复用 | **已做** | `MOE_OPTIMIZATIONS.md` Implemented 3/4；`hbm_layout` |
| indexed per-layer SSD pack、preadv 直写对齐 buffer、连续专家 ID 合并、40 fd 懒开复用 | **已做** | `runtime/expert_store.py`、`tools/pack_expert_store.py`；`qwen3_expert_store.h` 同构 |
| 跨专家 prefill 任务合并（`run_grouped_prefill` / `jobs[128]`），保留 cache 寿命与 `(token,rank)` 索引 | **已做** | `--moe-prefill-groups`、`runtime/linear.py::prefill_expert_groups`、`runtime/expert_cache.py::prefill`；`MOE_REMAINING_ALIGNMENT.md` 两 prompt/prefill 提速证据 |
| gate/up/down 批量特征 DMA（一次上传、128 feature DMA/层） | **已做** | `--moe-backend batch`、`runtime/moe_batch_io.inc`；`MOE_SPEEDUP_LOG.md` 两个 prompt 逐位一致 |
| down 投影 BN 路由权重表 + rank 顺序设备累加 + FP16 双 buffer pingpong | **实验路径已做** | `--moe-backend device`、`runtime/moe_bn.py`、`generated_moe/`；1% 微测通过，无速度优势、不默认 |
| 最终 residual + shared scalar gate 合并的 NPU 图 | **实验路径已做（仅 decode）** | `--moe-npu-merge`、`runtime/moe_merge.py`、`generated_moe_merge/`；`tools/compare_moe_merge.py` 单层 hidden 最差 0.004595，长生成末 token 与基线不同 |
| `QWEN3_LN_CPU_LAYERS` 类 LN 精度开关 | **已做（本机扩展）** | `runtime/ln.py`，验证过配置30 |
| 逐专家事件/统计、hit/miss/eviction/bypass、read/upload 字节、相位速度三位小数 | **已做** | `run.json`、`expert_cache.json`、`PERFORMANCE.txt` |

## 2. 仍未做 / 只做了一部分（按可移植性与收益排序）

1. ~~**NPU ACT/MUL**~~ **已做（实验路径）**：`script/only_hbm/qwen36_moe_act.py` 生成 `activate+mul+mul` 真图，`--moe-npu-act`（默认关）；同板四层 A/B 最差 0.005165 <1%，长生成 ID/text 与基线一致。见 WAVE17_MOE_ALIGNMENT.md 第2节。不宣称逐位精确（16 段 ACT 表）。
2. ~~**`--moe-npu-merge` 只覆盖 decode**~~ **已做**：merge 图去掉近似 sigmoid、改 host FP32 精确广播，prefill 侧也用 `merge.apply`；单层 A/B 最差 0.000713，长生成末 token 差异收敛、ID/text 与基线一致。见 WAVE17_MOE_ALIGNMENT.md 第3节。
3. ~~**Router/top8 设备化**~~ **核对后决定不做**：30b `g_routing_fn[slot]` 是 router MVM 生成步，但 `routing_index` 由 host 从 `router_dma().transfer(c2h,...)` 读回 logits 后计算，`HBM_softmax_MoEGate_test` 是 testbench；30b 的专家选择也在 host，与本工程 CPU `top8` 一致。见 WAVE17_MOE_ALIGNMENT.md 第4节。
4. **跨 block 无 host 中间值的常驻 HBM 数据流**：30b 用 `QGM_BIND_g_slot_moe_out`/`g_slot_resid_base`/`g_mul_out`、`ELEMENTWISE2`、`HBM_RW_CPU_REV` 让 LN1 输入与 MoE 结果留在 HBM，下一 block 原址读取；本机每层仍有 host norm/GDN/residual 边界，`--moe-npu-merge` 只覆盖单个 residual/sigmoid，下一层 LN 输入仍 host 读回→上传。属 30b per-slot 静态地址计划范畴，与 GDN 侧已评估的 AUX-like 限制重叠，改动大。
5. **FAST_MoE 快路径**：`moe_down_acc_demap_fast` / `moe_down_write_old_layout_fast` / `single_token_fast` 合并 demap 与 old-layout 写回；本机架构是 host FP32 rank 累加，没有对应快路径，也未评估等价收益。
6. ~~**逐槽缓存一致性校验**~~ **已做**：`ExpertCache.verify` + `--expert-cache-verify-limit` + `tools/verify_expert_cache.py`；32 槽 53MB 0 mismatch。见 WAVE17_MOE_ALIGNMENT.md 第1节。
7. **per-slot 生成 MoE 步函数**：30b `g_moe_ops[48]`/`qgm_cache_ops[slot]`/`qgm_prefill_ops[slot]` 每 slot 一份静态生成头；本机用一张 native 图 + runtime 参数绑定 + `hbm_layout` 计算地址。功能等价（groups 已做），静态地址计划按既有约束不移植。

## 3. 不是"对齐缺口"，而是本机提速瓶颈（30b 也没有对应证据）

- 异步/预测性专家预取、O_DIRECT、跨层 HBM 连续数据流：`MOE_REMAINING_ALIGNMENT.md` 明确"旧代码不是这些功能的证据"，不计入 30b 对齐清单。
- 但实测 `moe_total_s`≈19.6s / 32.3s wall、专家上传约 5.5GB/请求、~3500 次 miss 是本机 decode 的主要开销；`--expert-slots 86`（本机上限，30b 为24）已把命中尽量拉满。若目标从"对齐"转为"再提速"，方向应是减少流式加载而非继续搬 30b 的 CSR 细节。
- 未解决的精度门槛：原 CPU-vs-FPGA 四层第二 token layer3 约 13% relative L2 与一个 route expert 差异；优化保持同板语义，不修硬件量化误差。长上下文/广泛模型质量未验收。

### 第4/5项核对结论

跨 block 常驻 HBM 数据流（`g_slot_moe_out`/`g_slot_resid_base`/`ELEMENTWISE2`）与 `FAST_MoE`（`single_token_fast`/`moe_down_acc_demap_fast`/`moe_down_write_old_layout_fast`）依赖 48 slot 静态地址计划与 old-layout 写回；本工程是单图 runtime 绑定 + `hbm_layout`，且 8GiB 窗口/16.89GiB 权重限制与 GDN 侧 AUX-like 项相同，无同板收益证据，按既有约束不做、需要时单独评估。详见 WAVE17_MOE_ALIGNMENT.md 第5节。

## 4. 建议顺序（历史记录；第1/2/3/6项已在第十七次完成）

1. 补 `QWEN3_EXPERT_CACHE_VERIFY` 类逐槽校验（低风险、纯 host/板级）。
2. 生成 NPU ACT/MUL 精确图并做同板 A/B，替代 CPU `silu(gate)*up`；同时把 `--fused-experts` 明确保留为近似诊断。
3. 把 `--moe-npu-merge` 扩到 prefill 并收敛末 token 差异，再考虑默认。
4. 核实 30b routing 生成步后决定 router/top8 设备化是否值得。
5. 跨 block 常驻数据流/FAST_MoE/per-slot 静态地址计划：改动大且与 AUX-like 限制重叠，单独评估再决定。

## 5. 不变约束

旧四工程、`qwen3-8b.py`、远端服务器代码只读；不导入冻结 AUX/ELF/PDI，不改 bitstream/驱动/系统配置；共享锁有限等待、不 kill 他人进程；新增文件头注明 Created by hanjunyi；本核对不 commit/push。
