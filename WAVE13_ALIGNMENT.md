<!-- Created by hanjunyi -->
# 第十三次开发：flush 启动栅栏对齐、审计 3/4/5 项推进（新增未提交）

## 1. gdn-fast-start/flush 与工程5的一致性

只读核对本地拷贝的 `vhk158_text24_release_20261208/`、`vhk158_decode_last_hot_zero_20261208/`：

- 工程5是 **QDMA + AUX descriptor**：`aux_support_host.inc::batch()` 用 `write_csb(65/66/67)` 合写配置、`write_csb(73,1)` 独立启动、轮询 `read_csb(64)` 完成栅栏；`decode_board.cpp::poll()` 只在完成轮询里 `sleep_for(20us)`，`--adaptive` 可关掉该 sleep。**没有** XDMA 那种"每次 start 后固定 100us host 空等"，也没有名为 `flush` 的开关。
- 它的等价保护来自 QDMA 32-bit positioned `pwrite/pread` 事务排序、AUX 完成栅栏（R64/R129）和冻结 PDI/QDMA/ELF；不是软件层面的 readback。
- 因此本工程的 `--start-guard-mode flush`（写 start 后一次 MMIO 读回作 posted-write 栅栏，之后仍由生成图轮询 done）是"复现工程5零空等启动节奏"的**架构对齐候选**，不是照搬同名开关。

按用户要求把默认改为对齐：`fpga_hal.cpp` 的 `q36_start_guard_mode = 2`（flush），CLI `--start-guard-mode` 默认 `flush`，`--gdn-fast-start` 变为兼容说明；`--start-guard-mode fixed` 明确保留为 100us 回退，`--start-guard-us` 只在 fixed 模式生效。新增 `tools/probe_start_fence.py`（类似工程5 preflight 的启动栅栏 smoke）：200 次小 norm 图启动，验证 launch 计数、数值和 flush 比 fixed 每次启动更快。实测 `evidence/start_fence_flush_v1.json` PASS，flush 0.001049 vs fixed 0.001157 s/launch（小图 DMA 主导，长生成收益更大）。

同条件长生成（`QWEN3_LN_CPU_LAYERS=30`、86 槽、batch+groups、`--no-mtp`，介绍 prompt、max64）：

| 启动栅栏 | prefill tokens/s | decode tokens/s | ID/EOS/text |
|---|---|---|---|
| fixed/100us（改默认前） | 1.209 | 1.322 | 24 ID/EOS |
| flush（新默认） | 1.457 | 1.754 | 与上者逐位一致 |

**限制**：工程5的一致性有硬件级握手证明，我们没有 VCS/RTL 级证明；`adaptive` done 位栅栏已实测失败，历史 `stale R1=1` 事故仍是固定等待存在的理由。证据限单板、≤192 token；preflight 提供每次部署前的板级自检，`--start-guard-mode fixed` 是立即回退路径。

## 2. 审计第3项：无 host 重排的 GDN 常驻链

**核对结论**：推荐后端已经把最大的边界做成了设备内链——`c-full-stage` 用 `generated_gdn_fast/q36_gf_conv_silu`（conv4 + SiLU 单图，`runtime/gdn_stage.py::conv_silu` → `q36_gf_conv_silu_io`），`c-k-narrow` 用 `generated_gdn_kn/q36_kn_conv_silu`。两者都不再把 8192 通道 conv 结果 C2H 后重排再 H2C 给 ACT 图。

尝试再往前串一层：把 `q36_c_conv4` 输出直接绑给 `q36_c_activate::hbm0`（`gdn_resident_io.inc`/`gdn_resident.py`/`c-resident` 后端），与 `c-full-stage` 做 8 步同板 A/B。`evidence/gdn_resident_ab_v1.json` **FAIL**：hidden/state 非逐位、launches 不同；因为 staged 后端本来就是单图融合，拆成两张图反而增加启动与 DMA。该失败实验代码已撤回，证据保留。

剩余边界（conv_silu → l2norm、recurrent y → gated_norm、gates → control）都需要 `reshape`/`split` 或 stride 广播把 128 维 head 布局变成 512 宽 pad 行。当前 `backend.build` 主线对 HBM 张量的 `adr.reshape`/`adr.split` 在 `transform.infer_type` 直接报错（`TypeError: can only concatenate str (not "list") to str`），且 vendored dlavm 源码不能改。**结论：第3项在现有主线内已到硬件/编译器极限，不能以改名或伪链宣称"做完"**；要继续需要 RTL/编译器侧新 layout 算子或工程5的 AUX 地址计划证据。

## 3. 审计第4项：累积 KV cache bit-exactness

做了两条真实候选路径，均未通过，证据保留：

1. **旧图 host 补 cache 平面**：新增 `fa_io.inc::q36_fa_cache_preload`（诊断用、无 CLI 开关），`tools/probe_fa_cache_layout.py` 把已见 K/V 按 4 种手写布局 + 1 种从 `dlavm/driver/op/nn/ohbm/mvm.py` 推导的 `mvm_wt_stride`（`WT_HEAD_STRIDE=16384`、`WT_BYTES_PER_CHOUT=4096`、位置按 64/port 拆）预载到 4 个 cache storage。`evidence/fa_cache_layout_v1.json`/`v2.json`：step0 均 0.00244（FP16 正常），step1 最好 0.8417（不预载约 0.642），`proven=false`。
2. **新图 + 生成步调度**：Compiler `script/only_hbm/qwen36_fa_cumulative.py` 生成 `output_fa_cumulative/q36_fa_cumulative.h`（6 步：两个 QK MVM、add、causal softmax、两个 AV MVM；**无 kcache2hbm/vcache2hbm**），四个累积 cache 张量 `[2,token+last_token,128]` 作为图输入（MVM 权重），`last_token` 仍驱动因果 mask。Demo 有 `runtime/fa_cumulative.py`（`pack_cache_plane` 与 `CumulativeFullAttention`）、`runtime/fa_cumulative_io.inc`（32KiB/port 平面按 4096B 分块 DMA）、`tools/compare_fa_cumulative.py`。`evidence/fa_cumulative_layout_v1.json`：5 种 cache 布局 step0 就 0.94~1.03，`proven=false`；`evidence/fa_cumulative_v3.json` 记录最初的 DMA/地址修复后仍失败。

**根因判断**：XDMA MMIO/CSR-only 单图无法表达 30b 那种 `QGM_BIND_g_*[slot]` 的 per-position/per-slot 端口地址计划，cache 引擎的 port 高位与我们 `q36_upload_feature` 的 32 端口布局不等价。之前 `cache_stride/cache_high/slot_comp` 三轮 CSR 补丁也无效。此路径需要 30b/工程5 级别的板端地址计划证据或 host 侧 cache 地址高位映射的 RTL 语义，不能靠继续猜布局修好。**新图路径保留为 `RESEARCH_ONLY`、`production_promoted=false`，不改变默认、无 CLI 开关**；`tools/diagnose_fa_kv.py` 仍是唯一可复现的 gap 诊断，step1≈0.642 未变。

## 4. 审计第5项：MoE 侧 CPU 算术 NPU 化

已实现并通过同板验收（新增未提交、实验路径）：

- Compiler `script/only_hbm/qwen36_moe_merge.py` → `output_moe_merge/q36_moe_merge.h`（4 步：`elementwise add`、`activate(sigmoid)`、`elementwise mul`、`elementwise add`），manifest schema `q36-moe-merge-v1`，export 到 `generated_moe_merge/`。
- Demo `runtime/moe_merge.py`（`MoeMerge`，一次上传 128B sigmoid ACT 表）、`runtime/moe_merge_io.inc`（4×2048 特征上传 + 一次结果读回）；`runtime/model.py::layer` 用 `hidden + routed + shared*sigmoid(scalar)` 的生成图替代 host sigmoid/mul/add；CLI `--moe-npu-merge`（默认关闭）。
- `tools/compare_moe_merge.py`：`evidence/moe_merge_ab_v2.json` PASS，8 个真实 token 单层 hidden relative L2 0.0011~0.0046、routes 全等、worst 0.004595（FP16/16段ACT 量级）。
- 整网（新 flush 默认、其余条件同上）：`--moe-npu-merge` decode 1.498 / prefill 1.440 TPS，对照 1.754 / 1.457 TPS；文本 `你好！我是通义千问，由阿里云通义实验室独立研发的大语言模型，很高兴为你提供帮助。` vs 对照 `…帮助！`，**最后一个 token 不同**（ACT 近似 sigmoid 累积导致）。因此不设默认、不宣称提速；`RESEARCH_ONLY`。

MoE 侧其余项：`--moe-backend device` 已有 FP16 BN 路由 + 设备 Top8 累加（`tools/compare_moe_device.py` 1% 门槛微测），`--fused-experts` 已有 NPU SiLU 近似链；`silu(gate)*up` 与 top8/加权合并的精度验收仍未通过，不宣称完成。

## 5. 回归与约束

`/tmp/vkn_wave13/SUMMARY.json`：`CHECKS_PASSED_FOR_REQUESTED_SCOPE`，主机契约（含新 `tests/test_alignment_wave13.py`）、8 步板级 exactness、burst/zero-padding/zero-padding A/B、kv gap、moe_merge A/B、fa_cumulative 诊断、fa_offload A/B、rope 格式、2prompt×AB 对话全 PASS；`tools/verify_full_c.py --skip-board` 亦 PASS。部署需带 `generated_fa_cumulative/`、`generated_moe_merge/` 和新 runtime 源；`fpga_hal.cpp` 新增两处 include。旧工程/工程5包/远端只读、不导入 AUX/ELF/PDI、不改 bitstream/驱动/系统配置、共享锁有限等待、不 kill 他人进程、不 commit/push。
