<!-- Created by hanjunyi -->
# 第十四次开发：拷入 30b/工程5 地址计划证据后对第3、4项的推进（新增未提交）

用户授权"从其他工程拷贝代码"以完成审计第3、4项。本轮只做只读核对与向两个新工程拷贝/移植可复用的架构证据，旧四工程、工程5包、远端服务器均未修改。

## 1. 从相关工程拿到的证据

- 30b `MoE_Flow_Release/rw_cmd/qwen3-30b/qwen3_cache_support.h`：`QGM_BIND_g_*[48]` 每 slot 地址计划；`hbm_cache0..3` 步长0x10000（4 KV heads），`runtime6→runtime7` 步长0x1000000；`multi_block_gptq_261012_generate_time.cpp` 的 `g_s_*[NUM_SLOTS]` 每 slot 生成步函数数组、`kvcache2hbm_step_8/_60/...`、`mvm_f16xf16_step_9`、`softmax_step_10`。
- 30b 生成头 `qwen3_block_ohbm_test_1008_1529_old_1029.h`：`kvcache2hbm_step_8` CSR（135=16384、136=4096、137=128、141=last_token、143=260、145=64）与 `mvm_f16xf16_step_9`（12=2048、18=224577即FP20(1/sqrt128)、19/20=65792）、`softmax_step_10` 与本项目 `q36_fa_full` 逐项一致（除 reg18 因 head_dim256 用 FP20(1/16)=221184、reg138 heads=16、reg140 KV heads=2）。
- 本工程 vendored dlavm：`dlavm/op/nn/_nn.py::Kvcache2hbmRel` 给输出张量设 `strides=[WT_HEAD_STRIDE=16384, WT_LINE_STRIDE=4096, 4096]`；`dlavm/driver/op/nn/ohbm/{mvm,norm,elementwise,rope}.py` 检查 `hasattr(data,"strides")` 覆盖默认 stride。`Norm_v0807` 支持 `logical_channels`；`adr.reshape`/`adr.split` 在 `transform.infer_type` 对 HBM 张量直接失败。
- 工程5 `aux_support_host.inc` / `decode_board.cpp`：QDMA+AUX 完成栅栏与 288 个 R139 descriptor；不含本工程可用的 cache 端口映射。

## 2. 第4项：把"地址计划未知"变成"已实测"

新增只读诊断（共享锁有限等待、不改默认）：`q36_fa_cache_preload`、`q36_fa_cache_dump`、`q36_fa_cache_dump_plane`；工具 `tools/probe_fa_cache_layout.py`、`probe_fa_cache_dump.py`、`probe_fa_cache_mapping.py`、`probe_fa_cache_mapping2.py`、`diagnose_fa_steps.py`、`compare_fa_batch.py`、`compare_fa_slots.py`。

**板上实测的 cache 引擎布局**（此前缺的关键证据）：`q36_upload_feature` 通道序 `ch=g*512+p*16+lane` 下，
`g=(h*4+d//32)*128+((d//16)&1)+2*(t//32)`、`p=t%32`、`lane=d%16`；与 dlavm `kvcache.py` 的 head stride16384/line stride4096、30b cache slot stride 及本工程0x8000 stride 一致，且在 2×2048×128=524288 通道上是双射。证据 `evidence/fa_cache_mapping2_v2.json` 与 `runtime/fa_cumulative.py::pack_cache_plane('cache_engine_stride2')`。

**已尝试且失败的修复路径（证据均保留，未设默认）**：
1. 旧图 `q36_fa_full` + host 补 cache 平面：6 种布局（含实测布局）step1 最好0.6685，基线0.642 → `evidence/fa_cache_layout_v3.json`。
2. 新 `q36_fa_cumulative` 图（6步、无 kcache 步骤、host 管理累积 cache 权重）：实测布局 step0=0.00246（FP16 exact）但 step1=0.737，`proven=false` → `evidence/fa_cumulative_engine_v2.json`。原因：普通 `var_hbm` 输入不携带 `Kvcache2hbmRel` 的 `strides`，MVM 权重步长用默认2048 而非4096；给输入 Var 设 strides 经 `infer_type` 后不生效（已实测生成 CSR 不变）。
3. 30b 式 **per-slot 生成图**：Compiler `script/only_hbm/qwen36_fa_slots.py` 生成 10 份 `q36_fa_slotNN.h` + `bindings_fa_slots.h`（每 slot 独立 namespace、静态 cache 地址计划、cache_size=2048、symbolic token/last_token），Demo `q36_fa_slot_io` 诊断入口 + `tools/compare_fa_slots.py`。曾临时把生产桥切到 slot 图，`evidence/fa_slots_gap_v1.json` step1=0.700；独立诊断 `evidence/fa_slots_v2.json` step1=0.742、`proven=false`。**生产桥已恢复为已验证的 `q36_fa_full_bind`**，slot 图仅作显式诊断。
4. 生成步调度 batch 重算（`token=N,last_token=0`、每步重写全部 K/V）：`runtime/fa_batch.py` + `q36_fa_batch_io` + `tools/compare_fa_batch.py`，`evidence/fa_batch_v1.json` step1=1.028 FAIL。该路径未接 CLI。
5. 分步定位 `evidence/fa_steps_v2.json`：step2(QK) 起就偏离，说明是图内 `token/last_token` 组合的降层数值语义，不是 host 布局或地址绑定。

**结论**：30b 的 per-slot 地址计划在本 bitstream 的 XDMA+CSR-only 单图主线上不能复现累积 cache bit-exactness；step1≈0.642 的 gap 仍在，`QWEN3_LN_CPU_LAYERS=30` 精度兜底、`--attention-backend cpu` 回退保持不变。第4项未完成。

## 3. 第3项：dlavm layout 算子限制

`c-full-stage`/`c-k-narrow` 的 conv4+SiLU 已是单图融合。剩余边界（conv_silu→l2norm、recurrent y→gated_norm、gates→control）需要把 8192 通道里 32×128 的 head 布局变成 `[1,32,512]` 零 pad 行。核对 vendored dlavm 后确认：`adr.reshape`/`adr.split` 对 HBM 张量在 `transform.infer_type` 报 `TypeError`；`strides` 只在关系内部生成并用于 CSR stride 覆盖，`Norm_v0807` 虽支持输入 strides 但无法把 4096 个有效值映射成 32×512 物理行而不经过 host 重排。30b/工程5 也没有可移植的等价 layout 算子（30b 靠每 slot 静态生成图，工程5 靠冻结 AUX descriptor）。第3项未完成。

## 4. 本轮交付与回归

新增 Compiler：`qwen36_fa_slots.py`、`output_fa_slots/`（10 张真图 + bindings + manifest，schema `q36-fa-slots-v1`）；`export_demo.py` 导出 `generated_fa_slots/`。Demo 新增 `runtime/fa_batch.py`、`fa_io.inc` 的 5 个诊断入口、`fa_cumulative_io.inc` 的 plane dump、`runtime/fa_cumulative.py` 的实测布局；`tests/test_alignment_wave13.py` 增 1 项契约；`tools/verify_gdn_kn.py` 增 `fa_slots_diagnostic` 板级步骤。

`/tmp/vkn_wave14/SUMMARY.json`：`CHECKS_PASSED_FOR_REQUESTED_SCOPE`（主机契约、8步板级 exactness、burst/zero-padding/kv-gap/moe-merge/fa-cumulative/fa-slots/fa-offload/rope-format/2prompt对话全 PASS）。短对话基线复核 `runs/wave14_baseline_check`：8 ID 与已提交基线逐位一致。所有新路径均 `RESEARCH_ONLY`、`production_promoted=false`、无 CLI 默认改动；旧工程/远端只读、不改 bitstream/驱动/系统配置、不 kill 他人进程、未 commit/push。

## 5. 要真正完成 3/4 项还需要什么

- 第4项：bitstream/RTL 侧 `kvcache2hbm` 与 `mvm_f16xf16` 在 `heads=[16,2]` + 符号 `last_token` 组合下的权重端口/步长语义，或允许生成"每位置一条静态地址计划"的图（类似 30b 的 48 slot 但按 token 展开）；现有 CSR-only 主线无此能力。
- 第3项：dlavm 侧新增可合成的 HBM layout/stride 算子（不在本轮允许改动 vendored 源码的范围），或 host 侧把重排变成一次 native 格式准备（可减 Python 边界但不能消除 C2H/H2C）。
