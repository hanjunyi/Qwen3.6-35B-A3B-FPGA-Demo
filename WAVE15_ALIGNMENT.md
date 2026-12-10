<!-- Created by hanjunyi -->
# 第十五次开发：GDN 对齐剩余可移植项收口（新增未提交）

用户问"GDN 还有需要对齐优化的吗，有的话直接执行"。核对 `GDN_NPU_OFFLOAD_AUDIT.md` 2A 清单后，本轮把两条**不依赖 AUX、不动硬件时序/地址空间、纯 host 可验证**的剩余项做完；2A-1/2A-2 两轮实测确认受 dlavm layout 算子 / CSR-only 主线限制，不做伪实现。

## 1. 逐窗 K padding 正零审计（2A-4，对标工程5 8,928 窗）

原 `kn_zero_witness` 每次读 4096B 只做"全零/仅 lane0"布尔判定，没有逐窗计数。本轮：

- `runtime/native_io.inc` 的 `Q36NativeIO` 增 `kn_witness_windows` / `kn_witness_failed_windows`；`q36_kn_stats` 输出数组 6→8。
- `runtime/gdn_kn_io.inc::kn_zero_witness` 改为按 32B HBM 行逐窗检查（每个 4096B port 窗 =128 窗），累加检查窗数、失败窗数；语义不变（K-carrying port 只放行 lane0，其余全零）。
- `runtime/fpga.py::kn_stats()` 增 `witness_windows`/`witness_failed_windows` 两个键；`KN_REPORT.json` 自动带上。

板级证据：
- `tools/compare_gdn_kn.py --tokens 8 --witness` → `evidence/kn_window_audit_v1.json` PASS：8 步 hidden/state/launches 全逐位一致，`witness_windows=11264`、`witness_failed_windows=0`、`witness_failures=0`。
- `runs/wave15_kn_witness`（`--gdn-backend c-k-narrow --gdn-kn-witness`，8-token 对话）：`witness_windows=801792`、失败 0，40 层 `chronology_ok=True`；decode **1.259 TPS**、prefill **1.155 TPS**（witness 逐窗读回本身很慢，默认仍关闭 witness，不改变默认性能）。

工程5的 8,928 窗是固定 valid18/两输入样本；本工程 40 层 / 30 GDN 层规模不同，不宣称复现那个具体数字，只把"逐窗计数 + 逐窗失败计数"这一验收能力对齐。

## 2. 固定 chunk-prefill 的非 AUX 部分：GDN/KV 时序票据与代际（2A-3）

- `runtime/model.py`：`Decoder` 增 `ticket_generation`/`tickets`；`prefill` 每层记一张 `prefill_layer` 票据，`step_hidden` 每层记一张 `decode` 票据；`reset()` 递增代际并清票据。**纯记账，不改动任何算术、DMA 或调度**。
- `runtime/ticket_audit.py::audit_tickets`：按层核对票据 sequence 单调、generation 一致、`start+count == 下一条 start`（GDN/KV 时序未被专家分组破坏）、代际内 backend 不变；`Decoder.ticket_report()` 暴露摘要。
- `tools/verify_gdn_tickets.py`：CPU backend 纯 host 验收（prefill 8 token + 3 步 decode + reset 后第二轮），`/tmp/tickets_v1.json` PASS：generation 0/1、chronology_ok 均 True。
- `tools/generate.py`：`run.json` 增 `gdn_tickets`，`KN_REPORT.json` 增 `tickets`。`runs/wave15_kn_witness` 实测 320 张票据、40 层、40 prefill + 280 decode、`chronology_ok=True`。
- `tools/verify_gdn_kn.py` 增 `ticket_chronology` 步骤与 `tests/test_gdn_alignment_wave15.py`（4 项契约，含人为制造 chronology gap 能被检出）。

## 3. 2A-5 与默认状态

R73 独立启动的安全等价已由第13次提交的 `flush` 启动栅栏默认 + `tools/probe_start_fence.py` preflight + 多 prompt/ABBA 对话验收完成；`adaptive` done 位栅栏失败保留，`--start-guard-mode fixed` 是 100us 回退。本轮**没有**改启动栅栏、guard、MoE/attention 默认或任何计算路径。

## 4. 回归

`/tmp/vkn_wave15/SUMMARY.json`：`CHECKS_PASSED_FOR_REQUESTED_SCOPE`（新契约、ticket_chronology、8 步板级 exactness、burst/zero-padding/kv-gap/moe-merge/fa-cumulative/fa-slots/fa-offload/rope-format/2prompt 对话全 PASS）。不改 bitstream/驱动/系统配置，共享锁有限等待，不 kill 他人进程，旧工程/远端只读，不 commit/push。

## 5. 剩余（受硬限制，本轮明确不做）

- 2A-1 完全无 host 重排的 GDN 常驻执行链：需要可合成的 HBM layout/stride 算子，`adr.reshape`/`split` 在 `infer_type` 失败（见 WAVE14_ALIGNMENT.md 第3节）。
- 2A-2 累积 KV cache 逐位等价：5 条修复路径同板 `proven=false`，需 RTL 级权重端口语义或按位置静态展开地址计划（见 WAVE14_ALIGNMENT.md 第2节）。
- 2B 全部 AUX/PDI/QDMA 绑定项、常驻 Embedding/R40、整机零模型 DMA、13.733 TPS、VCS 级位级/>192 token 验收：既有约束明确不做。
