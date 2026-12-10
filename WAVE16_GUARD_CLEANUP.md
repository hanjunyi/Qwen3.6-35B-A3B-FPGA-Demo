<!-- Created by hanjunyi -->
# 第十六次：删除 100us 固定启动等待，精简启动栅栏（新增未提交）

## 背景与取舍

第13次开发已把默认启动栅栏从 `fixed/100us` 改为 `flush`（写 start 后一次 MMIO 读回作 posted-write 栅栏），第14次核对确认与旧工程"每寄存器一次同步事务"的隐式栅栏等价。经多轮板级验证（8步 exactness、2prompt×ABBA 对话、128/192-token 长上下文、long generation、preflight 200 次启动），`fixed/100us` 与 `adaptive` 都只剩诊断/回退价值，默认路径完全不走它们。按用户要求精简删除。

**保留**：`q36_posted_write_flush`（三条启动路径 `CSB_Write`、`CSB_Write_Burst_16`、`CSB_Write_Burst_33` 各一次读回），这是防止 stale done 的关键同步语义；生成图仍轮询 done 到 1。
**删除**：固定 100us 空等、adaptive done 位栅栏、可配置 guard 模式开关、相关 CLI/API/报告字段和纯 guard 对照工具。

代价（明确记录）：今后若某块板卡出现握手时序问题，不再有 `--start-guard-mode fixed` 这个软件回退开关；需要临时回退时，只能在 `runtime/fpga_hal.cpp::q36_posted_write_flush` 里追加一次 `usleep`，或在部署前用 `tools/probe_start_fence.py` 自检。当前板卡多轮验证无问题，且没有 VCS/RTL 级握手证明，所以 preflight 自检保留为部署前检查。

## 删除清单

HAL `runtime/fpga_hal.cpp`：`q36_start_guard_us`、`q36_start_guard_mode`、`q36_set_start_guard_us`、`q36_set_start_guard_mode`、`q36_wait_done_clear`、三处 `mode==0/1/2` 分支与 `atomic_signal_fence` 空等循环；`q36_posted_write_flush` 精简为 `(HANDLE&, uint32_t start_reg)`。
Python API `runtime/fpga.py`：`set_start_guard_us`/`set_start_guard_mode`（两处重复定义）与 4 条 ctypes 声明。
CLI `tools/generate.py`：`--start-guard-us`、`--start-guard-mode`、`--gdn-fast-start`、相关校验/打印/`effective_mode`、`board.set_start_guard_*` 调用；`optimization` 用固定字段 `'start_fence':'posted_write_readback'` 取代 `start_guard_us`/`start_guard_mode`/`gdn_fast_start`。
工具：删除 `tools/compare_start_guard.py`、`tools/verify_generate_speed.py`（纯 guard 模式对照）；`tools/compare_gdn_dialogs.py` 去掉 `--guard`/`--guard-a/b`/`--mode-a/b` 及报告里的 guard 字段（ABBA/多prompt/长上下文功能保留）；`tools/verify_gdn_kn.py` 去掉 `--include-guard-diagnostics`/`--include-flush-diagnostics` 及两个 guard 对话步骤；`tools/probe_start_fence.py` 简化为单栅栏 preflight。
契约：`tests/test_gdn_zero_padding.py`、`test_gdn_kn.py`、`test_gdn_kn_pack.py`、`test_gdn_km.py`、`test_alignment_wave13.py` 改为防回归断言（HAL 有且仅有 3 处读回栅栏、无 `q36_start_guard_*`/`q36_wait_done_clear`，CLI 无 guard 开关、有 `start_fence` 字段）。

## 验收证据

- `evidence/fence_cleanup_v1.json`：200 次启动，launches=200、worst_relative_l2=0.006582，PASS。
- `runs/guard_cleanup_check`：8-token 对话 IDs `[109266,6115,103724,95974,96359,96617,96094,3709]`、text `你好！我是通义千问，` 与已提交基线逐位一致；decode **1.838 TPS**、prefill **1.679 TPS**（与 1.867 属同轮波动），`optimization.start_fence=posted_write_readback`、无任何 guard 字段。
- `/tmp/vkn_cleanup/SUMMARY.json` 全套板级回归 `CHECKS_PASSED_FOR_REQUESTED_SCOPE`（主机契约、ticket_chronology、8步 exactness、burst/zero-padding/kv-gap/moe-merge/fa-cumulative/fa-slots/fa-offload/rope-format/2prompt对话）；`/tmp/vfc_cleanup/SUMMARY.json` 主机回归 PASS。
- 历史波次文档（README/PROGRESS/run.txt 的第四~第十一波叙述、GDN_REMAINING_ALIGNMENT_EVALUATION.md、WAVE13/14/15_ALIGNMENT.md）保留为历史记录，其中的 `--start-guard-*`、`--gdn-fast-start`、`compare_start_guard.py` 等命令**现已失效**，以本文件和 README 顶部"当前启动栅栏"说明为准。

不 commit/push；旧工程/远端只读；不改 bitstream/驱动/系统配置；共享锁有限等待。
