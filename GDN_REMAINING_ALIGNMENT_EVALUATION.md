<!-- Created by hanjunyi -->
# 工程5 GDN剩余优化点：MoE/地址空间评估与本轮实现

日期：2026-12-09。基线：用户已提交 `fc5e1ed9 GDN优化同步第三波`（Compiler `afc73c8`）。本轮改动均**未提交**；默认方案A/MTP/`c-k-narrow`行为不变，未重烧bitstream、未改系统配置或共享锁规则。

## 结论先行

工程5 `vhk158_text24_release_20261208` 是 **Qwen3.5-2B dense + QDMA + 冻结PDI/ELF/AUX** 的整网联合常驻链；当前项目是 **Qwen3.6-35B-A3B MoE + XDMA + 8GiB窗口 + dlavm backend.build图**。它的 AUX/联合冷载/零模型DMA 链**不是必须做、也不应直接搬**：

| 约束 | 工程5 | 当前 Qwen3.6 |
|---|---|---|
| 模型 | dense 2B，24层/18层GDN/16head有效64dim | MoE 35B-A3B，40层/30层GDN/32head128dim，256 routed experts×40层+shared |
| 主机接口/地址 | QDMA `/dev/qdma01000-MM-0`，`port_stride=1<<30`（32GiB窗口） | XDMA `/dev/xdma0_h2c_0|c2h_0|user`，`PORT_STRIDE=1<<28`（8GiB窗口，每口256MiB） |
| 冷载资产 | 约7.21GB封存，一次联合冷载后权重/固定表/Embedding全常驻 | 量化权重合计 **16.89GiB**（routed experts 15.94GiB + non-routed 0.96GiB），是整窗的2.1倍 |
| 常驻Embedding表 | 每口 `0x1d000000–0x1ee50000`（局部464MiB起），248320×FP16行、每行128B；每口30.3MiB | 每口局部地址上限 `0x10000000`（256MiB），现有占用顶端250.3MiB，仅剩约5.7MiB/口 |
| 执行编排 | 冻结四端口AUX计划、331组/10,582启动、R65–R67合写、R73独立启动、R139位级补丁、R64/R129/R40 | 生成头 `model_run` 逐图CSR、每次start固定100us guard，无AUX组/descriptor概念 |

因此工程5的「一次联合冷载 → 全网零模型DMA → valid18/T64 AUX组计划 → R40常驻Embedding行」这条链在当前板卡/模型上**物理上不成立**：总权重16.89GiB > 8GiB窗口，常驻Embedding表所需局部地址本身已超出256MiB/port。MoE 必须继续流式加载 routed experts（decay-LFU/86槽 + SSD preadv），这决定了"整机零模型DMA"不是可对齐目标。AUX descriptor 相关项按用户要求评估后**不做**，只做可移植的等价优化。

## 逐项评估与决定

| 剩余点 | 评估 | 本轮动作 |
|---|---|---|
| 1. R139 descriptor `32→1` 位级 | 工程5用 `kn_aux_plan.py` 改288条冻结AUX描述符；本机无AUX/PDI/ELF，且模型维度/端口跨度不同（`8→1` host搬运已对齐） | **不做**，保留已验证的`c-k-narrow`架构类比；`bit_exact_engineering5_port=false`不变 |
| 2. 联合冷载/整机零模型DMA | 16.89GiB权重 > 8GiB窗口；QDMA vs XDMA；固定资产重定位/板内EW清零90平面属于冻结PDI链 | **不做**，文档说明；`zero_model_dma_claim=false`不变 |
| 3. 常驻Embedding + R40行址 | 需要30.3MiB/口，局部地址 `0x1d000000` 超窗；仅剩5.7MiB/口，挤占会砍掉约15个专家槽/层并改变MoE热点，收益不可控 | **不做**，保留host查表+硬件argmax |
| 4. 固定T64 chunk-prefill / P4 case_trp | 工程5 prefill整图30,768命令/1,962AUX组为dense冻结计划；当前MoE已有`--prefill-chunk 32`+`--moe-backend batch --moe-prefill-groups`跨专家合并，语义不同 | **不做AUX计划**；已有分组prefill保留 |
| 5. AUX组调度/完成同步 | 无R65–R67/R73/R64/R129；当前每次start固定100us guard是主导host开销（长生成425,503 launches） | **做诊断与量化**：`--start-guard-us` + `tools/compare_start_guard.py`；新增`--start-guard-mode adaptive`安全替代试验（结果见下）；默认仍100us |
| 6. A/B N32 冷padding+首消费者窄读 | 工程5正式验收(+0.44%)的可移植模式：padding端口复用、只写有效端口 | **已实现**：会话级 zero window + 端口窄写/窄读 + 冷witness + 失效检测；见下 |
| 7. 验收/回滚体系 | 工程5 ABBA/VCS/Greedy20属固定PDI/ELF链；本机可保留同板逐位/长生成/多工具回归 | **补强**：新增同板A/B工具、host契约测试、`zero_padding`与`csr_burst`记账 |

工程5自己也收口、因此不算欠账：Prediction VC2HBM多head合批(+3.86% Span)、K+Delta紧凑步长(省0周期)、首消费者窄读(收益落入波动)；本机`c-k-multihead`一次32head F2W同板字节不等，同为失败保留。

## 本轮实现（可移植部分）

### A. 会话级 zero padding + 窄端口（工程5 位置18供零 / A/B N32 的等价）

- `runtime/native_io.inc`：新增 `ZeroWindow{local,bytes,active_ports,ready}` 注册表；`q36_active_ports(channels)=min(32,ceil(channels/16))`；`q36_ensure_zero_padding` 只在某窗口首次出现/被写脏后，对 `active_ports..31` 端口写正零并**强制一次冷witness读回**；所有写DMA经 `invalidate_zero_windows` 自动失效重叠窗口，避免跨后端/跨图复用脏padding。
- `q36_upload_feature`/`q36_receive_feature` 改为只走有效端口；`q36_c_numeric` kind==2 的32通道 gate 输入迁到专用局部地址 `0x0e450000`/`0x0e460000`，避免被每步8192通道 activation 上传反复写脏（冷初始化从每步2次降到整会话2次）。
- 开关 `q36_set_zero_narrow`/`FPGA.set_zero_narrow`/`--gdn-zero-narrow-off` 用于同板A/B；`q36_zero_stats`/`FPGA.zero_padding_stats()` 写入 `run.json` 的 `zero_padding` 和 `KN_REPORT.json`。
- `tests/test_gdn_zero_padding.py` 覆盖端口规则、生命周期/失效/冷witness、诊断开关、A/B工具契约；`tools/compare_gdn_zero_padding.py` 做同板原32端口 vs 窄端口两臂逐位对拍。

### B. 100us guard 差距的诊断与安全替代试验

- `q36_set_start_guard_us`/`FPGA.set_start_guard_us`/`--start-guard-us` 仅诊断，默认100us不变；`CSB_Write` 与 `CSB_Write_Burst_16` 共用该值。
- `q36_set_start_guard_mode`/`--start-guard-mode adaptive`：尝试用"启动前后等待 done 位清零"的完成栅栏替代固定空转。两种时序都实测 `start guard done bit did not clear`（`evidence/gdn_guard_adaptive_ab_v1.json`/`v2.json` ERROR），说明现有CSR暴露的 done 位无法作为可靠迁移栅栏；该模式保留为失败诊断，**不推广、不设默认**。
- `tools/compare_start_guard.py` 同板 A/B：100us vs 候选guard（或adaptive模式），要求 hidden/state逐位、launches相同，报告DMA/exec分账；候选臂结束恢复fixed/100us。

### C. 第三波遗留的板级验证补齐

- `tools/compare_gdn_kn_burst.py`（csb_burst合并 vs 16次CSB_Write展开）本轮首次完成板级A/B：`evidence/gdn_burst_ab_v1.json` PASS，`csr_stats`记账合入`KN_REPORT.json`；`tools/verify_gdn_kn.py` 纳入 `board_burst_ab` 和 `board_zero_padding_ab`。

## 板级实测（同机、有限等待、共享锁）

| 项目 | 结果 |
|---|---|
| `evidence/gdn_zero_padding_ab_v2.json` | PASS，8步 hidden/state逐位、launches相同；`cold_inits=2`、`skipped_writes=480`、`skipped_reads=1088`、`witness_failures=0`、`ready_windows=2`；DMA calls/步降约120–204 |
| `evidence/gdn_zero_exact_v1.json` | PASS，`c-full-stage` vs `c-k-narrow` 8步逐位，witness零失败 |
| `evidence/gdn_burst_ab_v1.json` | PASS，CSR burst两臂逐位、launches相同 |
| `evidence/gdn_zero_layer_v1.json` | PASS，16真实token单层 hidden/state/routes 全exact |
| `evidence/gdn_zero_execution_v1.json` | PASS，grouped/serial/follow decode/reset |
| `evidence/gdn_zero_rollback_v1.json` | PASS，强制拒绝MTP batch回退 |
| `evidence/gdn_zero_cpu_accuracy_v1.json` | **FAIL**（预期），CPU严格精度门 unchanged，不放宽 |
| `evidence/gdn_guard50_ab_v1.json` / `gdn_guard20_ab_v1.json` / `gdn_guard0_ab_v1.json` | PASS，8步逐位、launches相同 |
| 长生成 guard100 vs 50 vs 0 | 同prompt、同`--no-mtp`/MoE/86槽，31 ID/EOS完全一致；decode 0.647 → 0.899 → **1.359 TPS**，prefill 0.623 → 0.854 → 1.238，wall 79.0→57.8→39.5s；`mvm_s` 46.3→25.2→7.1s，launches/DMA calls/bytes三者完全相同 |
| `evidence/gdn_guard_adaptive_ab_v*.json` | ERROR/失败保留，done位不能作迁移栅栏 |

**重要**：guard缩短的结果只是诊断。历史上 `evidence/mvm_second.json` 记录过去掉握手保护后的 stale R1=1 事故；8步/单prompt/单板通过不等于长上下文、多prompt、多后端、冷/暖切换安全。默认 `--start-guard-mode fixed --start-guard-us 100` 保持不变，任何改动需用户独立验收。长生成里 `zero_padding` 记 `skipped_writes=88200`、`skipped_reads=207760`、`cold_inits=2`，说明窄端口稳态生效。

## 明确不做 / 不变

- 不导入 `FROZEN_AUX_PAYLOADS`/ELF/PDI，不写R139/288条descriptor，不替换XDMA为QDMA，不强行启用 `in_head_pack` 或一次多head F2W。
- 不改旧四工程、工程5包、远端服务器代码；不改bitstream/驱动/系统配置；不kill他人进程、不删除或绕过共享锁；板级工具一律有限等待。
- `production_promoted=false`，`c-k-narrow` 仍 research-only；默认`numpy`方案A、MTP默认2草稿与`--no-mtp`、CPU严格精度门槛、100us guard默认值均不变。
- 新增文件头均注明 Created by hanjunyi；本轮不commit/push。
