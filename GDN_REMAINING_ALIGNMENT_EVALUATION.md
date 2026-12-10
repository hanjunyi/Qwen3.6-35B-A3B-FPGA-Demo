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

## 第五波：host窄读收尾、多prompt验收与设备节点变化（2026-12-09，未提交）

### 已实现（位级等价，主机契约验证）

- **首消费者窄读的 host 边界等价**：`q36_c_numeric` 的 `kind==1/3` 输出、`q36_c_recurrent` 的 y 输出、`q36_c_read_state` 诊断读回，原先都循环32个端口但只有前8个端口写入 result。改为 `result_ports=io.zero_narrow_enabled?8:32`，复用第四波的窄搬运开关，不再读回24个纯padding端口；新增 `narrow_read_skips` 计数并写入 `q36_zero_stats`/`FPGA.zero_padding_stats()`/`run.json`/`KN_REPORT.json`。这不改图算术、不改设备读面，是工程5 A/B N32 与首消费者窄读在当前 host DMA 边界上的可移植等价；`--gdn-zero-narrow-off` 可作同板 A/B 对照。
- **多prompt 对话级验收工具** `tools/compare_gdn_dialogs.py`：调用真正的 `tools/generate.py` 对话（不是 hidden/state A/B），多 prompt × `AB/BA/ABBA` 顺序，逐位比较 `generated_ids`/text/EOS，统计 prefill/decode TPS 与比值，并记录 `board_stats`/`zero_padding`/`control_device`。每次调用都走共享锁和有限等待；忙或设备不可用立即停止、不重试、不kill。已纳入 `tools/verify_gdn_kn.py` 的 `dialog_alignment` 板级步骤。
- `tests/test_gdn_zero_padding.py` 增加窄读/统计/设备节点/对话工具契约；`tools/verify_gdn_kn.py` 识别设备不可用并停止后续板级步骤。主机回归 `evidence/gdn_align_host_v8/SUMMARY.json` PASS。

### 设备节点变化（诚实记录，不是代码缺陷）

- 本轮中途驱动重新加载：原已验证的 `/dev/xdma0_user` 消失，出现 `/dev/xdma0_control`、`/dev/xdma0_bypass*`；h2c/c2h 通道仍在，无外部进程占用。
- 曾尝试把 `xdma0_control` 作为 CSR BAR 候选，最小只读打开成功，但 `compare_gdn_zero_padding.py` 实跑报 `FPGA completion timeout at R1`，证明其 mmap offset 0x20000 的语义与 `xdma0_user` 不等价；**已撤回候选适配**，`runtime/fpga.py` 现在只在 `/dev/xdma0_user` 缺失时给出明确错误，不静默替换、不创建/重映射系统节点、不改驱动参数或bitstream。
- 失败证据：`evidence/gdn_dialogs_device_missing_v2/SUMMARY.json`（`HARDWARE_UNAVAILABLE`，无重试）、`evidence/gdn_align_board_unavailable_v1/SUMMARY.json`（harness 标记 `hardware_unavailable` 并停止后续板级步骤）。
- 因此**本波窄读与多prompt工具只有主机侧验证，板级 A/B 与性能数据待 `/dev/xdma0_user` 恢复**。设备恢复后的复验命令：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_zero_padding.py --tokens 8 --output evidence/my_narrow_ab.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_dialogs.py --order AB --max-new-tokens 8 --output evidence/my_dialogs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/verify_gdn_kn.py --output evidence/my_kn_board
```

### 仍未做（非 AUX，受地址空间/lowering/验收条件限制）

常驻 Embedding + R40 行址控制 beat、完全无 host 重排的 GDN 常驻执行链、工程5级 VCS 位级与长上下文质量验收（ABBA 配对工具已备）。图级 `in_proj_a/b` 读面收窄经第六波核实为**天然对齐**，不再是缺口。`production_promoted=false` 与全部默认设置不变；本波未commit/push。

## 第六波：板级验证补齐与 N32 天然对齐结论（2026-12-09，未提交）

`/dev/xdma0_user` 恢复后补跑第五波欠的板级验证，全部 PASS：

- `evidence/gdn_narrow_read_ab_v3.json`：窄读 A/B 8步 hidden/state逐位、launches相同，`narrow_read_skips=576`（3处×24×8步），每步 DMA calls 降约200–268、bytes 降约3–6MB，`cold_inits=2`、`witness_failures=0`。
- `evidence/gdn_align_exact_v2.json`：`c-full-stage` vs `c-k-narrow` 8步逐位 PASS。
- `evidence/gdn_dialogs_ab_v1/SUMMARY.json`：2个prompt × AB 顺序的真实对话，IDs/text/EOS 全exact，decode A 0.633/0.615 → B 0.649/0.640 TPS（+2.6%/+4.1%），prefill 0.615/0.599 → 0.632/0.622。
- `evidence/gdn_align_full_board_v1/SUMMARY.json`：`verify_gdn_kn.py` 全套（build+host单测+board_exact+board_burst_ab+board_zero_padding_ab+dialog_alignment）全部 PASS。

### 关键核实：工程5 A/B N32 在图级本来就是窄的

工程5用冻结描述符把 `in_proj_a/b` 的 R7 从512改32（正式 +0.44%）。核对本机生成头：

- `generated/qwen36_gdn_projection.h` 的 a/b 两步（`mvm_f16xi4_step_3/4`）均为 `CSB_Write(device, 7, ((ch < 0) ? 32 : 32));`，即 `CHout=32`；`generated/qwen36_linear_2048_32.h` 同样为32。dlavm lowering 按 `CHout=Ceil_Padding(Width_out, Tout)` 从 `chout=32` 直接生成窄读面，**不需要也不能做 R7 补丁**。
- 另一半"冷步 p2–31 正零、暖步 p0/p1 写完整32B beat"已由第四/五波的 `ZeroWindow` + `q36_active_ports(32)=2` 等价实现（32通道只写2个端口，其余复用会话级正零）。

因此 **A/B N32 的两个要素在本项目都已对齐**（一个是 lowering 天然结果，一个是 host DMA 等价），之前把"图级读面收窄"列为未做是过度保守；`tests/test_gdn_zero_padding.py::test_engineering5_ab_n32_channel_width_is_native` 把该结论固定为防回归契约。剩余真正未做的非 AUX 项收敛为：常驻 Embedding + R40 行址、完全无 host 重排的 GDN 常驻执行链、VCS 级位级/长上下文质量验收。前两项仍受 8GiB 窗口/16.89GiB 权重限制，`production_promoted=false` 不变，本波未commit/push。

## 第七波：guard=50 的对话级独立验收（2026-12-09，未提交）

扩展 `tools/compare_gdn_dialogs.py`：`--same-backend` 让 A/B 两臂用同一GDN后端，`--guard-a/--guard-b` 做纯guard对照（主CLI默认100us不变），`--context-ids` 提供固定长上下文对话；报告标记 `diagnostic_only`/`production_promoted=false` 并记录每臂 `applied_guard_us`。`verify_gdn_kn.py` 增加可选 `--include-guard-diagnostics` 步骤，`tests/test_gdn_zero_padding.py` 覆盖新契约。

| 证据 | 场景 | 结果 |
|---|---|---|
| `evidence/gdn_guard50_dialogs_abba_v2/SUMMARY.json` | c-k-narrow，2 prompts × ABBA，guard 100(A)/50(B) | 全PASS：IDs/text/EOS 逐位一致；decode 0.650/0.640 → 0.903/0.889 TPS（约+39%），prefill 0.632/0.620 → 0.872/0.850（约+38%）；配对内波动 <0.005 TPS |
| `evidence/gdn_guard50_long_context_v1/SUMMARY.json` | c-k-narrow，64-token 固定长上下文 × AB | PASS：IDs/text/EOS 一致；prefill 0.698 → 1.012（+45%），decode 0.683 → 0.983（+44%） |
| `evidence/gdn_guard50_stage_abba_v1/SUMMARY.json` | c-full-stage，1 prompt × ABBA | PASS：IDs/text/EOS 一致；prefill 0.616 → 0.834（+35%），decode 0.632 → 0.874（+38%）；配对内波动 <0.001 TPS |

**结论**：guard 100→50 在两个设备GDN后端、多个prompt、ABBA配对顺序、64-token长上下文下，均保持生成 token 逐位一致，且 +35~45% 的速度收益可重复、远大于同轮配对波动。这是把"100us guard 差距"从单点诊断推进到**对话级配对验收**的材料；但**默认仍是 fixed/100us、不推广**：历史 `evidence/mvm_second.json` 的 stale R1=1 事故说明该保护有硬件时序原因，现有证据不包含 VCS/RTL 级完成握手证明、多板/极端条件或更长上下文（>64 token）的系统性验证。若要改默认应由用户独立验收决定。

至此，除AUX外**可移植且不改硬件时序/地址空间**的对齐项已闭环；剩余真正未做仍为：常驻 Embedding + R40 行址控制 beat、完全无 host 重排的 GDN 常驻执行链（均受 8GiB 窗口 vs 16.89GiB 权重限制），以及 VCS 级位级/更长上下文质量验收。`production_promoted=false` 不变，本波未commit/push。

## 第八波：flush 启动栅栏候选 + 128-token 长上下文验收（2026-12-09，未提交）

### 新增 `start-guard-mode flush`（mode=2，非默认）

`adaptive` done 位栅栏已证明不可行（该硬件 done 位不暴露 0 态）。本波换一个更保守的候选：`q36_posted_write_flush` 在写 start 寄存器后做一次 MMIO 读回，用 posted-write 栅栏替代固定100us host空等，随后仍由生成图轮询 done 位到1。`CSB_Write` 与 `CSB_Write_Burst_16` 两条启动路径都支持。CLI：`--start-guard-mode flush`；`compare_start_guard.py --mode flush`；`compare_gdn_dialogs.py --mode-a/--mode-b flush`；`verify_gdn_kn.py --include-flush-diagnostics`。报告记录 `mode_by_arm`/`applied_guard_mode`；**flush 模式下 `--start-guard-us` 的CLI默认值100不生效**，不要把它读成等待时间。

| 证据 | 场景 | 结果 |
|---|---|---|
| `evidence/gdn_guard_flush_ab_v1.json` | 同板 100us fixed vs flush，8步 | PASS：hidden/state逐位、launches相同，`mvm_s` 0.0291→0.0045/步 |
| `evidence/gdn_flush_dialogs_abba_v1/SUMMARY.json` | c-k-narrow，2 prompts × ABBA | 全PASS：IDs/text/EOS逐位一致；decode 0.650/0.640 → **1.375/1.332 TPS**（约+110%），prefill 0.633/0.621 → 1.267/1.223；配对内波动 <0.002 TPS |
| `evidence/gdn_flush_long_context128_v1/SUMMARY.json` | 128-token 固定长上下文 × AB | PASS：IDs/text/EOS一致；prefill 0.722 → **1.691**（+134%），decode 0.698 → **1.606**（+130%） |
| `evidence/gdn_flush_stage_ab_v1/SUMMARY.json` | c-full-stage × AB | PASS：IDs/text/EOS一致；decode 0.632 → **1.300**（+106%） |

flush 的量级与 guard=0 诊断一致，但保留了显式 posted-write 读回栅栏；两个后端、多prompt、ABBA、128-token 长上下文下生成结果逐位相同，收益可重复且远大于配对波动。**默认仍 fixed/100us、flush 不推广**：没有 VCS/RTL 级完成握手证明，`evidence/mvm_second.json` 的 stale R1=1 事故说明固定等待有硬件时序原因，现有证据限单板且上下文 ≤128 token。若要把 flush 或 guard=50 变成默认，需用户独立验收。

注：本波前几份 flush 证据生成时 `diagnostic_only` 只按 guard 数值判定，记为 False；已修正为同时按 `mode_a/mode_b` 判定，并用 `evidence/gdn_flush_dialogs_ab_v2/SUMMARY.json`（PASS、`diagnostic_only=True`）复核。上述全部 flush 运行本质都是诊断候选，未推广。

### 长上下文验收推进

长上下文从64 token 推到128 token（固定 `--context-ids`，AB 对照）；`compare_gdn_dialogs.py` 现支持不同 guard/不同 mode 的 A/B 臂，`verify_gdn_kn.py` 新增可选 `--include-flush-diagnostics`。契约测试覆盖 mode=2、CLI、工具报告字段。主机回归 `evidence/gdn_align_host_v12/SUMMARY.json` PASS。

剩余真正未做的非 AUX 项不变：常驻 Embedding + R40 行址控制 beat、完全无 host 重排的 GDN 常驻执行链（8GiB 窗口/16.89GiB 权重限制），以及 VCS 级位级/更长上下文（>128 token）质量验收。`production_promoted=false` 不变，本波未commit/push。

## 第九波：`--gdn-fast-start` 显式验收路径 + 192-token 长上下文（2026-12-09，未提交）

当前硬件/lowering 下 recurrence 的196 START 已是下限（一次多head F2W 的 layout 不等价已证，多head MVM 也仍逐head发射），因此可提速空间只剩启动握手。本波把第八波已验收的 `flush` 做成一条**显式、易验收**的路径，并把长上下文验收继续外推：

- `tools/generate.py` 新增 `--gdn-fast-start`：内部把启动模式设为 `flush`（posted-write 读回栅栏），**默认仍 fixed/100us 不变**；与显式 `--start-guard-mode` 冲突时开板前报错。`run.json` 的 `optimization.gdn_fast_start`/`start_guard_mode` 记录实际模式。
- `tools/verify_generate_speed.py --fast-start` 用该开关做 default vs fast 两臂长生成对照；契约测试覆盖新开关与 `effective_mode` 逻辑。

| 证据 | 场景 | 结果 |
|---|---|---|
| `evidence/generate_speed_fast_start_v1/SUMMARY.json` | `--fast-start`，两臂各 `--max-new-tokens 64` | PASS：31 token ID/EOS、text 逐位一致；decode **0.657 → 1.401 TPS**（2.133x），prefill 0.633→1.269，wall 77.84→38.52s，`mvm_s` 46.30→7.18s；launches/DMA calls/bytes、zero_padding、csr_burst 两臂完全相同 |
| `evidence/gdn_flush_long_context192_v1/SUMMARY.json` | **192-token** 固定长上下文 × AB | PASS：IDs/text/EOS 一致；prefill 0.731 → **1.734**（+137%），decode 0.694 → **1.597** |

长上下文验收覆盖从 128 推到 192 token。`--gdn-fast-start` 仍是**诊断快路径、不推广为默认**：没有 VCS/RTL 级完成握手证明，`evidence/mvm_second.json` 的 stale R1=1 事故说明固定等待有硬件时序原因，证据限单板且 ≤192 token；是否改默认由用户实测后决定。

验收命令（用户实测用）：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --no-mtp --backend fpga --gdn-backend c-k-narrow \
  --moe-backend batch --moe-prefill-groups --expert-slots 86 \
  --fpga-wait-seconds 120 --gdn-fast-start \
  --prompt '你好，请用一句话介绍自己。' --max-new-tokens 64 --output runs/my_fast_start
# 默认对照：去掉 --gdn-fast-start
```

主机回归 `evidence/gdn_align_host_v15/SUMMARY.json` PASS。剩余真正未做的非 AUX 项不变（常驻 Embedding + R40 行址、完全无 host 重排的 GDN 常驻执行链、VCS 级位级/>192 token 质量验收）。`production_promoted=false` 不变，本波未commit/push。

## 第十波：MVM CSR 合写（非 AUX 的 R65–R67 类比，2026-12-09，未提交）

F2W 的 `csb_burst` 已把130..145共16个CSR寄存器写合成一次 native 调用；MVM 每次 START 前仍有 reg2..34 共33个独立 `CSB_Write`。本波用合法 lowering 补齐这一半：

- Compiler 副本：`MVMF16xF16Attrs` 增加 `csb_burst` 属性；`dlavm/driver/op/nn/ohbm/mvm.py` 的 OHBM0323 atom（0807 版本回退实际使用）在编译期 flag 下把33个 `CSB_Write` 合成一次 `ir.ExternCall("CSB_Write_Burst_33", [2] + values)`，仍由生成图 `While(CSB_Read(1)!=1)` 轮询完成，不手写CSR、不走 pwrite。`qwen36_gdn_kn_stage.py` 给 `q36_kn_read`/`q36_kn_outer` 的 `mvm_f16xf16` 加 `csb_burst=True`，重新走 `adr → infer_type → backend.build → get_source` 生成头并 export。
- Demo HAL：`CSB_Write_Burst_33` 用同一套 volatile MMIO 写、启动计数、guard 模式（fixed/adaptive/flush）；诊断开关 `q36_set_mvm_burst`/`FPGA.set_mvm_burst`/`--gdn-kn-expand-mvm-burst` 可展开成精确33次 `CSB_Write` 做 A/B；`q36_csr_stats` 增记 `mvm_burst_calls`/`mvm_burst_expanded_calls`，`run.json` 增加 `optimization.mvm_csr_burst`。
- 工具/契约：`tools/compare_gdn_mvm_burst.py` 同板 A/B，`verify_gdn_kn.py` 增 `board_mvm_burst_ab`，Compiler standalone 的 C++ stub 与 `test_gdn_kn_pack.py` 覆盖 burst33 的 base/寄存器数/开关。

| 证据 | 结果 |
|---|---|
| `evidence/gdn_mvm_burst_ab_v1.json` | PASS，8步 hidden/state逐位、launches相同；`mvm_burst_calls=768`、`mvm_burst_expanded_calls=768` |
| `evidence/gdn_mvm_burst_exact_v1.json` | PASS，`c-full-stage` vs `c-k-narrow` 8步逐位 |
| `evidence/gdn_mvm_burst_layer_v1.json` | PASS，16真实token单层 hidden/state/routes 全exact |
| `evidence/gdn_mvm_burst_fast_v1` vs `gdn_mvm_expand_fast_v1` | 同 `--gdn-fast-start` 长生成，31 ID/EOS/text 相同，decode **1.401 vs 1.401 TPS**、prefill 1.266 vs 1.265、`mvm_s` 7.178 vs 7.178s、launches 425503 相同 |

**诚实结论**：控制合写在功能上完全对齐（逐位一致、可展开回原形式），但在当前硬件上**没有可测速度收益** —— guard 去掉后每次 MVM 约51us 主要来自设备执行和 done 轮询，33次 host MMIO 写不是瓶颈。该合写默认开启（减少 host 调用与 fence），不作为提速宣传。主机回归 `evidence/gdn_align_host_v18/SUMMARY.json` PASS，默认设置与 `production_promoted=false` 不变，本波未commit/push。

## 第十一波：ACT 表精度改进与误差归因结论（2026-12-09，未提交）

上一轮明确"架构对齐但 CPU 严格精度门 FAIL"是 GDN 最实质的未完成项。本轮从 C-family 数值误差入手：

- `runtime/c_activations.py` 增加 `_chebyshev_segment`（三点等波纹线性拟合）和 `_optimal_bounds`（等误差边界分配），`table(name, method)` 支持 `QWEN36_ACT_TABLE=secant|chebyshev|optimal`；**默认仍 secant**，硬件表格式（16 slope/intercept + 15边界 + 哨兵，128B）完全不变，首尾常量段不动。`tests/test_act_table.py` 覆盖格式/确定性/默认/环境开关/误差下降。
- 主机侧 RMS：sigmoid 0.00207→0.00121（-41%）、softplus 0.00420→0.00202（-52%）、exp 0.00192→0.00092（-52%）；最大误差也降。`optimal` 边界扩展到±8后个别最大误差反而变大，不推广。

板级 CPU 严格精度门（`compare_c1_layer.py --gdn-backend c-k-narrow --tokens 16`）：

| 表 | hidden rel_l2 均值/最大 | state rel_l2 均值/最大 | state max_abs | routes 一致 |
|---|---|---|---|---|
| secant（基线 `gdn_zero_cpu_accuracy_v1`） | 0.02823 / 0.04961 | 0.02039 / 0.02721 | 0.9063 | 8/16 |
| **chebyshev** | **0.02334** / 0.05438 | **0.01623** / 0.02665 | **0.4361** | 6/16 |
| optimal | 0.04084 / 0.06210 | 0.01923 / 0.02660 | 1.1913 | 4/16 |

三者**均 FAIL**（门槛 state<0.001）。chebyshev 让 hidden/state 均值误差降17~20%、state 最大绝对误差降52%，但 hidden 最大值与离散 routes 一致性略差；因此作为可选诊断表保留，**不改默认**。

- 副作用核验：`QWEN36_ACT_TABLE=chebyshev` 下同板 `compare_gdn_kn.py` 8步仍 PASS（hidden/state逐位、launches相同）；`--gdn-fast-start` 长生成 31 个 ID/EOS 与 text 和基线完全一致，decode 1.396 vs 1.396 TPS、prefill 1.267 vs 1.265 —— 换表不改变已验证行为与速度。

### 误差归因结论（重要）

ACT 表改善约20%后，state 相对误差仍 1.6%（门槛 0.1%，差一个数量级），说明**16段 ACT 近似不是主导误差源**。结合 `C_DEVELOPMENT_LOG.md` 的"原A相对CPU四层约13%误差仍未解决"与 C-family 设计：INT4 量化权重、FP16 状态通路（固定1024缩放、无自适应rescale）、L2/gated norm 的 NPU 归约与分段 ACT 共同限定了精度；在现有 bitstream 的 FP16 数据通路下，CPU FP32 参考的 0.1% state 门槛**原理上不可达**，除非把状态算术搬回 host（等于退回方案A）或改硬件精度。这不是"软件搬运优化没做完"，而是硬件数值上限。

因此除 AUX 外的 GDN 对齐可判定为**到硬件极限**：可移植的控制/CSR/调度项已闭环，剩余精度差距属于 bitstream/数值格式限制，不做阈值放宽、不用同板 exactness 冒充模型精度通过。`production_promoted=false` 不变，本波未commit/push。
