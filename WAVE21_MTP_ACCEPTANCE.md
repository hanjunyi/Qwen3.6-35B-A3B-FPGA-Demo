<!-- Created by hanjunyi -->
# 第二十一次：MTP 接受率诊断与本工程可修项（新增未提交）

按用户要求切到 MTP：请求只带本工程与 MTP 参考信息，不带工程2/3/4/5。先在 `runtime/linear.py` 的 `max_slots` 处补了布局与计算公式注释（用户要求），随后做接受率诊断并直接改代码。不改接受率定义/阈值、不放宽精度门槛、不 commit/push。

## 1. 对照数据

量化服务器（`quantize_mtp_vllm_native.py --verify-only --verify-modes quant-mtp`，W4 主模型 + W4 MTP 全 INT4 量化；GPTQ bits=4/group128/actorder，产物反量化后由 FP/BF16 GEMM 执行）：

- drafts=1168、tokens=2867、接受率 **72.6%**、逐位 **82.8% / 62.4%**、平均接受长度 **2.45**。

本工程大样本（`tools/measure_mtp_acceptance.py`，5 个纯文本 prompt × 64 token，同一 FPGA）：

- drafts=**231**、接受率 **39.8%**、逐位 **52.6% / 27.0%**、平均接受长度 **1.797**；各 prompt 33.8%~52.6%（除一个只出 2 drafts 的样本），不是小样本波动。
- **第 1 位草稿就腰斩**（82.8%→52.6%），第 2 位下降是第 1 位误差的递归累积，问题定位在 MTP 单次前向的 hidden 质量。

## 2. 排除性实验

| 实验 | 结果 | 结论 |
|---|---|---|
| CPU 反量化 MTP vs FPGA INT4 MTP，同主模型/同 LM head（`tools/compare_mtp_draft_numeric.py`，`evidence/mtp_numeric_isolation_v1.json`） | 两者均 **6/17 = 35.3%** 接受率 | MTP 层自身 INT4/FP16 算术不是主因（既有 `evidence/mtp_acceptance_same_input_probe_v1.json` 显示 hidden 相对 L2 5.8%~6.8%，不足以解释差距） |
| `--attention-backend device` vs `cpu`（同 MTP 命令） | 54.5% (12/22) vs 42.9% (12/28) | NPU attention 累积 KV gap 不是"切 CPU 就能修"的主因 |
| FC 输入顺序 / norm 打包约定核对 | `qwen3_5_mtp.py:147` 为 `cat([inputs_embeds, hidden_states])`，本工程 `np.r_[embedding,previous]` 一致；norm 资产均存原始 zero-centered `w`，`rms_norm(1+w)` 一致 | 无实现错位 |
| `--mtp-verify batch` | 原直接崩 `MTP checkpoint unsupported GDN implementation: DeviceFullAttention` | 真实实现缺口（见第4节） |

**根因链（用户纠正"72.6% 也是 INT4 全量化"后复核）**：两边权重都是 GPTQ INT4 量化值，差别在**执行数值路径**——服务器把 INT4 产物反量化后由 FP GEMM 执行；本工程用硬件 INT4 MVM + FP16 归约，历史 CPU-vs-FPGA 四层第二 token layer3 约 **13% relative L2**（`MOE_OPTIMIZATIONS.md` 的 Still unresolved）、第十一波归因 INT4/FP16状态/NPU归约。40 层累积后 hidden 偏离 MTP 校准（FP GEMM 路径）的输入分布，因此第 1 位草稿预测能力下降。**这是量化主模型与 MTP 校准的结构性分布差异，不是本 Demo 的公式/阈值 bug**；决定性验证 `tools/compare_mtp_numeric_paths.py`（`evidence/mtp_numeric_paths_v1.json`）：同一套本地 INT4 资产，把主模型和 MTP 全部换成 CPU FP32 反量化 GEMM（服务器数值路径）后，接受率 **64.7%**、逐位 **77.8%/50.0%**、平均长度 **2.294**，接近服务器 72.6%；FPGA 路径 39.8%。整条链路换路径才恢复接受率，确证主因是主模型硬件 INT4 执行误差而非 MTP 层实现/资产。要达到 72.6% 用板端 FPGA 硬件 INT4 执行路径产生的 hidden 替换量化脚本里的 FP-GEMM 校准 hidden；不能靠放宽阈值伪造。

## 3. 代码修改（本工程可修的部分）

1. `runtime/linear.py`：`max_slots` 上方补 HBM 布局分区与计算公式注释（用户要求）。
2. `runtime/speculative.py`：新增 `drafts_by_rank`/`accepted_by_rank` 逐位计数、`report()` 输出 `per_rank_acceptance`、`mean_acceptance_length`（约定与服务器一致：`1 + steps*rate`）、`adaptive_steps`/`final_window`；使服务器的逐位数据可直接对照。
3. `tools/measure_mtp_acceptance.py`：大样本多 prompt 接受率工具（纯文本 greedy，同一 FPGA session）。
4. **自适应草稿步数** `--mtp-adaptive-steps`（默认**关闭**）：拒绝后缩短本轮草稿窗口、全接受后恢复，不改变已校验 greedy 决策。同板 A/B：接受率 54.5%→64.7%、IDs/text 一致，但 decode 1.818→1.761、`verify_s` 10.929→11.464 —— **接受率上升来自少提低质量第 2 位草稿，不是草稿质量提升，速度无改善**，故不设默认，保留为诊断开关。
5. `runtime/state_checkpoint.py`：补 `fa_device_snapshot` / `('fa_device', ...)` 分支，支持 `DeviceFullAttention` 的四个 `hbm_cache` storages（每 slot 4×0x8000 B/port）读回与恢复，修好 `--mtp-verify batch` 在默认 attention backend 下的崩溃；修复后 IDs/text 与 serial 一致，但 checkpoint/rollback 40MB/轮使 decode 仅 **0.930 TPS**（serial 1.818），维持实验路径、不推广。

## 4. 回归与验收

`/tmp/vkn_wave21/SUMMARY.json` 全套 `CHECKS_PASSED_FOR_REQUESTED_SCOPE`（新 `tests/test_mtp_optimization_wave21.py` 3 项契约及原全部主机/板级步骤、2prompt 对话）。`evidence/mtp_acceptance_large_v1.json`、`evidence/mtp_numeric_isolation_v1.json`、`runs/mtp_att_device`、`runs/mtp_att_cpu`、`runs/mtp_adaptive_on/off`、`runs/mtp_verify_batch_v2` 为证据。

```bash
# MTP 开启、2 草稿（缓存上限85），当前默认 adaptive off / serial verify
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --mtp-steps 2 --backend fpga --moe-backend batch --moe-prefill-groups \
  --expert-slots 85 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_mtp21
python3 -I tools/measure_mtp_acceptance.py --output evidence/my_mtp21_acceptance.json
python3 -I tools/compare_mtp_draft_numeric.py --output evidence/my_mtp21_numeric.json
```

实测 MTP 开启 decode **1.818 TPS**、prefill **1.711 TPS**（`--no-mtp` 86 槽基线 1.908~2.024），即 MTP 目前仍不提速，与历史结论一致；本轮没有把任何实验路径伪装成性能升级。

本轮补充 `tools/compare_mtp_numeric_paths.py` 与 `MTP_ACCEPTANCE_ANALYSIS.md` 措辞更正（服务器不是"FP 权重"，是 INT4 权重 + FP GEMM）。## 用户提议复核：MTP 的 MVM 改成 CPU 能否提高接受率

新增 `tools/compare_mtp_cpu_mvm_large.py`（同一 FPGA session、固定 FPGA INT4 主模型、同一 LM head/权重/prompt，只切 MTP 层的投影执行路径），`evidence/mtp_cpu_mvm_large_v1.json`：3 prompt × 16 token，26 drafts/臂。

| MTP 层执行 | 接受率 | 逐位 | 草稿生成耗时 |
|---|---|---|---|
| FPGA INT4 MVM | **61.5%** | 76.9% / 46.2% | 0.820 s |
| CPU FP32 反量化 GEMM | **61.5%** | 76.9% / 46.2% | 2.533 s |

**接受率与逐位率完全相同，CPU 草稿慢约 3 倍**。与 17 drafts 的 `compare_mtp_draft_numeric.py`（两臂同为 35.3%）一致：MTP 层自身算术不是接受率主因，输入 hidden（来自 FPGA INT4 主模型）才是。只有把主模型一起换成 CPU FP32 反量化 GEMM（`compare_mtp_numeric_paths.py`）才恢复到 64.7%。因此不新增 `--mtp-cpu-mvm` 生产开关：接受率不变、草稿更慢、无收益。跨臂对照中 prompt0 首 token 为 16 vs 19（两臂主模型数值边界扰动），如实保留不作为接受率结论依据。

旧工程/远端只读，不导入 AUX/ELF/PDI，不改 bitstream/驱动/系统配置，共享锁有限等待、不 kill 他人进程；不 commit/push。

## `--mtp-cpu-chain`：整链路 CPU FP32 反量化数值路径的测速开关

用户要求把"本工程 CPU FP32 dequant 全链路（17 drafts）"做成可测速开关。新增 `runtime/mtp_cpu.py::CPUMTPHead`（INT4 资产反量化成 FP32 GEMM，argmax 委托主模型 LM head）与 `tools/generate.py --mtp-cpu-chain`（默认关闭）：`--backend cpu` + MTP 不再被拒绝，主模型用 `CPULinear`、MTP 用 `CPUMTPHead`，走 `generate.py` 原有的 prefill/decode 三位小数统计、`run.json.mtp`（`cpu_chain=True`、逐位接受率）与 `PERFORMANCE.txt`。校验要求 `--backend cpu`、`--attention-backend cpu`、`--moe-backend serial`、`--gdn-backend numpy`；不占 FPGA、不需要专家缓存槽。

实测（介绍 prompt、2 草稿、`--max-new-tokens 4`，`runs/mtp_cpu_chain_check`）：prefill **0.429 TPS**、decode **0.059 TPS**、TTFT 48.811s，接受率 33.3%（4 token 小样本）。纯 CPU FP32 反量化整链路比 NPU 路径慢约一个数量级以上，**只是数值路径归因诊断，不是提速方案**；`tools/compare_mtp_numeric_paths.py` 是同一路径的接受率诊断工具（不打印速度），现共用 `CPUMTPHead`。

## 接受率打印与 CPU-chain 多线程（本轮补充）

- `tools/generate.py` MTP 分支结束打印 `MTP ACCEPTANCE: <rate>% (accepted/drafts), mean acceptance length <x>, per-rank <...>`，并写入 `PERFORMANCE.txt`；FPGA 路径 8-token 短 run 实测打印 `100.000% (4/4 drafts)`（小样本，仅验证打印链路）。
- `--mtp-cpu-chain` 模式不再调用 `bind_cpu()` 单核绑定，允许 `OPENBLAS_NUM_THREADS>1` 的 FP32 GEMM 并行；同命令 4 token 实测 `OPENBLAS_NUM_THREADS=8` 下 prefill **0.516 TPS**（1线程 0.429，+20%）、decode **0.066 TPS**（0.059，+12%），接受率打印 33.333%。收益有限：`assets.dequant` 的 256MiB LRU 无法容纳整网反量化权重，每 token 都要重新做单线程 numpy 位/scale 展开，多线程只改善 GEMM 部分。该模式定位仍是数值路径归因诊断，不是实用推理路径。

## 后续可行优化方案（按目标分层）

- **加速 CPU-chain 诊断模式**：离线把 INT4 权重预展开成 FP16 mmap（省去每次反量化，需约 34GiB 磁盘与导入工具，numpy FP16 matmul 无硬件加速，收益不确定）；或只减小诊断规模（短 prompt/少 token）。上限低，不建议投入。
- **让 NPU 路径的 MTP 真正提速（有价值）**：唯一有实证的方向是**把量化脚本的 GPTQ 校准输入 `Xs` 换成板端 FPGA 硬件 INT4 执行路径实际产生的 hidden**（不是重做量化主模型校准，脚本已经这么做了，见文末措辞更正），导出新 `.qweight.bin`/`.scales.bin` 后用 `tools/prepare_mtp_assets.py` 导入 `assets/mtp/`，不需改 Demo 推理代码；随后用 `--mtp-steps 2` 与 `--no-mtp` 做同条件速度/接受率 A/B。当前 MTP 1.818 TPS 仍慢于 `--no-mtp` 2.019~2.024。
- **结构性 decode 瓶颈**：专家记录 H2C 8.001s/42.1% DMA（3440 槽为 HBM 预算上限），策略调参/槽池/小 DMA 合批均已证伪；剩余方向是改 Compiler 生成图 stride 后重评合批，或资产格式压缩（需重新打包 `assets/experts_packed/`），都属独立大改。

## B 方案措辞更正（用户指出：校准时主模型本就是 INT4 量化权重）

核对 `Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py`（只读）：

- 校准阶段（`:1645-1656`）：`--load-main-quant` 调 `inject_quantized_main_weights(llm, ...)`，注释明确"主模型已量化的话，先把量化权重灌进 vLLM 主模型，这样 MTP 校准看到的 hidden_states 跟上板后一致"；GPTQ 输入 `Xs` 由 `capture_inputs` 从该模型抓取。
- 验证 `quant-mtp`（`:954-957`）：同样注入主模型量化权重，注入失败直接 raise，不会退化成未量化权重。
- `inject_quantized_main_weights` docstring（`:575-590`）：量化主模型会改变最后一层 hidden 分布，所以必须用量化后 hidden 校准 MTP。

**因此"用 INT4 量化主模型 hidden 重新校准"是错的**：脚本已经这么做了，校准/验证自洽（这正解释 72.6%）。真实差异是同一套 INT4 权重的**执行数值路径**：校准与服务器验证把 INT4 产物反量化成 FP 权重由 vLLM FP/BF16 GEMM 计算 hidden；本工程由硬件 INT4 MVM + FP16 边界/归约计算 hidden（历史 CPU-vs-FPGA 四层约 13% relative L2）。MTP 的 GPTQ 校准输入适配 FP-GEMM hidden 分布，上板后输入偏移 → 第 1 位草稿接受率腰斩。

B 方案准确表述：不是重做"量化主模型校准"，而是把 GPTQ 校准用的 `Xs`（及 MTP 各层 capture inputs）换成**板端 FPGA 硬件 INT4 执行路径实际产生的 hidden**，让 MTP 量化适配硬件 MVM 的数值误差；或 RTL 侧提升累加精度使 hidden 回到 FP-GEMM 分布。前者需要本工程新增"按校准 prompt/position 导出 hidden"的工具并与量化侧配合，后者不在本工程范围。

## 工程6 MVM 精度链核对（用户标记 HBM_Version_20250823）

`MTP_MVM_PRECISION_ANALYSIS.md` 逐文件核对工程6 RTL：MAC 是 FP16×INT4 + 5 位 guard + FP20 输出，`Accumulation_Delay3clk.v` 再 FP20→FP16 量化并叠加近似 FP16/FP20 加乘；`tools/compare_mvm_precision.py` 单层实测大矩阵 MVM rel L2 仅 0.77%~1.18%。因此"INT4×FP16 MVM 算子精度太低"不是准确归因：单层 MVM 不低，是**逐层 FP16 边界 + 近似算术 + 40 层累积**让 hidden 分布偏离 FP-GEMM 校准分布；RTL 侧若要改应放宽输出边界而非提高 INT4 位宽。`evidence/mtp_numeric_paths_v1.json` 的 64.7% 是 11/17 drafts 的小样本实测（非估算），扩样本复跑超时无产出。

**详版**：`MTP_ACCEPTANCE_DEEP_DIVE.md`（含 25 段算子源码原文与硬件名词入门）。
