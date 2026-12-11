<!-- Created by hanjunyi -->
# Qwen3.6-35B-A3B 独立 FPGA Demo（方案A）

> **当前启动栅栏（第十六次精简后）**：只有一次 posted-write MMIO 读回（`q36_posted_write_flush`），没有 100us 固定等待、没有 guard 模式开关。历史波次章节里提到的 `--start-guard-us` / `--start-guard-mode` / `--gdn-fast-start` / `tools/compare_start_guard.py` 已删除，`run.json` 用 `optimization.start_fence=posted_write_readback` 标识；部署前自检 `tools/probe_start_fence.py`。详见 **WAVE16_GUARD_CLEANUP.md**。

## 部署时只需本工程

**构建和推理不依赖 Compiler、Quant、MoE_Flow、旧dlavm、Qwen3.5或原模型目录。**

已经包含：本地 backend.build 头文件、FPGA HAL、CPU GDN/attention、全部文本量化打包权重、norm、BF16 embedding、GDN参数和tokenizer。没有指向旧工程的运行期symlink。

迁移需保留 `assets/`、`generated/`、`generated_opt/`、`generated_c/`、`generated_c1/`、`generated_moe/`、`generated_gdn_fast/`、`generated_gdn_kn/`、`generated_gdn_km/`、`generated_fa/`、`generated_fa_offload/`、`generated_fa_cumulative/`、`generated_fa_slots/`、`generated_moe_merge/`、`generated_ln/`、`generated_mtp/`、`runtime/`、`tools/`；可排除 `.git/`、`archive/`、`packed/`（旧原型缓存）、`build/`、`runs/`、`evidence/`。Git不包含assets，需单独复制部署数据。目标机器重新build。

`assets/weights`约16.9GiB（31,141矩阵）；embedding约970MiB；新增 `assets/experts_packed` 为按层索引的专家SSD存储，约15.9GiB。当前保留矩阵文件供CPU对拍，部署需包含两者，不是只复制源码。

## 构建与运行

依赖：Linux、Python>=3.11（按requirements.txt中已测NumPy/Transformers版本）、支持C++17的g++；FPGA运行需XDMA驱动和已烧录匹配的32port×256MiB比特流。

```bash
cd Qwen3.6-35B-A3B-FPGA-Demo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --backend fpga --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 \
  --output runs/my_chat
```

输出目录必须不存在。`--backend cpu --no-mtp`使用相同本地量化权重参考；`--ids`只用于绕过模板的原始token测试。batch=1、greedy、context<=2048，纯文本；vision不支持。MTP默认开启（2草稿、主模型校验），可 `--no-mtp`关闭；详见下节。

板测默认选CPU14；若目标进程可用核中没有CPU14，自动选首个可用核，并记录实际affinity。可用 `QWEN36_CPU=<核号>` 指定，或 `QWEN36_CPU=inherit` 保持原绑核；跨机器性能不能直接比较。禁止并发操作同一FPGA，使用shared flock和设备占用检查。不重烧bitstream、不改系统配置。

## 工程5 GDN优化对齐：c-k-narrow（新增未提交，研究后端）

工程5 `vhk158_text24_release_20261208` 是另一台VHK158机器上完成的Qwen3.5-2B Text24研发版，交付包不含可移植C++/RTL，核心是绑定固定PDI/QDMA/valid18/T64的冻结AUX计划与板端收据。按用户授权只读取了远端缺失源码到独立本地目录，未修改远端代码。当前实现是**架构对齐**，不是工程5的bit-exact移植，不宣称复现13.733TPS或整机零模型DMA。

新增可选 `--gdn-backend c-k-narrow`：冷步建立`0x0e800000`控制区正零padding，暖步只让1个有效端口承载K-column（当前128维head共8有效端口，故为`8→1`），其他端口复用冷步零值；图仍来自`adr → infer_type → backend.build`，启动数与`c-full-stage`相同，100us保护不变。默认`numpy`方案A保持不变；首版要求`--no-mtp`和FPGA native I/O。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --no-mtp --backend fpga --gdn-backend c-k-narrow \
  --moe-backend batch --moe-prefill-groups --expert-slots 86 \
  --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_gdn_kn
```

同板8步对照的hidden/全32head state逐位一致、START相同、witness零失败，暖步DMA字节有下降；16真实token单层、grouped/serial/reset和强制拒绝回退exact。最终会话级冷padding＋连续非K control布局后，同期长生成31个token ID/EOS与c-full-stage完全一致，decode0.611vs0.596TPS（约+2.55%）、prefill0.590vs0.577TPS（约+2.29%）；单prompt结果不宣称广泛性能验收，CPU严格精度门槛仍FAIL。冷padding改为会话级一次初始化；暖步witness默认关闭，诊断可用`--gdn-kn-witness`。多head prediction/query一次F2W试验未通过同板字节/state对拍，`c-k-multihead`仅为失败实验入口，不可用于验收，详见 **GDN_KM_FAILURE_LOG.md**。部署需带`generated_gdn_kn/`及新runtime源。`KN_REPORT.json`把GDN控制DMA、resident权重和专家读写分开记账；详细架构、验证命令、失败保留和未完成项见 **GDN_KN_ALIGNMENT.md**。

## c-k-narrow 后续对齐：CSR burst 与控制模板（新增未提交）

`q36_kn_read`/`q36_kn_outer` 的 F2W 已由 Compiler `csb_burst=True` 生成 `CSB_Write_Burst_16(130,...)`，HAL 用一次 native 入口完成130..145共16个MMIO寄存器写，启动计数与100us保护不变；不用会被XDMA user设备拒绝的64字节`pwrite`。诊断开关 `--gdn-kn-expand-burst` 把它展开成原来16次`CSB_Write`，`tools/compare_gdn_kn_burst.py` 做同一块板、同一份生成的头、同后端的展开/合并两臂逐位对拍；`KN_REPORT.json` 增加`csr_burst`计数。

暖步host控制重排改为共享alpha广播模板：每个`q36_kn_recurrent`每次只做32次`q36_half(alpha)`（原为约52万次），warm非K端口只写实际传输的连续非K区，不再清整块K区。`tests/test_gdn_kn_pack.py`用native旧循环诊断参考逐字节验证冷/暖、8个端口的控制图像，并校验burst桥契约；`tools/verify_gdn_kn.py`已把新单测和`board_burst_ab`加入回归。

```bash
python3 -I tests/test_gdn_kn_pack.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_kn_burst.py --tokens 8 --output evidence/my_kn_burst_ab.json
```

本轮只有主机侧验证通过（`evidence/gdn_align_host_v2/SUMMARY.json`、`evidence/gdn_align_kn_host_v2/SUMMARY.json`、Compiler standalone）；本机当前无`/dev/xdma0_*`且未加载xdma模块，**板级A/B和性能结论尚未产生**。早期`evidence/gdn_burst_exact_*`记录的是修复前"CSB burst short write"失败，不覆盖为本轮结果。host pack微测在本机约1.07–2.16x波动（受内存带宽/CPU状态影响），不是整网提速结论；仍为research-only，不设默认、不自动提交。

## 剩余GDN对齐评估与第四波（新增未提交）

按用户要求先评估 MoE vs dense/AUX 的可移植性，再只做不依赖AUX的部分，详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md**：工程5是 dense 2B + QDMA + `port_stride=1<<30`（32GiB窗）+ 冻结PDI/ELF/AUX；本模型是 MoE 35B-A3B + XDMA + `PORT_STRIDE=1<<28`（8GiB窗），量化权重16.89GiB（routed experts 15.94GiB）已超整窗2.1倍，常驻Embedding表所需局部地址 `0x1d000000` 也超每口256MiB。**因此整机零模型DMA、联合冷载、R139/AUX descriptor、R40常驻Embedding行、固定T64 AUX prefill 都不做**，MoE必须继续流式加载专家。

已实现：① 会话级 zero padding + 窄端口（工程5 位置18供零/A/B N32 的等价），专用gate输入局部地址、写脏失效、冷witness、`zero_padding`记账；② 100us guard 差距诊断（`--start-guard-us`、`--start-guard-mode`、`tools/compare_start_guard.py`），自适应done位栅栏实测不可行；③ 第三波CSR burst板级A/B补齐。CLI另加 `--gdn-zero-narrow-off` 作同板对照，默认窄端口开启、guard固定100us不变。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_zero_padding.py --tokens 8 --output evidence/my_zero_ab.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_start_guard.py --guard 50 --tokens 8 --output evidence/my_guard_ab.json
```

同板窄端口A/B、8步exactness、16token单层、grouped/serial/reset、强制回退、CSR burst A/B全部PASS；CPU严格精度门仍FAIL。guard100/50/0 长生成31 ID/EOS一致，decode 0.647/0.899/1.359TPS，但**guard缩短仅诊断、不推广**（历史stale R1=1事故+单板单prompt不足以证明安全）。默认100us、默认A/MTP/`c-k-narrow`、100us guard与research-only标记均不变；本轮不commit/push。

## GDN对齐第五波（新增未提交）

窄读收尾：三处 host 边界由读32端口改为只读8个有效端口（`--gdn-zero-narrow-off` 可对照），新增 `narrow_read_skips` 记账；`tools/compare_gdn_dialogs.py` 做多 prompt 对话级 IDs/text/EOS 逐位与 prefill/decode 速度配对（AB/BA/ABBA），已纳入 `verify_gdn_kn.py`。主机契约/回归 PASS。

**板级验证受阻**：驱动重载后 `/dev/xdma0_user` 消失、出现 `xdma0_control`/`xdma0_bypass*`；`control` 节点的 CSR 语义不等价（实跑 `FPGA completion timeout at R1`），已撤回候选并改为明确报错，不改系统配置/bitstream。待 `xdma0_user` 恢复后跑：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_zero_padding.py --tokens 8 --output evidence/my_narrow_ab.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_dialogs.py --order AB --max-new-tokens 8 --output evidence/my_dialogs
```
详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md** 第五波。本波未commit/push。

## GDN对齐第六波（新增未提交）

`/dev/xdma0_user` 恢复后补跑第五波欠的板级验证：窄读A/B、8步exactness、2prompt×AB真实对话、全套`verify_gdn_kn.py`、ABBA配对对话，全部PASS（IDs/text/EOS逐位一致，decode约0.632–0.650TPS）。

**核实结论**：工程5 A/B N32 的 R7 `512→32` 在图级本来就是窄的——生成头 a/b 与 `qwen36_linear_2048_32.h` 均为 `CSB_Write(device, 7, 32)`；另一半冷padding+p0/p1窄写已由第四/五波等价实现，故该项不再是缺口，已加防回归契约。剩余真正未做的非AUX项收敛为常驻Embedding/R40行址、无host重排的常驻GDN链（均受8GiB窗口/16.89GiB权重限制）及VCS级位级/长上下文验收。详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md** 第六波；未commit/push。

## GDN对齐第七波（新增未提交）

`tools/compare_gdn_dialogs.py` 新增 `--same-backend`/`--guard-a`/`--guard-b`/`--context-ids`，可做纯guard对话级配对与长上下文；`verify_gdn_kn.py` 加可选 `--include-guard-diagnostics`。guard 100→50 的独立验收：c-k-narrow 2prompt×ABBA、64-token长上下文、c-full-stage ABBA 全部 IDs/text/EOS 逐位一致，速度 +35~45% 且配对内波动极小（`gdn_guard50_dialogs_abba_v2`、`gdn_guard50_long_context_v1`、`gdn_guard50_stage_abba_v1`）。默认仍**fixed/100us 不推广**（历史 stale R1=1 事故、无VCS级握手证明），报告标 `diagnostic_only`。除AUX外可移植且不动硬件时序/地址空间的对齐项已闭环，详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md** 第七波；未commit/push。

## GDN对齐第八波（新增未提交）

新增 `--start-guard-mode flush`：写 start 后做一次 MMIO 读回作 posted-write 栅栏，替代固定100us空等，仍由生成图轮询完成；支持 `compare_start_guard.py --mode flush`、`compare_gdn_dialogs.py --mode-a/--mode-b`、`verify_gdn_kn.py --include-flush-diagnostics`。同板8步、2prompt×ABBA对话、128-token长上下文、c-full-stage 后端全部 IDs/text/EOS 逐位一致，decode 约0.64→1.33~1.38 TPS（+110%），128-token prefill 0.722→1.691。**默认仍 fixed/100us，flush 只是诊断候选不推广**（无VCS级握手证明、历史stale R1=1事故、单板≤128 token）。长上下文验收由64推到128。详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md** 第八波；未commit/push。

## GDN对齐第九波（新增未提交）

`--gdn-fast-start` 显式诊断快路径（内部 flush posted-write 栅栏，默认 fixed/100us 不变）；`verify_generate_speed.py --fast-start` 做两臂长生成对照。实测 31 token IDs/EOS/text 逐位一致，decode **0.657→1.401 TPS**（2.133x）、prefill 0.633→1.269、wall 77.84→38.52s，launches/DMA/记账两臂完全相同（`evidence/generate_speed_fast_start_v1`）。192-token 长上下文对照也 PASS（prefill 0.731→1.734）。仍 diagnostic_only、不推广为默认，详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md** 第九波；未commit/push。

## GDN对齐第十波（新增未提交）

补齐 MVM CSR 合写（工程5 R65–R67 的非AUX类比）：Compiler `csb_burst` 属性生成 `CSB_Write_Burst_33`，HAL 保持同MMIO写/启动计数/guard 模式，`--gdn-kn-expand-mvm-burst` 可展开做A/B。同板8步、16token单层、fast-start长生成全部逐位一致；但**无可测提速**（1.401 vs 1.401 TPS），guard 去掉后瓶颈是设备执行/done轮询，不是host CSR写。详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md** 第十波；未commit/push。

## GDN对齐第十一波（新增未提交）

`QWEN36_ACT_TABLE=chebyshev` 可选诊断表：等波纹段内拟合，硬件表格式与默认secant不变，ACT RMS误差降41~52%。板级CPU严格门 state均值0.0204→0.0162、state最大绝对误差0.906→0.436，但**仍FAIL**（门槛0.001），同板exactness与长生成IDs/速度不变；不设默认、不放宽门槛。

归因结论：主导误差是INT4权重/FP16状态通路/NPU归约，16段ACT不是主因；现有bitstream下0.1% CPU FP32精度门槛不可达。至此除AUX外的GDN对齐到硬件极限，详见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md** 第十一波；未commit/push。

## Full attention NPU 实验路径（新增未提交，未验收）

`--attention-backend device` 走新生成的 `q36_fa_full` 图（rope/KV cache/GQA QK/softmax/AV/sigmoid门），默认仍是 `cpu` 的 numpy FullAttention。Compiler 侧图/bindings/export/standalone 测试齐全，Demo 侧 native bridge、pew 表与逐算子诊断已就位。对话能跑通（`evidence/fa_device_first_v2`），但同板对拍数值不等（`evidence/fa_device_exact_v1.json` FAIL），诊断定位到 pew 表打包和128维子头布局两个问题，**不可用于精度或性能验收**；下一步按30b参考格式对齐这两处。详见 **FULL_ATTENTION_NPU_ALIGNMENT.md**；未commit/push。

## QWEN3_LN_CPU_LAYERS 开关（新增未提交）

`QWEN3_LN_CPU_LAYERS` 默认 -1：负数表示全部 LN 走 NPU；`N>=0` 表示 decoder 层 0..N 的 LN0/LNQ/LNK/LN1 留 CPU，其余走 NPU；也可用 `--ln-cpu-layers`。Compiler 生成三张 NPU LN 图并 export 到 `generated_ln/`，Demo 的 `runtime/ln.py` + `runtime/ln_io.inc` 负责权重打包与按层选择；主机契约/回归 PASS。板级效果待板卡恢复后验证；详见 **FULL_ATTENTION_NPU_ALIGNMENT.md**。

## C++ FP32 GDN 默认（新增未提交）

`--gdn-backend` 默认 `cpp`（同精度 C++ 内核 + scratch 复用，`--gdn-backend numpy` 回退）：三轮同板配对 decode 1.984→2.065 TPS、cpu_math_s -33%，IDs/text 逐位一致；GDN 仍是 CPU FP32，不上设备。详见 **WAVE26_CPP_GDN.md**。

## 30b 式常驻专家链（新增未提交，默认开启）

`--moe-resident-chain`（默认开启，`--no-moe-resident-chain` 回退）：Compiler 生成 7 步连续 CSR 的 `generated_moe_resident/q36_moe_resident.h`，一次 native 入口只上传输入与读回最终结果，中间结果留 HBM；实测 decode 1.928→2.041 TPS、dma_calls -4.3%，IDs/text 逐位一致。仅覆盖 decode 专家链，详见 **WAVE22_RESIDENT_CHAIN.md**。

## Compiler 图地址驱动的专家链特征复用（新增未提交，默认开启）

`--moe-resident-reuse`（默认开启，`--no-moe-resident-reuse` 回退）：Compiler 从 `backend.build` 的 `model_manifest.json` 导出 `generated_feature_reuse/q36_feature_reuse.h`（router 图 `runtime0` 地址），Demo 的 7 步专家链直接复用该设备驻留特征，跳过每 decode 层 32 次重复小包上传；编译/头/manifest 三层地址校验，算术零改动。三轮配对 decode 2.069→2.164 TPS（+4.6%）、IDs/text 逐位一致、dma_calls 稳定 -28160，MTP 验收一致。部署需携带 `generated_feature_reuse/`，详见 **WAVE29_FEATURE_REUSE.md**。

## MTP 完整技术分析文档（新增未提交）

`MTP_ACCEPTANCE_DEEP_DIVE.md`：从硬件名词入门到两边 MVM 算子源码原文（Quant 脚本、Demo 桥接层、工程6 RTL）、全部实测数据、误差累积机制、解决方案与可行性评级。适合详细研究；本轮未改生产代码。

## MTP 接受率诊断（新增未提交）

大样本 231 drafts：39.8%、逐位 52.6%/27.0%、平均 1.797，对照量化服务器 72.6%/82.8%/62.4%/2.45。隔离实验证明 MTP 层算术与 attention backend 都不是主因；根因是真实 INT4 主模型 hidden 偏离 MTP 伪量化校准分布，需在量化服务器侧重新校准。本工程补了逐位统计、大样本工具、自适应草稿步数诊断开关与 `DeviceFullAttention` checkpoint 修复（`--mtp-verify batch` 不再崩），均未推广为默认。详见 **WAVE21_MTP_ACCEPTANCE.md**。

## 缓存策略 A/B 与 per-layer 槽池（新增未提交）

`tools/compare_cache_policy.py` 六臂同板对照显示策略/horizon 不改 miss（3445~3449）、IDs/text 全一致；`--expert-cache-pool`（默认关闭）按层热点重分配槽位，同板 PASS 但 miss 几乎不变，保留为 RESEARCH_ONLY 可选能力。详见 **WAVE20_CACHE_POOL.md**。

## 专家 I/O 分类计时（新增未提交）

`run.json` 增 `io_breakdown`，`tools/profile_expert_io.py` 输出 DMA 分类耗时；实测瓶颈为专家记录 H2C 8.001s(42.1%) 与小 DMA 调用开销(约50%)，SSD preadv 仅 0.549s。小 DMA 合批方案经三次同板 A/B 失败后已撤回。详见 **WAVE19_EXPERT_IO.md**。

## MoE 对齐第十七次（新增未提交）

逐槽缓存校验（`--expert-cache-verify-limit`、`tools/verify_expert_cache.py`）、NPU ACT/MUL 图（`--moe-npu-act`，30b `ops->act`/`elem_mul` 类比）、merge 图改 host 精确 sigmoid 广播并覆盖 prefill（`--moe-npu-merge`）。三条实验路径默认关闭、板级 A/B 与长生成 ID/text 均与默认基线一致；核对结论：30b 的 top8 选择也在 host，跨 block 常驻/FAST_MoE 依赖 per-slot 静态地址计划不做。详见 **WAVE17_MOE_ALIGNMENT.md**。

## GDN 对齐收口：逐窗审计与代际票据（新增未提交）

`kn_zero_witness` 按 32B HBM 行逐窗计数，新增 `witness_windows`/`witness_failed_windows` 记账（板级 11264 窗与 801792 窗均 0 失败）；`Decoder` 增 GDN/KV 时序代际票据，`runtime/ticket_audit.py` 按层核对 chronology，`run.json`/`KN_REPORT.json` 记 `gdn_tickets`。纯 host 记账，不改算术、DMA、调度或默认值。细节 **WAVE15_ALIGNMENT.md**。

## 启动栅栏与审计 3/4/5 项（新增未提交）

默认启动栅栏已改为 `flush`（写 start 后 MMIO 读回作 posted-write fence），与工程5的"无每次 start 固定空等"启动节奏对齐；工程5靠 QDMA/AUX 完成栅栏（R65-67/R73/R64），没有同名开关。`--start-guard-mode fixed` 是 100us 回退，`tools/probe_start_fence.py` 是部署前板级自检。同条件长生成 decode 1.322 → 1.754 TPS、prefill 1.209 → 1.457 TPS，ID/EOS/text 逐位一致；无 VCS/RTL 级握手证明，证据限单板 ≤192 token。`--moe-npu-merge` 把 MoE 的 `hidden+routed+shared*sigmoid(scalar)` 放到生成图（同板 A/B PASS、末 token 有差异、默认关闭）。第3项最大边界已在 `c-full-stage`/`c-k-narrow` 单图融合，剩余边界受 layout 算子限制；第4项两条候选路径均 `proven=false`，累积 KV gap 未变。按用户授权拷入 30b per-slot 地址计划与 cache 布局实测后，第3/4项仍未完成（5条修复路径均 `proven=false`，生产桥保持已验证路径），详见 **WAVE14_ALIGNMENT.md** 与 **GDN_NPU_OFFLOAD_AUDIT.md**。

## 第3节三项 CPU 算术 NPU 化（新增未提交，RESEARCH_ONLY）

`--fa-npu-offload` 把 NPU attention mixer 剩下的三项 host 算术搬到生成的 `backend.build` 图：Q/K per-head RMSNorm（512宽零pad行 + `logical_channels=256`）、analytic partial-RoPE64（`rope_qwen` + 解析 `[cos64|sin64]` pew 表 + qwen 配对重排）、sigmoid 输出门（8192通道 `activate` + `mul`）。Compiler `script/only_hbm/qwen36_fa_offload.py` 生成五张图到 `output_fa_offload/`，需随 `generated_fa_offload/` 部署；`runtime/fa_offload.py` 与 `runtime/fa_offload_io.inc` 只做确定性格式准备/上传/绑定/读回。默认关闭，不改变已验证基线。

```bash
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --no-mtp --backend fpga --fa-npu-offload --moe-backend batch --moe-prefill-groups \
 --expert-slots 86 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
 --max-new-tokens 64 --output runs/my_fa_offload
```

同板数值探针 `tools/probe_fa_rope.py`/`tools/probe_fa_offload.py` 与 A/B `tools/compare_fa_offload.py` 已纳入 `tools/verify_gdn_kn.py`；norm/rope/gate 相对 L2 约 0.0059/0.0005/0.0039，offload 与 host 精度路径每步约 0.00389。短对话 8 个 ID/text 与关闭时逐位一致；64-token 长生成两臂 24 个 ID/EOS/text 完全一致。本机短对话 decode 1.128 vs 1.278 TPS、prefill 1.027 vs 1.119 TPS；长生成 decode 1.193 vs 1.322 TPS、prefill 1.157 vs 1.209 TPS（**不宣称提速**，面向低配 CPU 板卡减少 host 算术）。累积 KV cache gap、`QWEN3_LN_CPU_LAYERS=30` 精度配置、100us guard 均不变；完整证据与优先级见 **GDN_NPU_OFFLOAD_AUDIT.md** 3D 节。

## MTP预测与开关（新增未提交）

默认MTP开启，每轮最多2个草稿，`--mtp-steps 1..8`可配置；`--no-mtp`完全关闭，普通greedy不加载MTP资产。MTP是实际量化FC＋full-attention/MoE预测层，共享本地embedding/LMhead；草稿必须由主模型校验，不直接输出。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend numpy --moe-backend batch --moe-prefill-groups \
 --expert-slots 85 --mtp-steps 2 --fpga-wait-seconds 120 \
 --prompt '你好，请用一句话介绍自己。' --max-new-tokens 32 --output runs/my_mtp
```

MTP开启当前缓存上限85，关闭可86；不静默降槽数。默认`--mtp-verify serial`使用原greedy决策，首拒绝立即停止。实验`--mtp-verify batch`保留全部candidatehidden、多行LMhead读取每行Argmax，拒绝后恢复GDN/history/KV并重放接受输入。1/2/3/9行LN/head验证通过，批量模式数值/性能需独立验收，不默认。

**MTP目前没有提速**：同介绍prompt关闭1.437TPS、默认2草稿serial1.286TPS，27个输出ID相同，接受率约43%。1/3步另一prompt输出前缀一致，强制拒绝numpy/cpp/FPGAstate回退验证通过。可关闭此功能使用更快的普通greedy；原C精度问题仍存在。

部署需带 `assets/mtp/`（本地778矩阵、7norm、独立专家pack）和 `generated_mtp/`，目标机器重建HAL，无Quant/模型/Compiler依赖。缺资产会在设备打开前提示导入工具或关闭开关。CPU/Python-I/O请`--no-mtp`；MTP已验证GDN组合限定numpy/cpp/c-full-stage，其余组合明确拒绝。完整逻辑、失败证据、计时口径见 **MTP_DEVELOPMENT_LOG.md**。

历史GDN/MoE速度命令均是在MTP关闭时测得：复测时加`--no-mtp`以保持同条件，不能将草稿额外工作混入那些基线。

## 真正的旧式编译链对接

开发端 Compiler 使用 `adr` 算子图 → `infer_type` → `backend.build`。

Demo `generated/`中的每个子图头包含 `hbm*`、`runtime*`、参数装载、CSR step和`model_run()`。HAL调用这些真实函数，不解释JSON节点、不使用LayerGraph/callback。

- GDN输入：一次子图连续运行QKV、Z、a、b，然后CPU GDN核心。
- Full attention输入：一次子图连续运行Q/gate、K、V，然后CPU attention核心。
- Routed/shared expert：一次gate/up子图，CPU SiLU乘法，再运行down子图。
- out、router和LM head tiles：独立MVM子图。

`model_manifest.json`只描述backend分配的地址与形状，不是第二套模型调度语言。host模型流程在 `runtime/model.py`，CPU数学在 `runtime/cpu_math.py`。

动态权重装载使用runtime的signed-INT4 pack布局和直接DMA，按manifest绑定地址。头文件保留旧式文件load函数；当前HAL不调用文件装载，若误调用会明确报错，不静默跳过。

## 准备/更新部署数据（开发机器操作，已完成）

下列操作是显式的一次性数据导入，不是成品运行依赖：

```bash
python3 -I tools/prepare_assets.py \
  --quant /path/to/all_weights --model /path/to/original-model
```

只读来源，将compact HBM权重、scales、norm、embedding、GDN小参数和tokenizer写到本工程 `assets/`。源工程不修改。已有完整manifest时拒绝覆盖；更新资产请用 `--output` 指定新目录，验收后再替换部署目录。LM head按tile处理，不整体加载巨型权重。原模型许可证原文保留在assets。

Compiler更新时，由开发端 `compiler/export_demo.py --demo ...`显式复制新头，随后Demo本地build；部署端不需要Compiler。

## MoE优化与速度输出

已将非routed权重（包含每层shared expert、router和完整LM head）常驻HBM；routed expert使用每层默认24槽+8个全局staging槽，默认decay-LFU，支持LRU/LFU/window-LFU。完整gate/up/down专家记录从本工程SSD indexed pack按需preadv读取，合并连续专家和连续HBM目标，复用对齐DMA buffer。Shared expert不参与top8或淘汰，每token都会执行。

默认prefill按层/专家聚合；GDN/KV保持token顺序，合并保持原top8累加顺序。`--serial-prefill`可切回同缓存策略的token串行对照。

```bash
python3 -I tools/generate.py --backend fpga --expert-slots 24 \
  --cache-policy decay_lfu --cache-horizon 16 --prefill-chunk 32 \
  --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 --output runs/my_moe_check
```

CLI和`PERFORMANCE.txt`分别打印prefill、decode速度和耗时，均三位小数。decode只统计反馈decoder+LM head，首token单独统计TTFT；JSON保留完整精度。专家hit/miss、淘汰、bypass、读取/DMA台账见run.json和expert_cache.json。

详细分工、数据量、验收与限制见 **MOE_OPTIMIZATIONS.md**。

### MoE特征DMA提速（用户已提交batch基线）

`--moe-backend batch`将top8+shared的gate/up和down特征DMA合并，decode输入只上传一次；原CPU SiLU、projection缩放/FP16舍入、FP32 routing weight和rank累加不变。原路径 `--moe-backend serial`仍默认，方便对照；batch必须FPGA native I/O，与`--fused-experts`互斥。Grouped prefill同专家多个token也批量处理，但MVM仍T1。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend numpy --moe-backend batch --expert-slots 86 \
 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
 --max-new-tokens 64 --output runs/my_moe_batch
```

最终同prompt实测serial decode0.659TPS，batch1.364TPS（约2.07倍），prefill0.599→0.956TPS；27个生成ID完全一致。第二个prompt decode0.650→1.323TPS（约2.03倍），32ID一致。微测和四层prefill/state/followdecode逐位一致，不是广泛CPU模型精度保证。这组速度是已提交精确batch路径，不包括下述实验BN/设备累加，不宣称与旧3TPS执行链全部对齐。历史日志及复测见 **MOE_SPEEDUP_LOG.md**。

### 剩余MoE优化对齐（新增未提交）

推荐 `--moe-backend batch --moe-prefill-groups`：跨同时驻留的不同专家合并prefill任务，保留cache消费者先执行、原rank贡献索引、FP32累加。两个prompt生成ID相同；四层hidden/state/routes/followdecode逐位一致。介绍prefill约1.341TPS、第二prompt1.270TPS；decode链未改，实测约1.393/1.362TPS，不宣称该选项直接提升decode。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend numpy --moe-backend batch --moe-prefill-groups \
 --expert-slots 86 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
 --max-new-tokens 64 --output runs/my_moe_groups
```

新增 `--moe-backend device` 对齐旧版down BN路由表、设备Top8累加。FP16权重/累加不是exact batch；微测0.106%–0.278%、单层16真实tokenhidden最大0.208%，短聊天ID一致，但steady微测更慢，整网速度与batch接近，**不推荐替换精确batch**。device暂用token-serial prefill保持同一近似算术，不能与prefill-groups合用。两路径cache/资产/默认值不变。

Compiler新增 `qwen36_moe_device_sum.py`输出真实add图并导出Demo/generated_moe。目标机器需保留generated_moe和本地新源码、重建HAL。完整对照/失败证据和待对齐项见 **MOE_REMAINING_ALIGNMENT.md**；本轮不commit/push。

## 方案A提速（本地未提交）

方案B已归档并回退A。分析见 `SCHEME_B_PERFORMANCE_ANALYSIS.md`；逐项优化/计时/对拍见 `A_OPTIMIZATION_LOG.md`。

默认使用C++32port DMA/FP16pack，取消逐输出清零，LMhead连续执行读取硬件R40argmax。`--python-io`保留原DMA诊断路径；`--debug-clear`启用输出清零；`--full-logits`保留CPUargmax和top5诊断（正常硬件argmax没有读取top5）。

`--expert-slots N`表示**每个decoder层保留N个完整routed专家缓存槽**，不是每token执行N个专家。每token仍top8，shared expert另行常驻。默认24、当前预算最大86；40层各有独立配额，另留8个全局staging槽。超预算明确拒绝。`--cache-policy lru|lfu|window_lfu|decay_lfu`、`--cache-horizon`可配置。

### FPGA正在被其他进程使用

`BlockingIOError: [Errno 11]`若发生在flock阶段，表示另一任务持有xdma0锁，尚未运行NPU，也与专家槽数无关。已改为显示内核真实持锁PID/命令，不使用锁文件内可能陈旧的PID判断。

可用 `--fpga-wait-seconds 600` 最多等600秒；默认0立即报告占用。如果旧Qwen3程序持续重复测试，新Demo可能一直拿不到锁，需要先让该任务正常结束。不要删除 `/tmp/moe_flow_xdma0.lock` 或绕过互斥，否则两个独立锁inode可能允许同时访问板卡。

示例（使用新输出目录）：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --backend fpga --expert-slots 86 --cache-policy decay_lfu --fpga-wait-seconds 600 \
  --prompt '你好，请用一句话介绍自己。' --max-new-tokens 64 --output runs/junyi-a-opt-1
```

已失败的run目录保留错误记录，不会覆盖。重新运行请选择新的输出目录。

安全推荐验证：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py --backend fpga --expert-slots 86 --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 --output runs/my_safe_a
```

可选 `--fused-experts` 把gate/up->SiLU->mul->down串联NPU，使用分段SiLU近似，有限对拍通过但不默认开启。最终100usguard测得安全24cachedecode0.547TPS、安全86cache0.637TPS、fused86cache0.867TPS。三组短聊天8ID一致，不是广泛精度保证，不承诺旧3TPS。

新增nativeFP16和cachecapacity单元测试、hardwareargmax/fusedexpert微测试及native/Python exact对拍工具。首次短guard对拍失败保留；加长guard后15case逐位一致。

## 完整方案C与C++对照（未提交，实验后端）

用户已验证提交A（约0.662TPS）。**完整C的GDN算术执行路径已经实现，但严格真实输入精度和提速目标未通过；不替换默认A。**

- `--gdn-backend numpy`：默认已验证A，CPU FP32 GDN。
- `--gdn-backend cpp`：相同CPU FP32 GDN的C++实现，不是纯C++整网；微测较快，整网未证明显著提速。
- `--gdn-backend c-hybrid`：NPU卷积/状态，CPU精确非线性与norm，作为数值定位对照。
- **`--gdn-backend c-full`**：GDN卷积、SiLU、Q/K L2Norm、beta/decay、完整状态递推和gatednorm均NPU执行，FP16 HBM状态/history；host做布局、广播、幂次缩放和调度，仍有host中间传输。不静默回退CPU状态计算。
- `c1`/`c1-fused`：早期输出门控试验保留，CPUstate；c1-fused因扩展out权重cache上限79。完整c-full当前cache上限仍86。

完整C运行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --backend fpga --gdn-backend c-full --expert-slots 86 --cache-policy decay_lfu \
  --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_full_c
```

移除gdn-backend参数就是默认A。C32步合成sequence通过3%门槛；16个真实输入单层state最大约2.72%，未通过原0.1%state门槛，路由改变，返回FAIL；C长生成max64实际31token后EOS，与A27token不完全一致。最终运行安全检查后Cdecode约0.312TPS，A对照约0.655TPS，**当前不是性能升级**。

C使用16段激活近似、epsilon常量通道、FP16状态和固定state倍率；输入越界明确报错，未实现自适应state rescale，内部MACoverflow/长上下文没有普遍保证。状态所有权、reset、headerfingerprint和同FPGAgrouped/serial回归已验证。

迁移需保留Demo本地generated_c/generated_c1及新runtime源码，目标机器build，无Compiler/旧工程运行依赖。更完整的算子划分、失败证据、精度门槛和一次性验证见 **C_DEVELOPMENT_LOG.md**。用户验证前不commit/push。

## GDN阶段合批提速（新增未提交）

`--gdn-backend c-full-stage` 保留完整C的NPU算术，按阶段合并32head EW，conv→SiLU设备直连，并只传128维head有效8port控制数据。没有切回A、没有取消100us保护、没有裁剪state维度。原 `c-full`仍保留，默认仍numpy。

32步synthetic输出/state与原C逐位一致，四层grouped/serial/reset通过。完整GDN核心339→215START，稳定56.4→33.0ms/层/token；整网同条件原Cdecode0.422→stage0.592TPS（约40%提升），prefill0.413→0.575TPS，31生成ID逐位一致。16真实token单层hidden/state/routes与原Cexact。CPU严格数值复测仍FAIL（原C误差不变），不替换更快的A。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend c-full-stage --moe-backend batch --moe-prefill-groups \
 --expert-slots 86 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
 --max-new-tokens 32 --output runs/my_gdn_stage
```

同条件原C对照改 `--gdn-backend c-full`，A对照改numpy，勿混淆。另有c-hybrid-stage定位对照（NPUstate/CPU精确非线性）。迁移必须带generated_gdn_fast及新runtime文件，在本地build；不依赖Compiler/参考工程。

参考Qwen3.5包是Native16模拟器、16head有效64维，与本模型32head128维/32port不同；本轮没有定位用户5TPS的实际FPGA执行证据，不声称直接移植那条性能链。详细逻辑、限制、证据见 **GDN_SPEEDUP_LOG.md**。

## 验证

完整C一键验证（会保留所有失败；当前严格真实输入项预期FAIL，整体返回非零）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/verify_full_c.py --output runs/my_c_verification
```

加 `--skip-board` 仅运行主机/迁移检查。运行目录必须不存在。发现FPGA忙会停止后续板测；不无限重试。

```bash
python3 -I tests/test_cpu_math.py
python3 -I tests/test_layout.py
python3 -I tests/test_compiled_schedule.py
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_deployment.py
OPENBLAS_NUM_THREADS=1 python3 -I tools/test_fpga_mvm.py \
  --real --output evidence/my_mvm.json
OPENBLAS_NUM_THREADS=1 python3 -I tools/compare_layers.py \
  --layers 0,1,2,3 --tokens 108386,3837 --output evidence/my_four_layers.json
```

独立部署测试复制本地源和资产到新目录，不带build，重建HAL并禁止读取其他工程，然后运行CPU单层。测试中的hardlink是节省磁盘的本地测试手段，**不是部署软链接依赖**；成品复制得到同样字节。无真实异机FPGA验证，不保证其他驱动/bitstream直接兼容。

## 当前验收结果

- 新backend头三组FPGA合成MVM通过。
- 新多输出GDN + MoE子图两token单层对拍通过。
- 40层、19-token聊天输入生成8token：`你好！我是通义千问，`，与本地量化CPU参考一致。
- 四层第二token layer3仍约13.17% relative-L2，超过10%门槛，且一个route expert不同。**失败保留，精度未全通过。**
- 原始token smoke历史差异未解决。
- MoE优化已补齐并测试：shared/non-routed常驻、完整专家cache、decay-LFU/staging、preadv/DMA合并、buffer复用、grouped prefill。NPU单次子图仍token=1，未实现batch MVM或异步预取；短聊天不是长序列/广泛质量验收。
- A已由用户验证并提交；B归档。完整C的GDN算术功能实现和端到端运行已完成，严格真实输入精度/提速未通过升级准入。新改动未提交，不替换默认A；总报告见evidence/c_full_final_report_v1.json。

原LayerGraph实现、旧产物及旧测试证据保存在archive/evidence/runs，正式build不引用。不要将归档中的说明当成当前部署步骤。

完整进度见 `PROGRESS.md`。
