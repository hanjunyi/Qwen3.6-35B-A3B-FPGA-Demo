<!-- Created by hanjunyi -->
# 工程5 GDN优化对齐：K-narrow staged C（未提交，研究后端）

日期：2026-12-08。用户已保存MTP分析到 `MTP_ACCEPTANCE_ANALYSIS.md`，并要求优先对齐工程5 `vhk158_text24_release_20261208` 的GDN优化；工程5是在另一台VHK158机器上完成、再拷贝到本机的Qwen3.5-2B Text24研发版。用户随后手工拷贝了 `vhk158_decode_last_hot_zero_20261208` 的decode实现；只读核对发现仍缺9个C++头、K-narrow试验源码/计划及通用构建链，因此按授权从另一台机器只读取所需源码到独立的本地目录，远端没有写入或执行脚本。

## 结论

本轮实现```--gdn-backend c-k-narrow``可选后端，是**架构对齐**，不是工程5的bit-exact移植，也不宣称复现其13.733 token/s、valid18/T64固定输入、288个R139补丁、10,582 launches/331 AUX groups或整机零模型DMA。默认 `numpy` 方案A、MTP默认2草稿与`--no-mtp`，MoE batch/groups，以及原 `c-full`/`c-full-stage` 路径均保留。

工程5关键事实（来自工程5 HANDOFF/REPORT、拷贝的K-narrow源码与远端补齐头）：
- 冷位置18写回提供正零padding；位置19–36把18层GDN×16 heads的288条K搬运R139从32改成1；
- 暖步启动数与AUX组数不变；只减少K搬运跨度、AXI读写和直发Span；
- 固定PDI/QDMA、valid18/T64、24层/16 heads/64有效dim、封存ELF和冻结四端口AUX计划；
- 本机补齐源码确认R139是AUX描述符宽度字段，K-narrow试验证据来自冻结计划与同板A/B，而非可移植C++实现。

## 可迁移模式与当前实现

| 工程5 | 当前Qwen3.6实现 | 明确未移植 |
|---|---|---|
| 一次联合冷载，权重/State/Conv/KV原址交接 | 本会话一次冷步建立`0x0e800000`控制区正零padding；权重仍由`FPGALinear` setup常驻，State/Conv history沿用`0x0f000000`双bank | 不导入封存ELF/PDI/AUX二进制，不跨进程假定HBM代际 |
| 288个K搬运R139 `32→1` | 128维head由8个有效端口承载；暖步只让port0传K-column，其他7个有效端口和24个padding端口复用冷步正零 | 不修改AUX descriptor、不写R139、不复制冻结计划；比例是`8→1`而非`32→1` |
| 位置19–36暖步 | 每个backend实例从`kn_position>=1`进入暖步，reset/rollback强制回到冷步并递增generation | 不固定valid18/T64或绝对位置 |
| 启动/组数不变 | 复用`q36_kn_*`六张真实backend.build图，recurrence仍196 START、全GDN215 START，与`c-full-stage`相同 | 不引入AUX组调度或手写CSR |
| 0模型数据H2C/C2H | 用`KN_REPORT.json`把GDN控制DMA、resident权重、专家读写分开记账 | 不宣称整机零模型DMA；routed experts仍按策略加载 |
| 同板AB/BA与窗口逐位验收 | `tools/compare_gdn_kn.py`同板比较输出/state/START/DMA，冷/暖padding witness读回检查 | 不照搬13.733TPS或工程5正式配对样本 |

## 实现结构

### Compiler
`Compiler/script/only_hbm/qwen36_gdn_kn_stage.py` 复用 `compile_graph` 的 `adr → infer_type → backend.build → get_source` 主线，生成`output_gdn_kn/`六张图和`bindings_gdn_kn.h`、`manifest_gdn_kn.json`。图表达式与`qwen36_gdn_stage_batch.py`相同，命名空间改为`q36_kn_*`避免与`generated_gdn_fast`静态符号冲突。`compiler/export_demo.py`显式复制到Demo `generated_gdn_kn/`；`compiler/project.py`和导出脚本拒绝向工程5/拷贝decode目录写产物。

### Demo native 与 runtime
- `runtime/native_io.inc`：新增`kn_padding_ready/kn_phase/kn_generation`、六项`q36_kn_stats`计数和显式buffer偏移的`transfer_at`；原`transfer`、`q36_io_stats`不变。
- `runtime/gdn_kn_io.inc`：冷步32端口写+0.0 FP16并读回K-column抽样零窗；暖步port0写完整control，port1–7只写末尾K-column之前的连续非K区，port8–31不再写。`--gdn-kn-witness`或`compare_gdn_kn.py --witness`才额外读回被跳过区域；任何非零bit立即失败并poison会话。设备启动全部调用`q36_kn_*_bind`生成的`model_run`，100us guard不变。
- `runtime/gdn_kn.py`：`verify_kn_manifest()`校验schema/header SHA/边界/地址；`KStageFullGDN(FullDeviceGDN)`保留generated_c数值图，用`q36_kn_recurrent`和`q36_kn_conv_silu_io`替换两个入口。冷/暖phase、reset和snapshot/restore extra状态由generation控制，避免恢复后复用脏padding。
- `runtime/state_checkpoint.py`：增加`device_with_extra`分支，先恢复原FP16 state bytes/position/bank/ring，再恢复K-narrow generation/position并强制冷补零。
- `runtime/model.py`与`tools/generate.py`：新增`c-k-narrow`选择、开板前manifest验证、research-only警告、`gdn_kn`/`KN_REPORT.json`报告。首版要求`--no-mtp`、FPGA native I/O、serial/batch MoE；拒绝CPU/Python-I/O/approx fused或device MoE组合。

### HBM 与生命周期
- State：`0x0f000000+layer*0x42000`，40层，两bank各32 heads×4096B，3个conv history帧；与C/stage共享布局。
- Control：`0x0e800000`，每port `0x44000`：alpha `0..0x20000`，value/key/beta/query `0x20000..0x24000`，K-column `0x24000..0x44000`。非K字段连续，暖步port1–7只需一次`0x24000` H2C；图中binding地址按同一偏移传递。
- EW scratch：decay`0x0e600000`、outer`0x0e620000`、prediction`0x0e640000`、delta`0x0e641000`、y`0x0e642000`；动态权重`0x0ef00000`；MoE/MTP区域不变。
- 有效端口0–7对应128 channels×16 lanes；冷padding覆盖32 ports。暖步只写port0的K-column lane0值，其余lane和port保持冷步正零。
- `c_state_io.inc`/`gdn_stage_io.inc`写同控制区时会清除`kn_padding_ready`；K-narrow reset/rollback通过`q36_kn_set_phase(...,cold_required=1)`递增generation并强制下次冷补零。

## 使用

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --no-mtp --backend fpga --gdn-backend c-k-narrow \
  --moe-backend batch --moe-prefill-groups --expert-slots 86 \
  --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_gdn_kn
```

`--no-mtp`必须显式指定；默认MTP开启且`numpy`为默认GDN。历史MoE/GDN/MTP测速命令也加`--no-mtp`以保持同条件。

## 验证

```bash
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_gdn_kn.py
OPENBLAS_NUM_THREADS=1 python3 -I ../Qwen3.6-35B-A3B-Compiler/tests/test_gdn_kn_standalone.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_kn.py --tokens 32 --output evidence/my_gdn_kn_exact.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_stage_layer.py --kn --tokens 16 --output evidence/my_gdn_kn_layer.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/verify_c_execution.py --backend c-k-narrow --output evidence/my_gdn_kn_execution.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_c1_layer.py --gdn-backend c-k-narrow --tokens 16 --output evidence/my_gdn_kn_cpu_accuracy.json
```

`compare_c1_layer.py`是CPU严格精度门槛，C-family原有state约2.72%失败保持不变，不得用同板exactness冒充模型精度通过。板级工具使用已有共享锁和有限等待；若板卡忙则停止，不重试、不kill他人进程、不删除或绕过锁。`KN_REPORT.json`与`SUMMARY.json`明确标注`architecture_alignment=true`、`bit_exact_engineering5_port=false`、`zero_model_dma_claim=false`、`production_promoted=false`。

## 本轮验证结果

- 主机回归、独立Compiler重建、Demo迁移构建：`evidence/gdn_kn_final_host_v2/SUMMARY.json`全部PASS；Compiler `test_gdn_kn_standalone.py`及A/C/stage/MTP standalone均PASS。
- 同板`compare_gdn_kn.py` 8步：`evidence/gdn_kn_final_exact_v1.json` PASS，hidden/全32head state逐位一致、START相同、`cold_calls=1`、`warm_calls=7`、`witness_failures=0`；暖步DMA字节不同程度下降。
- 16真实token单层：`evidence/gdn_kn_final_layer_v1.json` PASS，hidden/state/routes全部exact；grouped/serial/follow decode/reset：`evidence/gdn_kn_final_execution_v1.json` PASS。
- 强制拒绝MTP batch rollback：`evidence/gdn_kn_final_rollback_v2.json` PASS，emitted ID、模型state和next hidden逐位一致；回退时generation作为会话epoch不参与模型state相等判断。
- CPU严格精度：`evidence/gdn_kn_final_cpu_accuracy_v1.json` FAIL，与原C-family同量级误差（hidden最大约4.96%、state约2.72%，门槛state0.1%），保留证据不放宽。
- 曾暴露并修复的生命周期bug：`KStageFullGDN`初始化时父类先调用reset，以及restore后`cold_required`与warm phase冲突；两次失败证据与设计均保留，不静默回退。

- 同期长生成：`runs/gdn_kn_contiguous_long_v1`与`runs/gdn_stage_contemporary_long_v1`同prompt、同`--no-mtp`、同MoE/slot选项；均31 token后EOS，**生成ID完全一致**。K-narrow decode0.611TPS、prefill0.590TPS；stage decode0.596TPS、prefill0.577TPS，decode约+2.55%、prefill约+2.29%。`KN_REPORT.json`记录会话级一次冷步、1469次暖步、witness零失败及resident/expert权重DMA分账。这是单prompt同条件对照，不宣称广泛性能验收或工程5 13.733TPS对齐。

这些结果支持“冷/暖控制搬运与现有C数值边界逐位兼容”，**不支持**宣称工程5的13.733TPS、整机零模型DMA或广泛CPU模型精度通过。

## 后续会话级优化

- 冷padding改为板级会话共享：所有30个GDN层共用`kn_padding_ready/generation`，reset/rollback或其它C后端写同控制区时失效，之后第一次K-narrow调用冷初始化一次；不再每层各做一次32端口清零。`--gdn-kn-witness`和`compare_gdn_kn.py --witness`才在暖步额外读回padding窗口，默认稳态关闭。
- 非K控制字段改为连续布局：alpha`0..0x20000`，value/key/beta/query`0x20000..0x24000`，K-column`0x24000..0x44000`；暖步port1–7只需一次`0x24000` H2C，port0写完整control。图binding地址同步使用新偏移，生成图形状/Compiler头不变。
- 验证：`evidence/gdn_kn_contiguous_host_v1/SUMMARY.json`主机回归PASS；`gdn_kn_contiguous_witness_v1.json`与`gdn_kn_contiguous_fast_v1.json`同板8步hidden/stateexact、START相同、witness零失败、cold_calls=1。带witness 7964 DMA calls/147,479,040 B，不带witness7908 calls/147,249,664 B；相较上一版分离布局不带witness的7957 calls进一步减少49次。连续布局16token单层、grouped/serial/reset、强制拒绝回退均PASS。
- 最终长生成`runs/gdn_kn_contiguous_long_v1`：31token后EOS，prefill0.590TPS、decode0.611TPS，cold_calls=1、warm_calls=1469、witness_failures=0；`KN_REPORT.json`分账GDN控制/模型权重/专家读写。CPU严格精度仍FAIL，证据`evidence/gdn_kn_contiguous_cpu_accuracy_v1.json`。

## 后续对齐：CSR burst 与共享控制模板（2026-12-09，未提交）

工程5的K-narrow本质是缩窄搬运跨度、减少AXI/CSR开销；在保持已验证`8→1`控制布局、196 recurrent START和100us guard不变的前提下，本轮做两项host侧对齐：

1. **F2W CSR合并**：Compiler `qwen36_gdn_kn_stage.py` 给 `q36_kn_read`/`q36_kn_outer` 的 `vcache2hbm` 加 `csb_burst=True`，仍走 `adr → infer_type → backend.build → get_source`，生成 `CSB_Write_Burst_16(130, ...)`（130..145共16字）。`runtime/fpga_hal.cpp` 用一次native入口做16个volatile MMIO寄存器写，启动计数、100us guard与 `CSB_Write(reg145)` 相同；早期尝试64字节 `pwrite` 被XDMA user设备拒绝（"CSB burst short write"，`evidence/gdn_burst_exact_*`），故明确不用pwrite。`Q36ActiveDevice` 在 `q36_kn_recurrent`/实验`q36_km_recurrent`/F2W probe 内设置活动设备，burst函数校验`base==130`且设备存在，否则立即失败。
2. **共享alpha广播模板**：`q36_kn_pack_control` 每次recurrent把32个alpha各转一次FP16，再`fill_n`填充每head的2048个half槽，8个端口复用同一模板；cold/K端口写完整控制，warm其它端口只写实际传输的连续非K `0x24000`。旧循环保留为 `q36_kn_pack_control_reference`，仅供主机诊断，推理路径不调用。

诊断与记账：
- `q36_set_csb_burst`/`FPGA.set_csb_burst` + `--gdn-kn-expand-burst` 把burst展开成精确的16次`CSB_Write`（原生成形式），`tools/compare_gdn_kn_burst.py` 在同一块板、同一份头、同后端做展开/合并两臂hidden/state/START逐位对拍并分别记录DMA/CSR时间；`verify_gdn_kn.py` 增加 `board_burst_ab` 步骤。
- `q36_csr_stats`/`FPGA.csr_stats()` 记录coalesced/expanded burst次数，写入`KN_REPORT.json`的`csr_burst`字段，与GDN控制DMA、resident权重、专家读写分账并列。
- `tests/test_gdn_kn_pack.py` 逐字节验证8端口×冷/暖的控制图像与旧循环一致、warm非K端口的host K区不被重写、alpha广播/K列布局，以及burst桥/ABI/CLI契约；`verify_full_c.py`与`verify_gdn_kn.py`已纳入该单测。

本轮结果（仅主机侧）：`evidence/gdn_align_host_v2/SUMMARY.json`、`evidence/gdn_align_kn_host_v2/SUMMARY.json` 全PASS，Compiler `test_gdn_kn_standalone.py`/`test_gdn_km_standalone.py` PASS；`--gdn-kn-expand-burst` 在非K-narrow后端开板前被拒绝。host pack微测重复运行约1.07–2.16x波动，主要受内存带宽与CPU状态影响，**不是整网或decode提速结论**。2026-12-09本机无`/dev/xdma0_*`、未加载xdma模块，因此**没有板级A/B或性能数据**；早期`evidence/gdn_burst_exact_*`的ERROR属于修复前版本，不能用其结果替代本轮验收。未加载驱动、未重烧bitstream、未改系统配置或锁规则。

板级复验命令（设备恢复后）：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_kn_burst.py --tokens 8 --output evidence/my_kn_burst_ab.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_kn.py --tokens 8 --output evidence/my_kn_exact.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/verify_gdn_kn.py --output evidence/gdn_align_kn_board_v1
```

## 部署与限制

部署需保留`generated_gdn_kn/`、`runtime/gdn_kn.py`、`runtime/gdn_kn_io.inc`、`tests/test_gdn_kn_pack.py`、`tools/compare_gdn_kn_burst.py`和新工具/测试；`tools/build.py`本地重建HAL，无Compiler、工程5、远端服务器或旧工程依赖。新增文件头均注明Created by hanjunyi；本轮不commit/push、不重烧bitstream、不修改系统配置或远端任何代码。

剩余未完成：工程5的整网联合零模型DMA、固定T64 chunk-prefill Neumann、完全无host重排的GDN常驻执行链、以及基于更大prompt集合的性能/质量验收。当前`c-k-narrow`仅是可验证的架构对齐步骤。

后续评估见 **GDN_REMAINING_ALIGNMENT_EVALUATION.md**：因当前模型是MoE且8GiB窗口装不下16.89GiB权重，工程5的AUX/联合冷载/零模型DMA/R139/常驻Embedding/T64 AUX prefill链明确不做；已补上会话级zero padding+窄端口、100us guard诊断与同板A/B，并完成了本文件上一节CSR burst/控制模板的板级A/B与长生成复验。

多head prediction/query的一次32head F2W试验已做同板隔离：START确实从268降到206，但hidden/state不等；纯F2W字节对拍显示一次32head F2W与32次单head F2W有1,010,500字节差异，第一处差异在offset1024（等于WT_HEAD_STRIDE）。该硬件路径未通过，不作为可用后端；详见 **GDN_KM_FAILURE_LOG.md**。`--gdn-backend c-k-multihead`仅为失败实验入口，不能用于验收。
