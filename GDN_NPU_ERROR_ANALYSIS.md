<!-- Created by hanjunyi -->
> **状态（代码已回退）**：本文件只保留分析结论与板级证据供学习。
> wave30/31 的 `c-k-direct` 研究后端、Compiler 的 `wt_head_stride_mul` opt-in、
> 相应生成头/契约/诊断工具**全部回退到用户已提交的 HEAD**（即 2.22 t/s 的
> cpp + wave29 特征复用版本），两个工程当前无代码改动、未提交。
> 文中的复现命令与工具名是历史记录，当前工作区不再包含这些文件；
> 若要重跑需从本报告恢复对应研究代码，生产的验收命令不受影响。

# GDN NPU 化：误差溯源、根因修正与"不改硬件"的下一步

用户问题：①"纯 NPU 臂因 FP16 微差翻转路由"是不是误差很大导致无法提速？
②误差为什么大、怎么解决？③"RTL 一次 start 多 step"是不是要改 RTL（芯片已量产，不能改）？

**先纠正**：不是"误差很大"，而是**生成端与硬件 F2W 的单位/语义不匹配，让 32 个 head 里 24 个读到未初始化 HBM**，
产生大误差；再用 top8 这个离散门放大成完全不同的文本。这个根因本轮已在**软件侧修好**，
得到逐位一致的 `c-k-direct`（IDs/text 与 `c-k-narrow` 完全相同），但**修好后反而更慢**，
证明"少启动次数"不是当前 NPU 臂的提速关键。RTL 相关方案全部作废，见 §5。

## 1. 两种"误差"要分开

| 层次 | 对象 | 量级（本轮板级实测） | 性质 |
|---|---|---|---|
| A. NPU 臂**固有**误差 | `c-k-narrow` vs `cpp` CPU FP32 参考 | state relL2 0.7~2.7%、logits 0.4~6%、hidden 2.4~4.7%；top8 交叠 pos0 7/8、之后 8/8 | FP16 边界 + INT4 MVM + 近似 `appx_*` 运算 + FP20→FP16 每步量化 + 16 段 ACT 表，40 层累积；与 MTP 接受率低的根因同源 |
| B. 融合路径**新增**误差 | `c-k-direct`(旧) vs `c-k-narrow` | state pos0 5.9e-05 但 GDN context 0.89、logits 0.71、hidden 0.94；pos1+ state 0.05~0.13、hidden 0.7~1.19 | **F2W 布局/覆盖 bug**，不是 FP16 舍入；见 §2 |

层次 A 的误差并不算"很大"（几个百分点），且 top8 在 pos1+ 稳定 8/8；
层次 B 才是让文本退化成重复数字的元凶。把它说成"FP16 微差"是上一轮的错误归因，本轮已纠正。

放大链条（板级逐 token 实测，`tools/diagnose_gdn_npu_error.py`）：
```
GDN context 差 0.89 → 残差/投影后 hidden 差 0.94 → router logits 差 0.71(均值 3.2)
  → top8 只重叠 5/8 → 执行不同专家 → hidden 差 0.84~1.19 → 后续 state 差 0.05~0.13 → 文本退化
```
pos0 `kn` 侧 rank8/rank9 logit 间隙只有 **0.0293**，所以离散门对上游扰动极敏感；
但注意 logits 本身差了 0.71，不是"0.0293 被微差翻掉"这么简单。

## 2. 真正根因：生成端 MVM 跨步/头数与硬件 F2W 不一致（已定位到字节）

用 `tools/test_gdn_km_f2w.py`、`tools/probe_gdn_kd_read.py` 和板级读回 `hbm_cache0`
（每端口 131072 B、"每 head 一个不同常数"输入）逐层定位：

| 生成图 | CSR | 硬件实际写入 | 结论 |
|---|---|---|---|
| `q36_kmf_split`（32 次单 head F2W） | reg140=1, reg143=260 | 32 个 head 块在 `h*1024`，各 1024 B 有效 | 正确参照 |
| 32-head 单次 F2W（`cache_size=128`） | reg140=32, reg135=1024, reg143=2052 | **只写 8 个 head 块**，在 `h*4096`（1024 B 有效 + 3072 B 零 padding）；head8..31 完全没写 | 声明 stride 的 4×；`reg_15` 的 `Head_x_CHin_div_LTout=8` 决定块数 |
| 8-head 单次 F2W | reg140=8, reg143=516 | **只写 2 个 head 块** | 块数 = reg140/4 |
| MVM（backend.build 默认） | `wt_base_addr = hbm_cache0 + h*1024` | 读 32 个 head | 与硬件 F2W 的 h*4096、只 8 块都不匹配 |

所以旧 `c-k-direct` 的 MVM 在 h≥8 读到的是**未初始化/其它图残留的 HBM 内容**，
`tools/probe_gdn_kd_read.py` 直接对拍显示 24/32 heads 输出垃圾（max abs 20976，relL2 1.0），
head0..7 逐位相同。这解释了 `c-k-multihead` 的历史 FAIL、`c-k-direct` 初版 FAIL、
以及"cache_size=512 / 手工 strides 覆盖"为何都无效（F2W 的 reg135 与 MVM 跨步由同一个
`strides[0]` 派生，硬件 F2W 又固定 4×，无法用参数解耦）。

## 3. 软件侧的修法与验收（Compiler+Demo，未改硬件）

1. Compiler `dlavm/driver/op/nn/ohbm/mvm.py` 的 OHBM0807 driver 增加**仅显式开启**的
   `wt_head_stride_mul=4`，让该图 MVM 生成 `hbm_cache0 + h*4096`；干净重建确认其它所有
   生成头逐字节不变。
2. Compiler `qwen36_gdn_kd_stage.py` 另生成 `q36_kd_f2w8`：**声明 32 heads**（reg140=32,
   reg143=2052）的 F2W 图，硬件每次写 8 个 head 块；Demo 按 8-head 偏移调用 **4 次**
   覆盖 32 heads，再调用生成的 32-MVM 图一次。
3. 每读循环 4 F2W + 32 MVM = **36 starts**（原 64），recurrence 196→140，
   单层实测 **270→214 starts**（−56）。

验收：
- `tools/probe_gdn_kd_read.py`：**PASS，逐字节相同**（max_abs=0，32/32 heads）；
- `tools/compare_gdn_kd.py --tokens 8`：**8/8 pos hidden/state 逐位一致**，
  kn_stats/kd_stats DMA 同量级；
- 整网 `runs/prof_npu_kd_exact` 与 `runs/prof_npu_c-k-narrow`：
  **IDs/text 完全相同**（30 IDs，同一段中文），launches 466104→385464（−17%）。

**但速度反而下降**：decode 1.285→1.070 t/s（−17%），`exec_s` 7.28→14.94 s（2.05×），
GDN 层 628→787 ms/token（+25%）。原因：4 次"8-head 块" F2W start 每次的硬件搬运/执行
比 32 次单 head F2W 更重（单层 `mvm_s` 0.0045→0.0098 s）。
→ **结论：start 次数不是当前瓶颈，per-start 的硬件工作量与 DMA 才是**；
"少启动"的融合在本代硬件上不产生提速。这也回答了用户的问题①：不是误差大挡住了提速，
而是修好误差后，启动数减少这条路本身不快。

## 4. 不改硬件还能怎么解决/提速

硬件已量产，所有需要改 RTL/bitstream 的方案（详见 §5）作废。剩余软件侧路径：

| 方向 | 做法 | 预期/风险 |
|---|---|---|
| D1 **保持 `c-k-narrow` 作为 NPU 臂** | 不再追"少 start"融合；把精力放在边界与缓存 | 本轮证明融合起点更慢，这是当前最稳的纯 NPU 配置（1.285 t/s，IDs/text 与 cpp 分叉但文本可读） |
| D2 **把 wave29 的特征复用移植到 NPU 臂** | router 图已驻留特征直接给专家链用，省每 decode 层 32 次小包上传 | 对 cpp 已实测 +4.6%、逐位一致；NPU 臂同机制，约 −28160 DMA/运行；**低风险、下一轮可做** |
| D3 **精度补偿（软件）** | 用离线导出的 FPGA hidden 重新校准 MTP、逐通道仿射/加性修正把 NPU hidden 拉回校准分布；或双平面 FP16 hi/lo 存 state 的高位/残差 | 历史 `tools/compare_hidden_distribution.py` 的 per-channel affine 效果有限（in-sample 0.590 / cross-fit 0.697）；双平面需新图与更多 DMA，可能更慢 |
| D4 **减少专家权重上传 7.664 s** | 提高缓存命中（非均匀 pool/预热/策略）、压缩打包 padding 113 MB | 属于报告 A4/B2；收益与 miss 率线性相关，需低端板 A/B |
| D5 **放宽"逐位一致"验收为质量验收** | top8 是离散门，若只想用 NPU，可在低端板做长文本质量评估，接受层次 A 的几个百分点误差 | 不改任何代码，只是验收口径决策；需用户确认可接受 |

关键约束（不改硬件无法绕过）：
- 硬件 MVM 输出经 `FP20_to_FP16_dly2clk` 已量化到 FP16 才写回 HBM，**拿不到 FP20 中间值**；
- 一次 F2W start 固定只写 8 个 head 块且 stride 4×，dlavm 后端只能生成 CSR，改不了这个行为；
- 32 端口跨距 `1<<28` 决定专家上传必须 32 次 pwrite/group；
- 每个 CSR start 需 33 或 16 次 MMIO 写 + 一次读回栅栏 + done 轮询，没有多步图调度器。

## 5. RTL 方案作废说明（修订上一轮计划）

用户明确：**芯片已生产，RTL 工程只读，不能改硬件**。因此：
- `C1 一次 start 多 step（硬件图调度器）`：**作废**，需要改 RTL/bitstream；
- `C3 FP20 直通`：**作废**，需要改累加/存储位宽；
- `C2 scatter-gather DMA / HBM 端口交织`、`C4 片上专家缓存/更大窗口`、
  `C5 cycle 计数器/ILA 接口`：**全部作废**；
- §9 的"真 cycle 级优化"同样不可达，报告中的 cycle 数量继续只作为**结构性推算**，不宣称实测；
- 上一轮 §11 与 WAVE30 §4 里"需要 RTL 多步 start/FP20 直通"的表述据此更正为：
  **这些方向不可实施，软件侧按 D1~D5 继续**。

## 6. 复现与证据

```
python3 -I tools/test_gdn_km_f2w.py --output /tmp/f2w.json
python3 -I tools/probe_gdn_kd_read.py --output /tmp/read.json
python3 -I tools/compare_gdn_kd.py --output /tmp/exact.json --tokens 8
python3 -I tools/diagnose_gdn_npu_error.py --gdn-backend cpp --output /tmp/err_cpp.json
python3 -I tools/diagnose_gdn_npu_error.py --gdn-backend c-k-narrow --output /tmp/err_kn.json
python3 -I tools/diagnose_gdn_npu_error.py --gdn-backend c-k-direct --output /tmp/err_kd.json
python3 -I tools/profile_pipeline.py --profile-output evidence/my_kd.json \
  --gdn-backend c-k-direct --no-mtp --backend fpga ... --output runs/my_kd
```
证据文件：`/tmp/kd_read_probe6.json`（PASS）、`/tmp/kd_exact_v6.json`（8/8 PASS）、
`evidence/pipeline_profile_npu_c-k-direct_exact.json`、`/tmp/gdn_err3_*.json`（误差链）、
`WAVE30_GDN_NPU_F2W_STRIDE.md`（跨步定位过程）、`PERFORMANCE_DEEP_DIVE.md`（性能基线）。
本轮未提交、未改只读工程、未改硬件/RTL/bitstream、未改系统配置；研究代码已按用户决定回退，仅留本文档与板级证据。
