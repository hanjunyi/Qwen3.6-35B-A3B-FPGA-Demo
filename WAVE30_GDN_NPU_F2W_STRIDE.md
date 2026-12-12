<!-- Created by hanjunyi -->
> **状态（代码已回退）**：本文件只保留分析结论与板级证据供学习。
> wave30/31 的 `c-k-direct` 研究后端、Compiler 的 `wt_head_stride_mul` opt-in、
> 相应生成头/契约/诊断工具**全部回退到用户已提交的 HEAD**（即 2.22 t/s 的
> cpp + wave29 特征复用版本），两个工程当前无代码改动、未提交。
> 文中的复现命令与工具名是历史记录，当前工作区不再包含这些文件；
> 若要重跑需从本报告恢复对应研究代码，生产的验收命令不受影响。

# Wave 30：GDN 纯 NPU 化——32-head 读图融合尝试与 F2W 跨步根因

用户目标：低端板 CPU 弱，希望尽可能把 GDN 放 NPU。口径调整为主指标看
**纯 NPU 臂内部提速**（参照 `c-k-narrow`），服务器 `cpp` 基线仅作参考。
本轮实现了一个 Compiler+Demo 联合的 `c-k-direct` 后端，把每步 recurrence
启动数从 196 压到 134（实测单层 270→208 starts/token），但**逐位一致性验收失败**，
已定位到硬件 F2W 跨步与 backend.build 生成的 MVM 跨步不匹配，保留为 RESEARCH_ONLY，
未推广、未自动提交。

## 1. 起点数据（PERFORMANCE_DEEP_DIVE.md §14）

| 臂 | decode | 启动数 | GDN 层 ms/token |
|---|---:|---:|---:|
| `cpp`（生产基线） | 2.015~2.22 | 129050 | 345 |
| `c-k-narrow`（最佳 NPU 臂） | 1.285 | 466104 | 628 |
| `c-k-multihead` | 0.916 | 666232 | 861 |

`c-k-narrow` 的 GDN 启动数 264828（约 304 starts/层/token），其中 staged 图
recurrence 段 196 starts/步：decay 1 + read 32×2 + delta 2 + outer 32×2 +
update 1 + read 32×2。**两个 read 循环占 128/196（65%）**，是最明显的下刀点。

## 2. 尝试：`c-k-direct`（一次 32-head F2W + 32 MVM）

Compiler 新增 `script/only_hbm/qwen36_gdn_kd_stage.py`：
`mvm_f16xf16(vector[32,1,128], vcache2hbm(state[32,128,128], ...), heads=[32,1], csb_burst=True)`，
仍是 `adr → infer_type → backend.build → get_source`，导出
`output_gdn_kd/q36_kd_read.h`、`bindings_gdn_kd.h`、`manifest_gdn_kd.json`
（经 `compiler/export_demo.py` 到 Demo `generated_gdn_kd/`）。
生成的 `model_run` = `kvcache2hbm_step_1`（1 个 burst16 start）+
`mvm_f16xf16_step_2`（h=32 的 burst33，32 starts）= **33 starts/读循环**。

Demo 新增 `runtime/gdn_kd_io.inc::q36_kd_recurrent`（复制 `q36_kn_recurrent`
的控制搬运/冷零 padding/witness/BN 布局，只替换两个 read 循环）、
`runtime/gdn_kd.py::KDirectFullGDN`、CLI `--gdn-backend c-k-direct`（要求
`--no-mtp`、FPGA native I/O、开板前 manifest 校验）。

**实测收益机制成立**：`tools/compare_gdn_kd.py --tokens 4` 显示
单层 starts 270→208（−62 = 两个循环各 −31），DMA 调用/字节与 `dma_s` 也下降
（warm 例 740→772 calls、14.59→12.89 MB、0.0296→0.0274 s）。
但 **hidden/state 逐位一致性 FAIL**，hidden relL2 10~16、state relL2 34~40，
说明读出的 prediction/y 基本是错的。

## 3. 根因：F2W 的 32-head 布局与 MVM 假设的跨步不同

用 `tools/test_gdn_km_f2w.py` 与 `/tmp/f2w_kd_probe.py`（板级读回 `hbm_cache0`
的 32port×32768B 字节）做布局对拍，输入为"每 head 一个不同常数"的 state：

| 探针 | 结果 |
|---|---|
| `q36_kmf_unsplit`（1 start, reg140=32/reg143=2052, reg135=1024）vs `q36_kmf_split`（32 starts, reg140=1/reg143=260） | 首 1024 B 相同（head0），之后 1010500/1048576 B 不同；split head1 块出现在 unsplit 的 **offset 4096**，head2 在 8192，head3 在 12288 → **unsplit 每 head 跨步 4096 B（1024 有效 + 3072 对齐 padding）** |
| 默认 `q36_kd_read`（cache_size=128） | MVM 读 `hbm_cache0 + h*1024`，与 F2W 的 h*4096 不符 |
| cache_size=512 | MVM 读 h*4096，但 F2W reg135 变 4096 → 硬件跨步变成 h*16384，仍不符；实测 relL2 与上一版完全相同（15.7256 / 40.2615） |
| 手工把 `checked_type.strides[0]` 改成 4096（仍走 transform.infer_type + backend.build） | MVM 读 h*4096，F2W reg135 同步变 4096；板级探针显示 split head1 块出现在 **offset 16384** → 硬件跨步 4× 于 MVM 跨步 |

**规律**：多 head 单次 F2W 的硬件 head 跨步 = `reg135 × 4`，而 backend.build
生成的 MVM `wt_base_addr` 跨步 = `strides[0]`（= reg135）。两者恒定差 4×，
无法通过 Compiler 参数解耦；`q36_kmf_split`（每 head 一次 F2W）才是与逐 head
MVM 一致的正确布局，但它需要 32 次 F2W start，正好抵消掉融合收益。

逐 head 误差也印证：head0 relL2 = 0.0（完全正确），head1=67、head2=342、
head3=6154、head15=128、head31=85 —— 只有第一个 head 读对了权重。

这也解释了历史上 `c-k-multihead` 的 FAIL（`evidence/gdn_km_board_witness_v1.json`）：
它用的是同一个 32-head 单次 F2W 布局。

## 4. 结论与下一步（对低端板的实际意义）

1. **当前 RTL 下，196 starts/步 仍是唯一逐位一致的方案**：少启动的 32-head
   读图必须同时修正生成端 MVM 跨步（本轮已提供 opt-in attr），
   并补偿剩余 FP16 边界微差，否则会读错 head1..31 或翻转路由。
2. 要真正让纯 NPU GDN 快起来，需要**硬件/后端跨步修复或一次 start 多 step**：
   - 修 dlavm backend 生成的多 head MVM 跨步为 F2W 硬件跨步（或改 RTL F2W
     写跨步），使 `q36_kd_read` 的 33 starts/循环逐位一致 → 每步 134 starts、
     单层 −62 starts（−23%），按 `c-k-narrow` 的 exec/DMA 占比估计可带来
     两位数百分比的 NPU 臂提速；
   - RTL 图调度器把多步图合成一次 start（C1），或 FP20 直通以放宽 FP16 state
     精度门（C3）；后者同时解决 CPU 严格精度门 state≈2.72% 的 FAIL。
3. **低端板当下可用配置**：`--gdn-backend c-k-narrow --no-mtp`，
   它已把 GDN 全部算术放设备，host 只剩格式/缩放/派发；但本服务器上
   decode 1.285 vs cpp 2.22，质量也有精度门 FAIL（IDs/text 与基线分叉）。
   若低端板 CPU 慢到让 cpp 臂下降超过 ~40%，NPU 臂才可能反超；
   建议在该板上用 `tools/profile_pipeline.py` 做两臂同口径 A/B 后决定。
4. `c-k-direct` 保留为 RESEARCH_ONLY 诊断后端（manifest `production_promoted=false`，
   CLI 打印研究警告，要求 `--no-mtp`），用于将来 RTL/后端修好跨步后直接验证收益。
   不替换默认 `cpp`，不放宽精度门，不静默回退。

## 5. 证据与复现

```
python3 -I script/only_hbm/qwen36_gdn_kd_stage.py   # Compiler
python3 -I compiler/export_demo.py --demo <Demo>
python3 -I tools/build.py                          # Demo
python3 -I tools/compare_gdn_kd.py --output /tmp/kd.json --tokens 4
python3 -I tools/test_gdn_km_f2w.py --output /tmp/f2w.json
python3 -I tools/profile_pipeline.py --profile-output evidence/my_kd.json \
  --gdn-backend c-k-direct --no-mtp --backend fpga ... --output runs/my_kd
```
证据：`/tmp/kd_exact_v3.json`、`/tmp/f2w_layout_wave30.json`、
`evidence/gdn_km_board_witness_v1.json`、`PERFORMANCE_DEEP_DIVE.md §14`。
### 补充：把 4× 跨步修在 Compiler 后端（本轮已做）

`dlavm` 后端在可修改的 Compiler 工程内，因此加了一个**仅限显式开启**的
`mvm_f16xf16` attr `wt_head_stride_mul=4`（`dlavm/driver/op/nn/ohbm/mvm.py`
的 OHBM0807 driver）：该图 MVM 生成 `wt_base_addr = hbm_cache0 + h*4096`，
F2W 仍是 reg135=1024 的一次 32-head start（硬件写 h*4096）。
**其它所有生成头逐字节不变**（`script/only_hbm/qwen36_moe_gdn_scheme_a.py`
干净重建与 `output/` diff 为空），所以是安全的 opt-in 后端修正。

修正后 `c-k-direct` 的数值表现大幅改善：

| 指标 | 修正前 | 修正后 |
|---|---:|---:|
| 单层 hidden relL2（pos2） | 15.726 | 0.697 |
| 单层 state relL2（pos2） | 40.262 | 0.069 |
| 独立板级会话 pos0 state relL2 | — | **5.9e-05**（32 head 全对） |
| 单层 starts | 270→208 | 270→208 |

但**仍非逐位一致**：pos0 state 的 ~6e-5 FP16 级差异会翻转 MoE top8 路由
（hidden relL2 0.94），随后误差放大（state 0.05~0.07）。整网
`runs/prof_npu_kd`：GDN 层 628→587 ms/token（−6.5%）、decode 1.285→1.376
（+7.1%，NPU 臂内部），但生成 64 个 token 且文本退化为重复数字，
IDs/text 与基线分叉，因此**不能推广为生产后端**。

结论更新： Compiler 侧跨步修正确实把 32-head 读图从"读错权重"变成
"接近逐位一致并少 62 starts/步"，剩下的门槛是 **FP16 边界微差引起的路由翻转**，
即 §14.4 提到的精度补偿/FP20 直通（C3），而不是 RTL 才能改跨步。
`c-k-direct` 继续作为 RESEARCH_ONLY 的验证起点；`wt_head_stride_mul` 保留为
后端 opt-in 能力，将来配合精度补偿可继续用。

### Wave 31 更正：根因不是 FP16 微差，且软件侧已修好

板级字节探针（`tools/probe_gdn_kd_read.py`、131072 B/port 布局对拍）查明：
32-head 单次 F2W **只写 8 个 head 块**（`reg_15` 的 `Head_x_CHin_div_LTout=8`），
8-head 图只写 2 个块；MVM 却按 32 个 head 读，于是 head8..31 读到**未初始化 HBM**。
正解：Compiler 另生成"声明 32 heads"的 F2W 图（硬件每次写 8 块），Demo 按 8-head
偏移调用 4 次覆盖 32 heads，再跑一次 32-MVM 图；每读循环 36 starts，recurrence 140。
结果 `tools/probe_gdn_kd_read.py` PASS（逐字节相同）、`tools/compare_gdn_kd.py --tokens 8`
8/8 hidden/state 逐位一致、整网 IDs/text 与 `c-k-narrow` 完全相同，launches −17%。
**但整网 decode 1.285→1.070（−17%）、exec_s 2.05×、GDN 层 +25%**，
说明少 start 的融合在本代硬件上不提速（4 次 8-head F2W 比 32 次单 head F2W 更重）。

用户明确芯片已量产、RTL 只读，故本文 §4 中所有"RTL 多步 start / FP20 直通 /
cycle 计数器"等 C 档方案**作废**；剩余纯软件路径 D1~D5 见
`GDN_NPU_ERROR_ANALYSIS.md`。该文件也给出误差链（context 0.89 → hidden 0.94 →
logits 0.71 → top8 5/8）、固有误差量级与"不改硬件"的解决清单。

本轮未提交、未改只读工程、未改硬件/RTL/bitstream、未改系统配置；研究代码已按用户决定回退，仅留本文档与板级证据。
