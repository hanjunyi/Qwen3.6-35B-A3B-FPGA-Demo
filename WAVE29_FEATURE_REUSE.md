<!-- Created by hanjunyi -->
# Wave 29: Compiler+Demo 联合——专家链复用 router 图上已驻留的特征

用户授权 B 档（Compiler+Demo 联合）NPU 提速，仅改这两个工程，不自动提交。

## 发现（来自 PERFORMANCE_DEEP_DIVE.md 的边界盘点）

`Decoder.layer` 每个 decode 层的顺序是：

```
post_attention_layernorm → router MVM(qwen36_linear_2048_256)
  → top8 → cache load → 9 个专家的 7 步常驻链 → 残差/加权和
```

- router MVM 由 `q36_graph_io` 把 `_scaled(normalized)` 的 2048 个 FP16 lane
  上传到 `runtime0 = 0x0e000000`（32 port × 128 B，布局 `[group,lane]`）。
- 紧接着 `MoeResident.apply` 又把**完全相同**的 scaled 数据用
  `q36_moe_upload_rows` 上传到 `MOE_RES_INPUT = 0x0e900000`（32 port × 128 B，
  布局 `[count,group,lane]`，count=1 时与前者逐字节相同）。
- 两者之间没有任何别的 native graph 覆写 `runtime0`；router 的输出在
  `runtime1 = 0x0e000080`，不与输入重叠。

这就是一次纯粹的"设备已有一份、host 又推一份"的 HBM 边界，
且**跳过上传不改变任何算术**——BN gain/scale 平面、`SCALE_EXP=8`、
LUT、7 步链、结果读回全部保持原样。

## 做法（ Compiler 生成地址符号 + Demo 绑定，主线不变）

1. Compiler 新增 `script/only_hbm/qwen36_feature_reuse.py`：
   读取 `output/model_manifest.json`（`adr → infer_type → backend.build → get_source`
   的产物），校验 `qwen36_linear_2048_256` 的输入 `runtime0` 形状 [1,1,2048]、
   128 B/port、offset0、与输出不重叠，导出
   `output_feature_reuse/q36_feature_reuse.h`（`Q36_ROUTER_FEATURE_ADDR` 等宏）
   与 `manifest_feature_reuse.json`（schema `q36-feature-reuse-v1`）。
   `compiler/export_demo.py` 显式导出到 Demo `generated_feature_reuse/`。
   **没有新 IR、没有手写 CSR 调度、没有第二套模型图**。
2. Demo `runtime/fpga_hal.cpp` 包含该头；`runtime/moe_resident_io.inc` 的
   `q36_moe_resident_io` 增加 `int reuse_input, uint64_t reuse_addr`：
   不等于 compiler 宏则直接报错，相等时把 `input_base` 绑到
   `Q36_ROUTER_FEATURE_ADDR` 并跳过 `q36_moe_upload_rows`；
   所有 9 个 item 的 `in[1]` 复用同一地址（`common_input=1`）。
   prefill 扩展（`common_input=0`）与其它路径无条件保持原上传，不静默降级。
3. `runtime/moe_resident.py::verify_feature_reuse_manifest` 在开板前校验
   schema/几何/头与 manifest 地址一致；ctypes argtypes 同步扩展；
   `FPGALinear(... resident_reuse=...)` → `MoeResident(reuse=...)`。
4. CLI `--moe-resident-reuse` 默认 **ON**，`--no-moe-resident-reuse` 可回退；
   `run.json optimization.moe_resident_reuse` 记录开关。

## 验收（同口径 2.019 基线命令，仅差一个新开关）

| round | off decode | on decode | off prefill | on prefill | IDs/text | dma_calls |
|---|---|---|---|---|---|---|
| 1 | 2.043 | 2.216 | 1.756 | 1.764 | 逐位一致 | 631801→603641 |
| 2 | 2.125 | 2.124 | 1.811 | 1.756 | 逐位一致 | 631801→603641 |
| 3 | 2.040 | 2.153 | 1.753 | 1.754 | 逐位一致 | 631801→603641 |

decode 均值 **2.069→2.164 TPS（+4.6%）**，prefill 1.773→1.758（噪声内）；
`dma_calls` 稳定 −28160 = 880 次链 ×32 port，`dma_s` 首轮 18.502→18.037（−0.465 s）。
IDs/text 三轮完全一致（算术未变）。第二轮 off 臂异常高（2.125）属板级波动，
故按三轮配对均值与 >2% 门槛判定，不取单次。

MTP 默认开、第二 prompt 的 smoke：
`--expert-slots 85 --prompt '请用一句话介绍北京。' --max-new-tokens 8`
两臂 IDs/text 一致、接受率同为 37.5%（3/8 drafts）。
证据：`runs/reuse_r{1,2,3}_{off,on}`、`runs/reuse_mtp_{off,smoke}`、
`runs/reuse_probe_{off,on}`；契约 `tests/test_feature_reuse_wave29.py`。

## 边界与限制

- 只作用于 decode 的 7 步常驻链（`count<=9, common_input=True`）；
  `--no-moe-resident-chain`、`--moe-resident-prefill`、prefill 分组专家批、
  CPU/Python-I/O 路径行为不变。
- 前提是 router MVM 与专家链之间无别的 native graph 覆写 `runtime0`；
  compiler manifest 校验地址/几何，HAL 校验传入地址等于宏，Python 校验头与
  manifest 一致，任一变化即报错而非静默复用。
- 部署需携带 `generated_feature_reuse/`（compiler 显式导出，独立于 Compiler）。
- 这是"消掉一次重复上传"的边界优化，**不是** GDN/MoE 算术上 NPU；
  剩余大块（专家权重 7.664 s、特征/结果小包 7.31 s）仍需 B1/C 档工作。
- 未自动提交、未改只读工程、未重烧 bitstream、未改系统配置。
