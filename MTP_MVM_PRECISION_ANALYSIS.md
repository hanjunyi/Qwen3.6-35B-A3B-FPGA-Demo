<!-- Created by hanjunyi -->
# 工程6（HBM_Version_20250823）MVM 精度链与 MTP 接受率归因

标记：`HBM_Version_20250823/` 为**已知工程6**（NPU 算子/RTL 设计）。本轮只做只读核对与板级测量，**不改动工程6任何代码**，也不改本工程的生产推理代码。

## 1. 工程6 里 MVM 的数值精度链（逐文件）

| 阶段 | 文件 / 参数 | 精度事实 |
|---|---|---|
| MAC 输入 | `rtl/07_FP/FP16_INT4orFP16_Tin_Div4_mac/FP16_INT4orFP16_Tin_Div4_mac_top.v`、`rtl/07_FP/FPCINT_mac_dly22clk/FPCINT_mac_top_dly22clk.v` | `FP_mode_i=1` 为 **FP16×INT4**；`a_i` FP16（尾数10、指数5），`b_i` INT4（`INT_DW=4`），`wt_scale_i` **FP16** group scale |
| MAC 内部归约 | `rtl/00_TOP/TOP_defines.vh` `:213-215, :269` | `MPMAC_Tin=128`（或 `FPCINT_Tin=128`）lane adder tree，**5 位 guard**：`FP_MAC_ADD_R_DW=5`、`FP16INT4_MAC_ADD_R_DW=5`；`TREE_O_DW` 含 guard 与 log2(Tin) |
| MAC 输出 | 同 MAC 模块 `out_o [(20)-1:0]`；`rtl/00_TOP/TOP_defines.vh` `:270` `CONV_OUT_DW=20` | **FP20**（1符号+6指数+13尾数），不是 FP16 累加到底 |
| 累加与输出量化 | `rtl/02_Compute/CONV/MAC/Accumulation_Delay3clk.v` `:60-67` | `appx_FP20addFP20_out_FP20_comb`（**近似** FP20 加）→ `FP20_to_FP16_dly2clk`（`rtl/07_FP/FP20_to_FP16.v`，含 overflow/underflow 饱和与舍入）→ `Conv_out_dat` **FP16** 写回 |
| BN/scale | `rtl/02_Compute/CONV/Activation/BN/BN_calculation.v` `:41-60` | identity BN gain=`16'h3c00`(1.0)、bias=0，但仍走 `appx_FP16multFP16_out_FP16_comb` + `appx_FP16addFP16_out_FP16_comb`（**近似** FP16 乘加） |
| LN / ACT / EW / Softmax | `rtl/03_Matrix/LN/S1/LN_mean_acc.v`（`FP20_to_FP16_comb`、`FP16_Tout_Acc`）、`ACT/S1/ACT_cal.v`（16 段表）、`03_Matrix/Softmax/S2/Softmax_S2_TOP.v`（`FP20_Tout_Acc`）、`07_FP/appx_extra3bit_*` | 各算子有各自的近似 FP16/FP20 算术与 FP20→FP16 转换 |
| HBM 特征边界 | 本工程 `runtime/native_io.inc` `q36_half/q36_float`、`moe_batch_io.inc`、`fa_io.inc` | 上传/读回一律 **FP16**；GDN state、KV cache、逐层残差也 FP16 |

**结论**：INT4×FP16 乘法本身不低精度——5 位 guard + FP20 内部累加/输出；但**每层的 FP20→FP16 输出量化、近似 FP16/FP20 加乘、FP16 特征/状态/残差，40 层反复累积**，构成与"INT4 权重反量化后由 FP/BF16 GEMM 执行"（`quantize_mtp_vllm_native.py` 校准与验证）不同的数值分布。

## 2. 单层 MVM 实测（`tools/compare_mvm_precision.py`，`evidence/mtp_mvm_precision_v2.json`）

真实 provider 路径 `FPGALinear.__call__` vs `CPULinear.__call__`，同一 INT4 权重、同一 FP16 输入、同一二进制幂输入缩放：

| 矩阵 | relative L2 | cosine |
|---|---|---|
| `block00.linear_attn.in_proj_qkv` (2048→8192) | **0.00774** | 0.999970 |
| `block03.self_attn.q_proj` (2048→8192) | **0.01185** | 0.999932 |
| `block00.mlp.gate` (2048→256) | **0.01056** | 0.999952 |

即**单次大矩阵 MVM 只有约 0.8~1.2% 误差**，与 FP20 内部精度相符，不能说"INT4×FP16 MVM 算子精度太低"。另一个 case `block00.linear_attn.in_proj_a` (2048→32) 出现 rel L2 643/cosine 0.014，以及 `tools/test_fpga_mvm.py --real` 合成接口输出 FP16 饱和 65504 —— 这两者是**小输出形状图/低层合成接口在当前布局下的配置/图索引问题**，不是 MVM 通用精度证据，已如实排除（未据此下结论）。

## 3. 64.7% 不是估算

`evidence/mtp_numeric_paths_v1.json` 原始计数：`draft_tokens=17, accepted_tokens=11, acceptance_rate=11/17=0.6470588235294118`；3 个纯文本 prompt 分别 4/6、3/6、4/5；`drafts_by_rank=[9,8]`、`accepted_by_rank=[7,4]` → 逐位 77.8%/50.0%；`mean_acceptance_length=2.294`。它是 `tools/compare_mtp_numeric_paths.py`（同一套本地 INT4 资产、整链路 CPU FP32 反量化 GEMM）**跑出来的小样本实测**，不是估算；但样本只有 17 drafts，不能与服务器 1168 drafts 的 72.6% 等同。扩大样本（`--tokens 16`）复跑超时被终止，无产出，因此该数值只作数值路径归因的方向性证据。

## 4. 综合归因（修正用户提法）

- 用户问"是不是 NPU 里 INT4×FP16 MVM 算子精度太低"：方向对（NPU 数值通路与 FP-GEMM 不同），但**归因层次要下移到整条通路的累积**：单层 MVM 约 1%，而历史 CPU-vs-FPGA 四层第二 token layer3 约 13% relative L2（`MOE_OPTIMIZATIONS.md`）、第十一波归因 INT4/FP16 状态/NPU 归约；40 层累积后 MTP 输入 hidden 偏离校准（FP-GEMM）分布。
- 与既有隔离实验自洽：只换 MTP 层算术（`compare_mtp_cpu_mvm_large.py`，26 drafts/臂）接受率同为 61.5%；整链路换成 FP-GEMM 数值路径才回到 64.7%；FPGA 路径大样本 39.8%。
- 因此 RTL 侧若要改善，优先方向是**放宽逐层 FP16 输出边界/提高近似加乘精度**（例如让 MVM FP20 输出直接进下一层），而不是提高 INT4 权重位宽；改 bitstream/RTL 属于工程6范围，未授权不做。量化侧的准确做法仍是把 GPTQ 校准输入 `Xs` 换成板端硬件路径实际产生的 hidden。

旧工程/工程6/远端只读；不改 bitstream/驱动/系统配置；共享锁有限等待、不 kill 他人进程；不 commit/push。

## 5. 结合精度链的解决方案（分层）

### 5A. 工程6 RTL 侧（需硬件团队改 bitstream，本工程未授权改动）

按第1节精度链逐项，收益上限由"整链路 FP-GEMM 数值路径 64.7% vs FPGA 39.8%"给出约 20+ 个百分点空间，但没有 RTL/VCS 级逐层归因证明单项贡献：

1. **放宽 MVM 输出 FP16 边界**：`FP20_to_FP16_dly2clk`（`Accumulation_Delay3clk.v`）是每层必经的 FP20→FP16 舍入。让 MVM FP20 输出直接进入下游 LN/EW/残差链（或至少保留 FP20 中间），代价是 HBM 特征格式、全部 native bridge、BN/LN 接口都按 FP16 设计，改动面最大。
2. **提高近似加乘精度**：`appx_FP20addFP20_out_FP20_comb`、`appx_FP16multFP16_out_FP16_comb`、`appx_FP16addFP16_out_FP16_comb`（`BN_calculation.v`、`ACT_cal.v`、`EW_cal.v` 等）。工程6 已提供 `appx_FP32addFP32_out_FP32_dly2clk.v`、`appx_FP32multFP32_out_FP32_dly2clk.v` 等更精确版本，替换需评估 DSP 资源与 22clk MAC 时序；也可提高 `FP16INT4_MAC_ADD_R_DW=5` 的 guard 位数。
3. **BN identity 旁路**：`BN_calculation.v:41-60` 在 gain=0x3c00/bias=0 时直接透传，跳过两次近似 FP16 乘加；小改、低风险，可作为首个 RTL 试点。
4. **LN 归约用 FP20**：`LN_mean_acc.v`/`LN_dat_sum_and_square.v` 现用 `FP16_Tout_Acc`，Softmax 已用 `FP20_Tout_Acc`，可统一提高 LN 均值/方差归约精度。

板级回归可用本工程 `tools/compare_mvm_precision.py`（单层）、`tools/compare_hidden_distribution.py`（整链路分布）与 `tools/measure_mtp_acceptance.py`（接受率）三段式验收，不依赖 VCS。

### 5B. 量化侧：用板端 hidden 做 GPTQ 校准输入（不改 bitstream，最现实）

不改 NPU 精度，而是让 MTP 权重**适配现有 NPU 数值路径**：把 `quantize_mtp_vllm_native.py` 里 GPTQ 的 `Xs`（及 MTP 各层 capture inputs）换成板端硬件 INT4 路径实际产生的 hidden。本工程侧已提供使能工具 `tools/export_fpga_calib_hidden.py`（`q36-board-calib-hidden-v1`，导出对齐 prompt/position 的 final-norm target hidden，FP16 `.npy` + JSON）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/export_fpga_calib_hidden.py \
  --tokens 8 --output evidence/my_board_hidden
```

实测导出 20×2048 FP16、全部有限。限制：量化脚本校准用多模态图片 prompt，本工程 vision 未实现、是纯文本；两边需用相同 token ids 或让量化侧接受 hidden 文件作为 `Xs` 输入（属 Quant 侧改动，未授权）。样本覆盖足够时，这一步最有希望把接受率拉回 72.6% 量级且不需要重烧 bitstream。

### 5C. 本工程内补偿层（已被新数据排除）

`tools/compare_hidden_distribution.py`（`evidence/hidden_distribution_v1.json`）：同一 prompt 的板端 NPU hidden vs CPU FP32 反量化 GEMM hidden：

| 处理 | relative L2 | cosine |
|---|---|---|
| 原始 | **0.860** | 0.634 |
| 最优全局 scale (0.628) | 0.774 | 0.634 |
| per-channel 仿射（in-sample） | 0.590 | 0.808 |
| per-channel 仿射（cross-fit） | **0.697** | 0.731 |

偏移不是简单缩放或逐通道线性偏差，而是 40 层累积的非线性/结构性差异，加个补偿层救不回来。因此本工程内没有"改几行代码就提高接受率"的方案；已证伪项还有：MTP 层 MVM 换 CPU（61.5% 不变）、自适应草稿步数、`--mtp-verify batch`、缓存策略/槽池、ACT 表（第十一波证明 ACT 非主因）、小 DMA 合批。

**结论**：优先 5B（量化侧换校准输入，本工程侧已准备好 hidden 导出工具）；若硬件团队愿意动 bitstream，再按 5A 逐项试点并用三段式板级回归量化收益。

**详版**：`MTP_ACCEPTANCE_DEEP_DIVE.md`。
