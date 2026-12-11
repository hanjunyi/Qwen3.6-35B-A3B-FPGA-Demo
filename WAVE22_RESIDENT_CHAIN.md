<!-- Created by hanjunyi -->
# 第二十二次：30b 式常驻专家链（生成头内连续 CSR、中间留 HBM）

目标（用户要求）：把"每个子图执行完 `q36_receive_feature` 读回 Python、host 做激活/残差再上传下一图"改成 `MoE_Flow_Release/rw_cmd/qwen3-30b/` 的形态 —— 寄存器配置集中在 .h、一次 `model_run` 内多个 step 连续执行、中间结果留在 HBM/runtime、尽量少做 HBM↔host 搬运。用户授予最大权限，Compiler 工程可修改。

## 1. 对照：原形态 vs 30b vs 新形态

| | 30b (`qwen3_block_ohbm_test_1008_1529_old_1029.h`) | 本工程原路径 | 本轮新路径 |
|---|---|---|---|
| CSR 配置 | 头文件内 `mvm_f16xi4_step_20`、`activate_step_27`、`elementwise_step_36` 等，全局 `runtime*`/`hbm*` 地址符号 | 生成头内有 CSR，但 `runtime_bindings.h` 每个 case 只跑一张图 | Compiler 新生成 `q36_moe_resident.h`：`model_run` 内 **7 个 step 连续** |
| 中间结果 | `runtime9 → runtime10 → runtime11`，设备内 | `q36_graph_io` 每图 `q36_receive_feature` 读回 Python，host 做 SiLU/mul/缩放再上传 | 中间 `runtime0..2` 由 .h 静态声明，桥绑定到 `MOE_RES_SCRATCH`，**不读回 host** |
| 一次 native 入口 | 主程序按 slot 调函数数组 | 每图一次入口 | 一次入口：上传输入 → count 次 7-step `model_run` → 读回最终结果 |

## 2. Compiler：`script/only_hbm/qwen36_moe_resident.py`

主线条不变：`adr -> infer_type -> backend.build -> get_source`。生成 `output_moe_resident/q36_moe_resident.h`（7 step）、`bindings_moe_resident.h`、`manifest_moe_resident.json`（schema `q36-moe-resident-v1`），由 `compiler/export_demo.py` 导出到 Demo `generated_moe_resident/`。

算子链：`mvm_f16xi4(gate)` → `activate(silu)` → `elementwise mul` → `mvm_f16xi4(up)` → `elementwise mul(act,up)` → `elementwise mul(binary scale)` → `mvm_f16xi4(down)`。bindings 把 8 个常量符号（gate_w/gate_bn/silu_lut/up_w/up_bn/scale/down_w/down_bn）绑到 `params[0..7]`，3 个内部 runtime scratch 绑到 `params[8..10]`，输入 `hbm0` 绑 `inputs[0]`，输出 `runtime3` 绑 `outputs[0]`。

**代码 `generated_moe_resident/q36_moe_resident.h`（尾部）**

```cpp
static void model_run(HANDLE& device) {
  mvm_f16xi4_step_1(device);
  activate_step_2(device);
  elementwise_step_3(device);
  mvm_f16xi4_step_4(device);
  elementwise_step_5(device);
  elementwise_step_6(device);
  mvm_f16xi4_step_7(device);
}
```

## 3. Demo：`runtime/moe_resident_io.inc`

`q36_moe_resident_io(h,opaque,count,common_input,inputs,params,results)`：
- 一次 `q36_moe_upload_rows` 上传（二进制缩放后的）输入到 `MOE_RES_INPUT`；
- 逐 item 绑定 8 个常量地址（`params+item*8`）与 3 个固定 `MOE_RES_SCRATCH` 地址，调 `q36_moe_resident_bind` → `model_run`；
- 一次 `q36_moe_receive_rows` 读回 `MOE_RES_OUT` 的 count 行最终结果。

## 4. 数值等价性：把 host 二进制缩放搬进设备

原 `FPGALinear._expert_products`：`data,factor=_scaled(x)` → gate/up MVM → `pairs/factor` → CPU FP32 `silu(gate)*up` → `_scaled(product)` → down MVM → `/factor2`。新链用**精确的 2 的幂 FP16 BN gain / scale 平面**替代 host 算术：

- `gate_bn`/`up_bn` 上传 `identity_bn(512, 1/factor)`：MVM 输出直接回到真实量级；
- ACT 用 `table('silu','optimal')`（等波纹/最优 ACT 表，替代默认 secant 16 段表）—— 这是保证 greedy 输出逐位一致的关键（见第6节）；
- `scale` 平面：`[1,1,512]` FP16 全 `2^8`，把 product 放大回 down MVM 的 FP16 安全域；`down_bn` 用 `identity_bn(2048, 2^-8)` 还原输出；
- 每 item 3 个小平面（64+32+256 B/port）拼成一次 `board.upload` 上传，地址 `MOE_RES_PLANES + item*352`。

`runtime/moe_resident.py::MoeResident.apply` 只接 **decode 调用**（`count<=9` 且 `common_input=True`）；prefill 的大批量 expert_batch 保持原精确路径。`FPGALinear.expert_batch` 开头按 `hasattr(self,'moe_chain')` 切到新链（属性名避开已有的 `self.resident` 常驻权重字典）。CLI `--moe-resident-chain` **默认开启**，`--no-moe-resident-chain` 回退旧路径；`run.json.optimization.moe_resident_chain` 记账。

## 5. 同板 A/B 证据

`tools/compare_moe_resident.py`（`--skip-dialog` 单层微测 / 全量含两臂整网）：

| 层 | 相对 CPU-SiLU batch 输出 rel L2 | cosine | launches batch→chain |
|---|---|---|---|
| 0 | 0.01151 | 0.999936 | 36→72 |
| 1 | 0.00884 | 0.999961 | 36→72 |
| 10 | 0.00795 | 0.999969 | 36→72 |
| 39 | 0.00601 | 0.999982 | 36→72 |

单层误差 0.6~1.2%，来自 ACT/EW 的 16 段近似；启动数翻倍（每 item 7 steps），但原生 DMA 调用下降。

整网（介绍 prompt，64 token，`--no-mtp`，86 槽，`evidence`/`/tmp/moe_resident_ab_v1/SUMMARY.json`）：

| 项 | 旧 batch | 新 resident | 变化 |
|---|---|---|---|
| decode TPS | 1.928 | **2.041** | +5.9% |
| prefill TPS | 1.697 | 1.729 | +1.9% |
| dma_calls | 660,024 | 631,833 | **-4.3%** |
| dma_s | 18.659 | 17.912 | -0.75 s |
| IDs/text | 基准 | **逐位一致** | PASS |

第二 prompt（"请用一句话介绍北京"，64 token）：默认 secant 表时 IDs/text 分叉（ACT 近似累积）；改用 `QWEN36_ACT_TABLE=chebyshev`/`optimal` 后 IDs/text 恢复一致，decode 2.044 / 2.148 TPS（旧 1.969）。把 `table('silu','optimal')` 内置到链 LUT 后不依赖环境变量也逐位一致（`runs/moe_resident_p2_builtin_opt`，decode 2.045）。

MTP 开启（默认 2 草稿、85 槽）同样 IDs/text/MTP 接受率一致（54.545%），decode 1.745→1.755 TPS。

## 6. 限制与部署

- 只覆盖 **decode 的 MoE 专家链**（top8+shared，count=9、common_input）；prefill 专家批、GDN/attention/LN/残差等其它 host 边界**未动**，仍走原有生成图 + host 路径。这是"尽可能多"的第一步，不是整网 40 层全设备链。
- 固定 `SCALE_EXP=8`（2^8 广播），未做逐层自适应缩放；极端输入量级需另行评估。
- ACT 表必须 optimal/chebyshev 才能保持输出一致；se cant 表会在部分 prompt 分叉（已实测）。
- 每 item 启动数 4→7（`model_run` 内 step 增加），速度收益来自省掉的 2 次大数据往返与 host 算术；DCMA 字节略增（BN/scale 小平面）但调用数与 dma_s 下降。
- manifest 仍标 `RESEARCH_ONLY`/`production_promoted=false`：已做 2 prompt ×64 token、MTP 开关、全套回归，但**未做 >128 token 长上下文/多板/广泛质量验收**，不构成广泛精度保证。
- 部署必须携带 `generated_moe_resident/`（`q36_moe_resident.h` + `bindings_moe_resident.h` + manifest），并在目标机重新 `tools/build.py`；Compiler/旧工程不是运行依赖。

## 7. 验收命令

```bash
# 默认即新链（用户 2.019 基线命令，现在应更快且输出一致）
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --no-mtp --backend fpga --moe-backend batch --moe-prefill-groups --expert-slots 86 \
  --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_resident
# 回退旧路径对照：加 --no-moe-resident-chain
# 同板 A/B（含微测 + 两臂整网）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_moe_resident.py --output evidence/my_resident_ab
# Compiler 侧重新生成/导出
python3 -I script/only_hbm/qwen36_moe_resident.py
python3 -I compiler/export_demo.py --demo /home/metachip/junyi/Qwen3.6-35B-A3B-FPGA-Demo
```

全套回归 `/tmp/vkn_wave22/SUMMARY.json`：`CHECKS_PASSED_FOR_REQUESTED_SCOPE`（含新契约 `tests/test_moe_resident_wave22.py`、`moe_resident_micro` 板级步骤、原全部步骤与 2prompt 对话）。

旧工程/工程6/Quant/远端只读，不改 bitstream/驱动/系统配置，共享锁有限等待、不 kill 他人进程；不 commit/push。
