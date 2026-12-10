<!-- Created by hanjunyi -->
# Full attention 的 NPU 对齐：当前状态与可行路径（2026-12-09）

## 事实更正

此前把 "full attention（Q/K norm、RoPE、KV cache、softmax、输出门）" 列为 CPU 侧模块，**描述的是当前 Demo 的实现划分，不是 NPU 或编译器的能力限制**。用户指出：NPU 支持普通 full attention，`qwen3-8b.py` 参考即全 NPU 实现。核对结果：

| 项 | 核对结论 |
|---|---|
| 当前 Demo 的 full attention | `runtime/model.py` 的 full-attention 分支调用 `self.mixers[layer].step(q,k,v)`；`_create_mixers` 对非 `linear_attention` 层赋 `assets.attention(layer,max_tokens)` → `runtime/cpu_math.py::FullAttention`，用 numpy 做 rms_norm/sigmoid gate/partial_rope/KV 数组/einsum scores/softmax/加权和 |
| 当前 Demo 的 manifest | `generated/model_manifest.json` 的 `cpu_boundaries` 明确列出 `'full attention norm/RoPE/KV/softmax/output gate'` |
| 当前 Demo 的 device 侧 | `runtime/fpga.py` 无任何 attention/rope/softmax/kcache ABI；`generated/*.h` 无 attention 图；`runtime/*.inc` 无对应 bridge |
| Compiler 副本的算子 API | `dlavm/op/nn/nn.py` 有 `rms_norm`、`mvm_f16xi4(out_heads=...)`、`rope_qwen`、`kcache2hbm`、`vcache2hbm`、`softmax`、`mvm_f16xf16(w_trp=True)`、`activate`、`mul`、`add` |
| Compiler 副本的 driver | `dlavm/driver/op/nn/ohbm/` 下 `rope.py`、`softmax.py`、`kvcache.py` 均有 `Tasks.Register`（含 OHBM0323 版本回退）；`norm.py`、`mvm.py`、`activate.py`、`elementwise.py` 齐备 |
| 全 NPU 参考 | `Qwen3.6-35B-A3B-Compiler/qwen3-8b.py`（用户从别处拷贝，**只读、不可修改**）的 `qwen3_attention_block()` 用 `rms_norm → mvm_f16xi4(out_heads) → rms_norm(head_num) → rope_qwen → kcache2hbm/vcache2hbm(cache_len=last_token) → mvm_f16xf16(w_trp=True) → softmax → mvm_f16xf16 → mvm_f16xi4(o_proj)`；`qwen3_model()` 用 `ne.Var("last_token", MAX_TOKEN)` 作符号位置变量，走 `backend.build(..., 'hpp')` 主线 |

**结论**：NPU/算子链完整存在，当前 Demo 没接入是历史设计划分（`cpu_boundaries`），不是硬件或编译器限制。因此"GDN 对齐到硬件极限"这一说法只适用于 **GDN 模块的 FP16/INT4 数值精度**，不适用于整网；**full attention 的 NPU 化是一个尚未做、且可做的非 AUX 对齐项**。

## 架构差异（不能照抄 8b 参数）

| | qwen3-8b 参考 | 当前 Qwen3.6-35B-A3B |
|---|---|---|
| hidden / 层数 / 词表 | 4096 / 36 / 151936 | 2048 / 40 / 248320 |
| 层类型 | 全 full attention | 30 linear_attention(GDN) + 10 full attention |
| query / KV heads | 32 / 8，head_dim 128 | 16 / 2，head_dim 256 |
| RoPE | qwen 模式 | **partial RoPE64**（`cpu_math.py::partial_rope`） |
| 输出门 | 参考块里未单列 | **在 q_proj 内**：q_proj=8192 = 16×512（256 q + 256 gate），`sigmoid(gate)` 乘 attention 输出 |
| GQA 展开 | out_heads=[32,8] | KV 需 `repeat 8` 到 16 heads（`cpu_math.py` 的 `np.repeat(...,8,axis=1)`） |
| 缓存 | `cache_len=last_token` 符号变量 | 需要等价的动态/按位置 cache 长度 |
| 主机接口/地址 | 旧 8b 工程资产 | XDMA、`PORT_STRIDE=1<<28`、8GiB 窗口 |

## 可行路径（后续开发，仍走旧主线）

1. 在 Compiler 新增 `script/only_hbm/qwen36_full_attention.py`：`adr` 构图 → `transform.infer_type` → `backend.build` → `get_source`，复用 `compile_graph`。用 `ne.Var` 表达 `last_token`/`cache_len`，或按位置生成一小组图头；命名空间 `q36_fa_*` 避免与现有静态符号冲突。
2. 图内算子链按上表对齐：per-head `rms_norm`、partial RoPE、`kcache2hbm`/`vcache2hbm`、`mvm_f16xf16(w_trp=True)`、`softmax`、`mvm_f16xf16`、`sigmoid(gate)` 乘、`o_proj`；KV cache 的 HBM 层地址需与现有 state/专家缓存/控制区不冲突。
3. `compiler/project.py`/`export_demo.py` 拒绝向工程5/拷贝decode目录写产物；export 到 Demo `generated_fa/`。
4. Demo 增加可选 `--attention-backend device`（或独立 mixer），native bridge 绑定动态 KV cache 地址、调用生成图 `model_run`；默认仍保留 CPU `FullAttention`，不静默替换。
5. 验收：`tools/compare_*` 风格做同板 vs CPU `FullAttention` 的 hidden/state/routes 逐位对拍、长生成 ID/EOS 一致、prefill/decode TPS 对照；CPU 严格精度门不放宽。

## 风险与约束

- 动态 `cache_len` 与 softmax/MVM 的 shape/stride lowering 需要先做编译探针，不能假定 8b 的符号变量路径在本版本 dlavm 完全等价。
- partial RoPE64、q_proj 内输出门、GQA repeat、KV 层地址布局都要单独核对；多head F2W 布局不等价的历史 bug 仍适用。
- 不改 `qwen3-8b.py`、`server_last_token_2048_qwen3_8b-mtp.h`、旧四工程、工程5包或远端代码；不导入冻结 AUX/ELF/PDI；100us guard 与共享锁规则不变。
- 新增文件头注明 Created by hanjunyi；不自动 commit/push。

## 第一优先级编译探针：已完成（2026-12-09）

`Qwen3.6-35B-A3B-Compiler/script/only_hbm/qwen36_full_attention_probe.py` 走 `adr → infer_type → backend.build → get_source`，生成 `output_fa_probe/q36_fa_symbolic.h`、prototxt、bindings 和 manifest；`compiler/backend_build.py` 新增 `compile_symbolic_graph`（不改 `compile_graph`），因原 `binding()` 对 `ne.Var` 形状做 `int()` 会报错，改为把符号形状记成字符串。`tests/test_fa_probe_standalone.py` 干净重建 + C++ 头编译 PASS。

探针结论：
- `ne.Var('token',2048)` / `ne.Var('last_token',2048)` 能穿过 `rope_qwen(last_token=...)`、`kcache2hbm(cache_len=...)`、`mvm_f16xf16(w_trp=True)`、`softmax` 的 infer_type 与 backend.build；生成 239行头、114个 CSB 写，含 `rope_step_1`/`kvcache2hbm_step_2`/`mvm_f16xf16_step_3`/`softmax_step_4`。
- 生成头把位置作为**运行时参数**：`static void model_run(HANDLE& device, int token, int last_token)`，即一张动态图可覆盖不同 cache 长度，不必为每个位置生成一张图。
- 存储按符号上界2048分配（runtime1 0x0e020000 大小8MiB、runtime2 0x0e820000 8MiB、hbm_cache0 0x0ef00000）；这些地址与当前 Demo 的 scratch/control/hbm_cache 布局冲突，**探针未 export、未接入 HAL**。
- 探针形状是 8b 式 `[16, token, 128]`；`nn.rope`/`nn.kvcache2hbm` 的 relation 要求 `dshape[-1]==128`，而 Qwen3.6 的 head_dim 是256，这是正式接入前要跨过的第一道 lowering 约束。

## 状态与下一步

本轮只新增 Compiler 侧探针脚本/API/测试与评估文档，未改动 Demo、任何现有生成图或用户参考文件。真正接入的下一步：① 解决 head_dim256/partial RoPE64 的算子形状约束（可能需按128切分或新增合法 lowering）；② 补 V cache、`mvm_f16xf16(probs, v)`、GQA repeat、q_proj 内 sigmoid 输出门与 o_proj；③ 重新规划 KV cache HBM 地址避免与 state/专家缓存/控制区冲突；④ Demo 加可选 device attention bridge 与同板逐位对拍。

## 接入与逐算子诊断（2026-12-09/10，未提交）

已把 NPU full attention 真正接进 Demo，但**尚未数值等价**，明确标为实验路径：

- Compiler `script/only_hbm/qwen36_full_attention.py` 生成 `output_fa/q36_fa_full.h`（一张端到端符号图：487行、242 CSR 写，`rope_qwen`→`kcache2hbm`/`vcache2hbm`→`mvm_f16xf16(w_trp=True,heads=[32,4])`→`softmax(mask=True)`→`mvm_f16xf16(heads=[32,4])`→`activate(sigmoid)`→`mul`），`bindings_fa.h` 允许 native 重绑全部 storage 符号；`export_demo.py` 复制到 `generated_fa/`；`tests/test_fa_standalone.py` 干净重建/C++编译 PASS。
- Demo 新增 `runtime/fa_io.inc`（`q36_fa_io` + 逐算子 `q36_fa_probe`）、`runtime/fa.py`（`DeviceFullAttention` mixer、分析式 partial-RoPE64 pew 表、sigmoid LUT 上传）、`--attention-backend cpu|device`（**默认 cpu**）、`tests/test_fa_device.py` 与两套回归、CLI 明确警告。o_proj 复用已有 `qwen36_linear_4096_2048` 图。
- 主机边界：256维 head 的 Q/K RMSNorm、128维子头拆分、pew/LUT 上传、o_proj 调度；主体 attention 算术在生成图 `model_run` 内。

实测：
- `evidence/fa_device_first_v2`：NPU attention 对话跑通，无死锁/timeout，首 token 109266、次 6115；prefill 0.635 TPS、decode 0.605 TPS（默认 MoE serial/24槽，短样本）。
- `evidence/fa_device_exact_v1.json`：同板 `numpy FullAttention` vs `device` 的8个 teacher-forced token **FAIL**，hidden relative_l2≈1.0、cosine≈0.1、routes 全不同 → 数值不等价。
- 逐算子 `q36_fa_probe` 定位首个错误源：position=0 时 RoPE 应恒等，但全1输入的 step1 输出有3840/4096 个值变化（±1.41）→ **pew 表打包/内容不对**；step8/9 的 gate 输出只有少量通道有效（max≈0.7285 接近 sigmoid(1)，mean≈0.023）→ **128维子头的 head/port 布局与 `q36_upload_feature`/`q36_receive_feature` 的解释不一致**。

结论：结构、图、bridge、CLI、契约与诊断链都已就位，但**不能作为可用后端或性能结论**。默认 `cpu` 不变，device 打印实验警告，报告/文档标注 exactness NOT achieved。下一步按 30b 参考的 `cos_sin.bin`/`EMBQ_pos_in_HBM` 格式对齐 pew 表、按 `pack_feature`/`norm_ports` 对齐子头 stride，再用 `tools/compare_fa_device.py` 与 `q36_fa_probe` 逐步验收。`production_promoted=false`，未commit/push。

## 最终一轮：LN/RoPE/gate 精度路径与默认切换（未提交）

按用户给的 `QWEN3_LN_CPU_LAYERS`（工程2/30b）思路，把有精度问题的算子留在 CPU 精确路径，其余 attention 算术全部放 NPU：

- host：256维 head 的 Q/K RMSNorm、解析 partial-RoPE64（CPU `partial_rope`）、sigmoid 输出门、两个 2048 子上下文合并成 4096；o_proj 复用已有 `qwen36_linear_4096_2048` 图。
- NPU `q36_fa_full`：4 个 `kcache2hbm`/`vcache2hbm`、QK 两个 GQA `mvm_f16xf16(w_trp=True,heads=[16,2])` + `add`、`softmax(mask=True)`、AV 两个 `mvm_f16xf16(heads=[16,2])`；`QK rsqrt_data=256`（对应 CPU scores/16）、`AV rsqrt_data=1`（AV 无缩放）；`cache_size` 与 30b 生成头一致（reg135=16384、reg136=4096、reg12=2048）。
- 验证过并修掉的：pew 表（position0 RoPE 恒等）、ACT 引擎 head 限制（输出门移 host）、缩放因子、256维 GQA 子头拆分（QK 两次相加、AV 两次输出）。
- `--attention-backend` 默认改为 `device`（方案A/C 都走 NPU attention），CLI 打印实验警告，`cpu` 保留回退。

合成输入同板对拍（varying inputs，layer3）：
- step0 hidden cosine≈1.0、relative_l2≈0.0024（FP16 量化），证明图/布局/缩放/RoPE/门控正确。
- step1 起 relative_l2≈0.64 → **累积 KV cache 逐位等价仍未达成**：硬件 `kcache2hbm` 的 `last_token` 是 30b 式 per-slot 端口/AUX 地址计划语义，CSR-only 单图无法表达多端口累积读（30b 用 `NUM_SLOTS=48` + `QGM_BIND_g_*[slot]` 冻结计划）。

对话实测（同条件 `--no-mtp --moe-backend batch --moe-prefill-groups --expert-slots 86`）：
- 短生成 8 token：device 与 cpu **text/IDs 逐位一致**；decode 1.387 vs 1.475 TPS、prefill 1.323 vs 1.416（device 约 -6%）。
- 长生成 64（EOS）：
  - `evidence/fa_device_long_v1`：24 token，「…很高兴为你提供帮助。」，decode 1.415 TPS。
  - `evidence/fa_cpu_long_v1`：27 token，「…致力于成为你值得信赖的智能助手。」，decode 1.523 TPS。
  - IDs/EOS 不同（EOS 相同 248046），确认长上下文仍受累积 KV cache 精度影响。

**结论**：除 `QWEN3_LN_CPU_LAYERS` 类比的 CPU 精度边界外，full attention 已默认走 NPU，短对话可用；要做到长上下文逐位等价，仍需按 30b 的 per-slot 地址计划（`QGM_BIND_*`/冻结 AUX 语义）实现 KV cache 累积读，这超出当前"不导入冻结 AUX"的主线约束。`production_promoted=false`，未commit/push。

## QWEN3_LN_CPU_LAYERS 开关（未提交）

按用户要求实现工程2式 LN 精度开关，默认 `-1`：

- `QWEN3_LN_CPU_LAYERS=-1`（默认，或任意负数）：所有 LN 走 NPU 生成图；`--ln-cpu-layers` CLI 可覆盖，环境变量同名。
- `QWEN3_LN_CPU_LAYERS=N`（N>=0）：decoder 层 `0..N` 的 LN0/LNQ/LNK/LN1 留在 CPU 精确路径（如 `0` 即1层），其余层与 OutLayer LN 走 NPU。
- Compiler 新增 `script/only_hbm/qwen36_ln.py`：`q36_ln` `[1,1,2048]`、`q36_ln_head_q` `[16,1,256]`、`q36_ln_head_k` `[2,1,256]` 三张 backend.build 图，bindings 自动解析 storage 符号；`export_demo.py` 复制到 `generated_ln/`；`tests/test_ln_standalone.py` 干净重建/C++编译 PASS。
- Demo 新增 `runtime/ln.py`（`parse_ln_cpu_layers`/`cpu_ln_selected`/`pack_ln_weight`/`DeviceRMSNorm`）与 `runtime/ln_io.inc`（`q36_ln_apply`）；`runtime/model.py` 的 `_ln()` 按层选择 CPU/NPU，`runtime/fa.py` 的 Q/K norm 同样按层选择；`tools/generate.py` 增加 `--ln-cpu-layers`，`run.json` 记录 `optimization.ln_cpu_layers`；`tests/test_ln_switch.py` 与两套回归 PASS。
- LN weight/bias 打包按 30b `LN_WEIGHT_AND_BIAS_IN_TRANS_FUNCTION`：int32 字 `(FP16 gain<<16 | FP16 bias0)`，256字/组、每端口每组8字；权重按 (层,类型) 一次性上传到独立 HBM 区。

板级注意：本轮调试中一次错误诊断调用触发 norm 引擎 `R129` completion timeout，之后同一板卡上 MVM 也出现 `R1` timeout（硬件引擎未复位，按约束未重烧 bitstream/改系统配置）。主机侧契约/回归全部 PASS，NPU LN 的板级效果需用户在板卡恢复后按下方命令验证。

## QWEN3_LN_CPU_LAYERS=0 命令修复记录（未提交）

用户执行 `QWEN3_LN_CPU_LAYERS=0 ... tools/generate.py` 报 `ValueError: cannot reshape array of size 1 into shape (2048,)`。两处 Python 侧 bug 已修：

1. `runtime/model.py::_ln` 对 prefill 的 `(tokens,2048)` 批输入没有逐行调用 NPU LN 图（该图一次只处理一个2048向量），输出被压成1维，后续 `for row in normalized` 得到标量。现在按行调用并 `np.stack`，CPU 路径仍整批 `rms_norm`。
2. `runtime/ln.py::pack_ln_weight` 假定 gain 是 `heads*chin`，但 Q/K norm 的 gain 是 per-head 共享的256个值；现在自动 `np.tile` 到 heads。加了 `tests/test_ln_switch.py::test_batch_cpu_ln_keeps_shape` 防回归；主机回归 PASS。

板级状态：norm 引擎此前被一次错误诊断调用 wedge（`R129` completion timeout，随后 MVM 也 `R1` timeout），按约束未重烧 bitstream/改系统配置，故 `0` 的板级效果仍待板卡恢复后由用户验证；`--ln-cpu-layers 39`（所有 decoder LN 留 CPU）可在 NPU LN 图不参与时验证开关与脚本链路。

## R129 复现定位：代码问题（不是需要断电重启）

用户重烧比特流并重启电脑后，`QWEN3_LN_CPU_LAYERS=0` 仍在 `q36_ln_apply(kind=1)` 报 `FPGA completion timeout at R129`。可复现且指向固定代码路径，判定为代码/图问题：

- OHBM0807 的 `Norm_v0807` 用 `device.MAX_CH_per_HEAD=128` 计算 `Head_x_CHout`，而 Qwen3.6 的 Q/K per-head norm 是 256 维/head；`INOUT_HEAD_MODE=1` 下 `LN_MAX_CH_per_HEAD=256` 与 `MAX_CH_per_HEAD=128` 不自洽，生成的 `q36_ln_head_q/k` 图 norm 引擎起不来（reg143=17040386：INOUT_HEAD_MODE=1/Group_Head_Num=4，与数据布局不符）。30b 的 LNQ/LNK 是128维/head，因此工程2能跑。
- 修复：Q/K per-head RMSNorm 全部留在 CPU 精确路径（等同30b把LNQ/LNK放CPU的做法，且范围更大）；`DeviceRMSNorm.apply` 只允许 kind0（普通 `[1,1,2048]` LN 图）；`runtime/model.py` 不再把 ln_device 传给 DeviceFullAttention；`QWEN3_LN_CPU_LAYERS` 开关仍按层控制普通LN的CPU/NPU选择，默认-1、0=1层CPU。
- `tests/test_ln_switch.py::test_runtime_never_calls_unsupported_head_ln` 防回归；主机回归 PASS。
- 本机在此后的诊断中又被一次错误 LN 调用 wedge（连 `--ln-cpu-layers 39` 全CPU LN 的 MVM 也报 R1 timeout），这是本机板卡状态，不是用户命令的问题；按约束未断电/重烧/改系统配置。用户侧已重烧+重启，修完代码后不需要再断电彻底重启。

## 修复后仍报 R1：板卡引擎状态，不是代码

用户修完后重跑 `QWEN3_LN_CPU_LAYERS=0` 报 `FPGA completion timeout at R1`，位置是 prefill 的第一个 `qwen36_gdn_projection` MVM（普通 MVM 引擎），此时 `0` 的 layer0 LN 走 CPU、尚未调用任何 NPU LN 图。本机以 `QWEN3_LN_CPU_LAYERS=39`（所有 decoder LN 在 CPU、无 NPU LN 调用）跑 `tools/compare_gdn_kn.py` 同样报 R1，且无外部进程占用 `/dev/xdma0_*`。判定为先前 `R129` 挂死后 norm/MVM 引擎未复位（板卡状态），代码路径无 CSR 写在此报错之前。需按用户流程重烧/重启；软重启若不复位 PCIe 则需断电彻底重启。重启后先用 `--ln-cpu-layers 39` 的健康检查确认 MVM 引擎恢复，再跑配置0命令。本轮未改代码、未提交。

## QWEN3_LN_CPU_LAYERS=0 乱文根因与修复（不是断电问题）

用户重烧+重启后命令可跑但输出重复乱文。确认是代码问题，不是板卡状态（健康检查 `compare_gdn_kn.py` PASS）。已修三处：

1. LN 权重平面编码错误：`runtime/cpu_math.py::rms_norm` 默认 `zero_centered=True`，实际增益 `1+w`；`pack_ln_weight` 之前误打包 `2*w`。合成对拍（ramp gain）从 cosine0.99/rel_l2 0.143~0.495 变为 **cosine1.0/rel_l2≈0.00066（FP16量化）**，真实 `block00.input_layernorm` gain 同样 rel_l2≈0.00067、cosine≈1.0。加了 `test_ln_weight_uses_one_plus_gain` 契约。
2. `q36_ln_head_q/k`（256维/head）与 OHBM0807 norm lowering 的 `MAX_CH_per_HEAD=128` 不兼容 → R129（上一节已改为 Q/K norm 全 CPU）。
3. `runtime/fa_io.inc` 的 KV cache 地址用物理层号 3..39 乘 `0x20000`，越过每口 `0x10000000` 上限并落到别的 port；改为满注意力层槽位 `layer/4`。

剩余差异：`QWEN3_LN_CPU_LAYERS=0`（NPU LN）与 `39`（全CPU LN）在相同 NPU attention 后端下短对话仍不等价（0: 「你好！我是通义，由博」，39: 「你好！我是通义千问，」；decode 1.213 vs 1.388 TPS）。逐层对拍显示前30层 rel_l2≈0.001~0.06（FP16 LN量化累积），31层后跳到0.27~0.35，主因是已记录的**累积 KV cache 逐位等价未达成**（30b式 per-slot 地址计划）与量化误差被 attention 放大。因此配置0属于实验路径，不保证与 CPU LN 基线一致；要正确生成结果用 `--ln-cpu-layers 39` 或 `--attention-backend cpu`。不需要断电彻底重启。未commit/push。

## 用户验证：QWEN3_LN_CPU_LAYERS=30 正常，0 异常

- 复现实测：同条件下 `30` 与 `39` 前8个生成ID逐位一致（[109266,6115,103724,95974,96359,96617,96094,3709]，「你好！我是通义千问，」），且与 CPU-attention 基线前8个一致；`0` 从第6个token开始分叉（3709 vs 96617），输出「你好！我是通义，由博…」。
- 机制：NPU LN 单算子已修到 FP16 量化级别（rel_l2≈0.00066），但40层累积 + 已记录的 NPU attention 累积 KV cache 不等价（step1 rel_l2≈0.64）会在约第30层后跨过 MoE 路由阈值，导致乱文。CPU 保留前31层 LN 能把 hidden 误差压在阈值内。30b 工程2「1层CPU LN即可」是它的 head_dim128 + per-slot AUX 计划 + 正常 NPU attention 下的结论，不能直接照搬到本模型。
- 尝试过给 KV cache 绑定加高地址位（`q36_fa_set_cache_high`，0/0x1f/0x0f/0x01），varying 合成对拍结果完全不变，说明该方向不能修累积 cache；保留为诊断开关，不作提速/精度结论。
- 结论：**`QWEN3_LN_CPU_LAYERS=30` 是当前验证过的正确配置**；默认 -1 与 0 保留语义但属实验路径。板卡健康（compare_gdn_kn PASS），不需要断电重启。

## 累积 KV cache 诊断门与失败假设记录（未提交，接在第十波之后）

为了不让后续重复试错，把剩余 gap 固化成可复现诊断并清掉无效实验开关：

- 新增 `tools/diagnose_fa_kv.py`：同板 CPU FullAttention vs `q36_fa_full` 用同一组 varying 合成输入跑 layer3，逐 token 打印 hidden cosine/relative_l2，输出 JSON 记 `step0_relative_l2` 与 `first_divergent_step`。`evidence/fa_kv_gap_v1.json`：step0 rel_l2≈0.00246（FP16量化），step1≈0.642、step2≈0.723、step3≈0.769；`first_divergent_step=1`。工具状态为 `DIAGNOSTIC`（不是精度门槛，不放宽任何阈值），已加入 `verify_gdn_kn.py` 的板级步骤 `kv_gap_diagnostic`。
- 生产桥 `runtime/fa_io.inc` 清掉三组无效诊断开关：`q36_fa_set_cache_stride`、`q36_fa_set_cache_high`、`q36_fa_set_slot_comp`，保留 `q36_fa_probe` 逐算子调试 ABI。
- 失败的假设（不要再重复）：
  - cache token stride 扫 0/8/32/256/4096/16384 以及 port-stride `1<<28`；
  - `addr_high32bits` 高字节 0x1f/0x0f/0x01；
  - 30b 式 per-slot port 补偿 `-last_token<<28` 配 S=8/32/64/128/256/512/1024/2048/4096/8192/16384。全部不改变 step1 的 rel_l2≈0.642（个别更差）。
- 结论：单图 CSR-only 路径无法表达 30b 式 per-slot 地址计划；要修累积 KV cache 需要按位置生成/重绑定地址计划（AUX-like），或改由 host 直接上传完整累积 cache 的 weight layout 并调用生成图的单个 step 调度。两者都是下一阶段工作；`tests/test_fa_device.py::test_no_failed_slot_switch_in_production` 保证无效开关不再回到生产桥。本轮未改默认、未提速、未提交。
