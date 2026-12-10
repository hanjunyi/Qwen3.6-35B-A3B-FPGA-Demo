<!-- Created by hanjunyi -->
# GDN 与工程5对齐状态、可迁移项、CPU算子审计

日期：2026-12-10。范围：本机 `Qwen3.6-35B-A3B-FPGA-Demo` 与工程5 `vhk158_text24_release_20261208`（Qwen3.5-2B Text24，valid18/物理T64、32×256bit/100MHz、固定PDI/QDMA/AUX）。本文只做核对与清单化，不改已有代码，不提交/推送。

## 1. 对齐状态

| 工程5要点 | 本机状态 | 说明 |
|---|---|---|
| K搬运 R139 `32→1`（位置19–36 的288条） | **架构等价已做** | `c-k-narrow` 是 `8→1` 的host控制搬运（128维head/8有效端口），`bit_exact_engineering5_port=false`；descriptor位级patch明确不做 |
| 位置18冷步供正零、暖步复用padding | **已做** | 会话级 `kn_padding_ready/generation`，冷witness、可选warm witness；`cold_calls=1`、`witness_failures=0` |
| 暖步启动/组数不变 | **已做（语义等价）** | recurrence 196 START、全GDN215 START，与`c-full-stage`相同；无AUX组 |
| R65–R67 合写 | **非AUX类比已做** | `csb_burst=True` 生成 `CSB_Write_Burst_16`，MVM侧 `CSB_Write_Burst_33`；同板A/B逐位一致、无速度收益 |
| R73 独立启动 / R64/R129 完成栅栏 | **已对齐（精简后）** | 唯一栅栏是写 start 后一次 MMIO 读回（`q36_posted_write_flush`）+ 生成图 `CSB_Read` 轮询；100us 固定等待/adaptive/所有 guard 开关已删除，见 WAVE16_GUARD_CLEANUP.md |
| K搬运宽度与AXI span下降、10,496周期/步省 | **部分等价** | 连续非K布局、窄端口，暖步H2C降约120–204 calls/步；未做R139级周期归因 |
| 8,928 K padding正零窗验收 | **逐窗审计已做** | 按32B HBM行逐窗计数/失败窗计数（`witness_windows`/`witness_failed_windows`）；板级11264窗与801792窗均0失败；不宣称复现工程5固定样本数字 |
| 331 AUX组 / 10,582启动/token | **不做（AUX绑定）** | 主线是 generated `model_run` CSR，不导入冻结AUX/ELF/PDI |
| P4 case_trp 联合常驻 prefill / 30,768命令/1,962组 | **部分** | `--prefill-chunk`(默认32) + `--moe-backend batch --moe-prefill-groups`；无冻结组计划 |
| 一次联合冷载 + 权重/固定表/Embedding常驻 | **不做** | 16.89GiB权重 > 8GiB窗口；XDMA vs QDMA；`zero_model_dma_claim=false` |
| 整机零模型DMA (0次0B) | **不做** |  routed experts 仍流式加载：`expert_upload_bytes`≈6.5GB/长生成 |
| State/Conv/KV/首Tail原址交接 | **未做** | 每个图边界仍跨host：`numeric()`/`recurrent()` 上传-执行-读回 |
| 固定 valid18/物理T64 Neumann chunk prefill | **未做** | 没有固定T64整图/AUX计划 |
| ABBA配对/VCS三臂位级/Greedy20验收 | **部分** | 同板8步、16-token teacher-forced、grouped/serial/reset、强制回退、长生成ID一致；无VCS/ABBA |
| 13.733 TPS / +1.95% | **未对齐** | 本机 `c-k-narrow` decode≈0.611TPS（guard100）或 fast-start≈1.40TPS；不宣称性能等价 |
| 首消费者窄读 / 逐Head EW / Delta紧凑步长 / Prediction VC多head合批 | **部分或不做** | 首消费者窄读以 `narrow_read_skips` 等价实现；后三项工程5自己也收口，本机 `c-k-multihead` 同板F2W字节不等，失败保留 |
| A/B N32 投影读面 512→32 | **天然对齐** | 生成头 a/b 的 CSR `CHout=32`；`heads=[16,2]` GQA语义正确 |
| `QWEN3_LN_CPU_LAYERS` 类LN精度开关 | **已做（本机扩展）** | 默认-1全NPU LN；N>=0 层0..N普通LN留CPU；验证过配置30 |
| full attention 走NPU | **已做但未数值等价** | `q36_fa_full` 图：KV cache/QK/softmax/AV；step0 rel_l2≈0.0025，step1≈0.642（累积KV cache gap） |

## 2. 可迁移但尚未实现（按"是否绑定AUX"分层）

### 2A. 不依赖冻结AUX、值得做（低配CPU板卡收益最大）

1. **无host重排的GDN常驻执行链**：把 `conv_silu -> l2norm/gates -> 递推 -> gated_norm` 串成一次native调度，中间结果留HBM，由生成图的 `model_run`/step函数用binding地址交接，省掉当前每个 `numeric()`/`recurrent()` 的 C2H+H2C 往返（当前 `c_full.py::_step` 有约6次中间host边界/层）。这是工程5"State/Conv/KV原址交接"的可移植内核，不动bitstream/AUX。
2. **累积 KV cache 逐位等价**：`tools/diagnose_fa_kv.py` 已固化 gap（step1 rel_l2≈0.642）；需按位置生成/重绑定地址计划（AUX-like但不导入冻结计划），或host直接上传完整累积cache的weight layout并调度生成图的单个step。已排除的失败假设见 `FULL_ATTENTION_NPU_ALIGNMENT.md`。
3. ~~**固定T64 chunk-prefill的非AUX部分**~~ **已做（纯软件层）**：`Decoder` 代际票据 + `runtime/ticket_audit.py` 按层 chronology 审计 + `tools/verify_gdn_tickets.py`，`run.json`/`KN_REPORT.json` 记 `gdn_tickets`；见 WAVE15_ALIGNMENT.md 第2节。不动整图分组/AUX。
4. ~~**工程5式逐窗审计**~~ **已做**：32B 行逐窗计数与失败窗计数，板级11264/801792窗0失败；ABBA 配对报告在 `tools/compare_gdn_dialogs.py` 已有，见 WAVE15_ALIGNMENT.md 第1节。
5. ~~**R73独立启动的安全等价**~~ **已做**：第13次提交的 `flush` posted-write 栅栏默认 + `tools/probe_start_fence.py` preflight + 多prompt/ABBA 验收；`adaptive` 失败保留，fixed/100us 回退保留。

### 2B. 绑定工程5冻结PDI/AUX/QDMA，按既有约束明确不做

- R139 descriptor位级patch、`kn_aux_plan.py` 288条、`FROZEN_AUX_PAYLOADS`/ELF/PDI导入、QDMA替换XDMA。
- 一次联合冷载 / 整机零模型DMA / 常驻Embedding(30.3MiB/口) / R40行址控制beat / 固定资产区间重定位 / 板内EW清零90平面。
- 331 AUX组调度、1,962 prefill组、10,582启动/token的冻结计划。
- `production_promoted`、13.733TPS、valid18/T64固定样本复现。

## 3. 当前各GDN路径里仍在 CPU 的算子与 NPU 可行性

### 3A. 默认 `numpy`/`cpp`（方案A）

`runtime/cpu_math.py::GDN.step` **整段GDN核心都在CPU FP32**：conv4滑窗乘加、SiLU、Q/K L2Norm、beta sigmoid、g=-rate*softplus(a+dt)、exp(g)衰减、state*=decay、prediction=sum(state*k)、delta=(v-prediction)*beta、state+=k*delta、y=sum(state*q)、gated RMSNorm*SiLU(z)。NPU只做投影/专家/LM head。
可行性：**已存在NPU替代**——`generated_c/`（q36_c_conv4、q36_c_activate、q36_c_l2norm、q36_c_gates、q36_c_gated_norm）与 `generated_gdn_kn/`（decay/read/delta/outer/update、conv_silu）就是这些算子的真实 backend.build 图；切到 `c-full-stage`/`c-k-narrow` 即可。阻碍是 C-family 的 CPU FP32 严格精度门 FAIL（hidden≈4.96%、state≈2.72%），不是算子缺失。低配板卡应优先用 `c-k-narrow` 而不是 A。

### 3B. `c-full`/`c-full-stage`/`c-k-narrow`（C-family，推荐给低CPU板）

**已在NPU**：conv4+SiLU、Q/K L2Norm、gates(softplus/exp/sigmoid)、state递推(decay/read/outer/update/delta)、gated norm；`c-k-narrow` 另加窄控制搬运；普通LN可由 `generated_ln` 走NPU（`QWEN3_LN_CPU_LAYERS=-1`）。

**仍在CPU（多为格式/布局，少量算术）**：
| 位置 | CPU动作 | 是否算术 | NPU可行性 |
|---|---|---|---|
| `runtime/c_validation.py::scaled_norm_rows` | epsilon通道填入 + 二进制幂行缩放 | 格式准备（非归约） | 可合并进生成图前导EW/scale图；收益小 |
| `c_full.py::_step` | `np.concatenate/reshape/np.repeat/fp32`、`zp`零填充 | 布局 | 可由native桥按stride直写，省host拷贝 |
| `c_validation.py::recurrent_inputs` | value×1024、query×16范围检查、alpha/beta区间守卫 | 缩放/校验 | 已由 `q36_kn_pack_control` 在native侧做FP16缩放；校验可留host |
| `runtime/gdn_kn_io.inc::q36_kn_pack_control` | alpha广播模板（32次FP16转换+fill）、K列lane0、tail四字段打包 | FP16转换+布局 | 可用生成图 `nn.elementwise`/广播stride=0做alpha区；但EW weight stride语义未验证 |
| `runtime/c_numeric_api.inc`、`runtime/fa_io.inc`、`runtime/ln_io.inc` | 上传/读回/绑定地址 | DMA桥 | 必然在host；第2A-1项可把中间往返消掉 |
| `runtime/ln.py::pack_ln_weight` | LN权重平面(1+w)打包后一次上传 | 一次性格式转换 | 已一次性，非每token；可忽略 |
| `runtime/model.py::_ln`（`QWEN3_LN_CPU_LAYERS=N`选中的层） | CPU `rms_norm` | **是** | `generated_ln/q36_ln` 已能算（合成 rel_l2≈0.00066）；但40层累积+累积KV gap使 `0`/`-1` 输出异常，验证过配置是30层留CPU |
| `runtime/model.py` | embedding查表、`top8`路由、`silu(gate)*up`、`sigmoid(scalar)`、残差相加、MoE加权合并 | **是（MoE/整网侧）** | 部分已有NPU：router/LM head/non-routed/shared常驻，`--moe-backend device` 有FP16 BN路由与设备累加；SiLU/merge仍CPU，`--fused-experts` 有NPU SiLU近似链（精度未验收） |

### 3C. NPU attention mixer `runtime/fa.py::DeviceFullAttention`（GDN之外的attention，但影响GDN层间hidden）

**已在NPU**：KV cache写入、QK^T、causal softmax、AV，普通LN（按开关）。

**仍在CPU的算术**：
| CPU算子 | 位置 | NPU可行性 |
|---|---|---|
| Q/K per-head RMSNorm (256维/head) | `fa.py::step` 的 `rms_norm(qg[:,:256],q_norm)` / `rms_norm(k,k_norm)` | **可做但要换图**：现有 `q36_ln_head_q/k` 因 `MAX_CH_per_HEAD=128` 与256维head冲突会 `R129` timeout；应改用512宽pad的 `nn.norm` 图（类似 `q36_c_l2norm` 的 `[1,32,512]` 形态，已验证可用）。当前全留CPU |
| analytic `partial_rope64`（cos/sin解析旋转） | `fa.py::step` 调 `cpu_math.partial_rope` | **可做**：dlavm 有 `nn.rope`/`rope_qwen` + pew表；把前64维按qwen配对重排成128维子头后由 `rope_qwen` 旋转，第二128子头不旋转（当前 `q36_fa_full` 图已去掉rope步骤）。需板级验配对布局 |
| sigmoid输出门 | `fa.py::step` 的 `sigmoid(gate[:, :128])`/`sigmoid(gate[:,128:])` | **可做**：`generated_c/q36_c_activate`（8192通道ACT表）或 `nn.activate`；早先放进 `q36_fa_full` 图时因head布局只有1/16通道有效而移到CPU；用8192通道平铺可绕开 |
| context两半concat成4096 | `fa.py::step` | 布局，可由native桥直接写o_proj输入 |
| host 8输入打包/LN权重上传/DMA调度 | `fa_io.inc`、`ln_io.inc` | 必然host；可用第2A-1项减少边界 |

### 3D. 第3C三项 NPU 化已落地（新增未提交，RESEARCH_ONLY）

Compiler `script/only_hbm/qwen36_fa_offload.py` 用同一条 `adr -> infer_type -> backend.build -> get_source` 主线生成 `output_fa_offload/` 五张真图，export 到 Demo `generated_fa_offload/`；Demo `runtime/fa_offload_io.inc` 只做特征上传/地址绑定/读回，`runtime/fa_offload.py` 做确定性格式准备与共享 `FAOffload` 实例，`--fa-npu-offload` 显式启用（默认关闭，不改变已验证基线）。

| 图 | 原CPU算子 | 做法 |
|---|---|---|
| `q36_fa_qnorm`/`q36_fa_knorm` | Q/K per-head RMSNorm | `nn.rms_norm([1,16/2,512],gain[1024],logical_channels=256)`，256维head零pad到512宽物理行，用与 `q36_c_l2norm` 相同的 `logical_channels` lowering 保住归约系数；权重平面 `1+w` |
| `q36_fa_rope_q`/`q36_fa_rope_k` | analytic `partial_rope64` | `nn.rope_qwen([16/2,1,128],pew,last_token=position)`；把前64维按qwen配对 (i,i+64) 重排后由硬件旋转，后64维原样恢复；pew表 `[cos64|sin64]` FP16/位置，8端口×65536B，一次上传 |
| `q36_fa_gate_mul` | sigmoid输出门 | `nn.mul(context[1,1,8192],nn.activate(gate[8192],sigmoid))`；16×256张量平铺为16×512行绕开ACT head布局限制，使用现有128B sigmoid表 |

同板证据（共享锁有限等待，不kill、不改bitstream）：
- `tools/probe_fa_rope.py` → `evidence/fa_rope_format_v2.json` PASS：identity/rotation/position-ramp 三种受控pew平面证明标准 `q36_upload_feature` 布局、8端口×[2048,16] pew格式及CPU `rotate_half` 符号约定；`sin_sign=+1` 为正确约定。
- `tools/probe_fa_offload.py` → `evidence/fa_offload_probe_v3.json`：qnorm relative L2 0.005884、knorm 0.005509、rope 0.000209–0.000595、gate_mul 0.003900（FP16/16段ACT量级），硬件rope约定 `cpu_plus`。
- `tools/compare_fa_offload.py --steps 4` → `evidence/fa_offload_ab_v1.json` PASS：offload 与 host 精度路径每步 relative L2≈0.00389，step0 对CPU参考0.005（原host路径0.00246）；step1+ 已知累积KV gap两臂一致，不放宽任何门槛。
- 整网 A/B（同prompt/`QWEN3_LN_CPU_LAYERS=30`）：8token IDs `[109266,6115,103724,95974,96359,96617,96094,3709]` 逐位一致；`--max-new-tokens 64` 长生成两臂均为24个ID/EOS且 text 完全一致（`你好！我是通义千问，由阿里云通义实验室独立研发的大语言模型，很高兴为你提供帮助！`），offload decode 1.193 vs 1.322 TPS、prefill 1.157 vs 1.209 TPS；短对话 decode 1.128 vs 1.278、prefill 1.027 vs 1.119 TPS。高配CPU主机上略慢，价值在于低配板卡把host算术搬到NPU，不宣称提速。

`run.json` 增加 `fa_offload`（五张图调用次数、rope符号、20个LN权重平面、`RESEARCH_ONLY`、`production_promoted=false`）；契约 `tests/test_fa_offload.py`、Compiler `tests/test_fa_offload_standalone.py` PASS；`tools/verify_gdn_kn.py` 增加 `fa_offload_ab` 与 `fa_rope_format` 两步。

## 4. 面向"低配CPU板"的优先顺序

1. `c-k-narrow` + `--gdn-fast-start`（已是NPU GDN主链，避免方案A的CPU FP32核心）；`QWEN3_LN_CPU_LAYERS=30` 是当前验证过的精度配置。
2. ~~把 Q/K norm、partial-RoPE64、sigmoid输出门三项CPU算术迁到NPU~~ **已完成（见3D）**，同板数值对拍与短对话ID一致；默认仍关闭，`--fa-npu-offload` 显式启用，未推广为默认。
3. ~~做第2A-1的"无host重排GDN常驻链"~~ 最大边界已单图融合；拷贝核对 30b/工程5/dlavm 后确认剩余边界需要可合成的 HBM layout/stride 算子，`adr.reshape`/`split` 在 infer_type 失败，见 WAVE14_ALIGNMENT.md 第3节。
4. ~~修累积KV cache~~ 两条候选路径（旧图 host 补 cache 平面、新 host-managed 生成步调度图）同板实测均 `proven=false`，gap 未变，见 WAVE13_ALIGNMENT.md 第3节；需要 30b 级 per-slot 地址计划证据。
5. MoE 侧 residual/gate 合并已 NPU 化并通过同板 A/B（`--moe-npu-merge`，实验路径，末 token 有差异）；`silu(gate)*up`、top8/加权合并仍精度未验收，见 WAVE13_ALIGNMENT.md 第4节。

## 5. 不变约束

旧四工程、工程5包、`qwen3-8b.py`、远端服务器代码只读；不导入冻结AUX/ELF/PDI，不改bitstream/驱动/系统配置；共享锁有限等待、不kill他人进程；新增文件头注明 Created by hanjunyi；本审计不commit/push。
