<!-- Created by hanjunyi -->
# Qwen3.6-35B-A3B FPGA Demo：GDN 方案 A / B / C 设计与比较

- 分析日期：2026-12-03
- 状态：设计阶段，尚未执行开发、编译、权重转换或上板验证。
- 范围：首版建议纯文本、batch=1、短上下文、greedy 自回归；视觉、MTP 暂不接入。
- 原则：旧工程只读；所有新增实现和产物放在本 demo 目录；新增文件标注 `Created by hanjunyi`。
- 本文依据：本机模型配置、部分 safetensors 头部元数据、本机 Transformers 参考实现、编译器核心算子实现、寄存器 Excel，以及旧工程文档和部分运行器/生成头文件。未加载整个模型，未进行全量工程扫描。

## 目录

1. [结论](#1-结论)
2. [模型与 GDN 数学语义](#2-模型与-gdn-数学语义)
3. [方案 A：NPU 大投影 + CPU 完整 GDN 动态核心](#3-方案-anpu-大投影--cpu-完整-gdn-动态核心推荐首版)
4. [方案 B：CPU 小算子 + NPU GDN 状态核心](#4-方案-bcpu-小算子--npu-gdn-状态核心后续优化候选)
5. [方案 C：尽量全 NPU 的 GDN 组合实现](#5-方案-c尽量全-npu-的-gdn-组合实现研究路线)
6. [A/B/C 对照](#6-abc-对照)
7. [与工程4的比较](#7-与工程4的比较)
8. [GDN 之外的必做适配](#8-gdn-之外的必做适配)
9. [编译和目录设计](#9-编译和目录设计)
10. [量化合同与验证计划](#10-量化合同与验证计划)
11. [证据入口](#11-证据入口)

## 1. 结论

**首版推荐方案 A。** 先保留 GDN 的数学语义，用 CPU FP32 状态避免长期递推精度和复杂动态布局问题；NPU 承担 Q/K/V/Z/out 等大投影，以及 routed/shared expert 的大矩阵。

方案 B 只有在布局微测试和长序列数值验证通过、总耗时优于 A 时才升级为默认后端。方案 C 和 Neumann 长 prefill 作为后续研究路线，不作为首版唯一交付路径。

NPU 没有原生 GDN 指令，但 FP16 动态矩阵乘、EW、RMSNorm 和 ACT 给出了组合映射的基础。不能把“没有原生 GDN”理解为“完全不能运行”，也不能把“图能表达”理解为“当前 FPGA 已经正确且高效支持”。

## 2. 模型与 GDN 数学语义

### 2.1 已确认的文本模型尺寸

| 项目 | 数值 |
|---|---:|
| Hidden size | 2048 |
| Decoder 层数 | 40 |
| GDN / full attention 层数 | 30 / 10 |
| 层顺序 | 每三个 GDN 接一个 full attention |
| GDN Q/K heads | 16 |
| GDN value heads | 32 |
| GDN key/value head dim | 128 / 128 |
| Causal depthwise conv kernel | 4 |
| Full attention Q / KV heads | 16 / 2 |
| Full attention head dim | 256 |
| Routed experts / top-k | 256 / 8 |
| Routed / shared intermediate size | 512 / 512 |
| Vocabulary | 248320 |

GDN 权重形状：

- `in_proj_qkv.weight [8192,2048]`：Q=2048、K=2048、V=4096。
- `in_proj_z.weight [4096,2048]`。
- `in_proj_a/b.weight` 各 `[32,2048]`。
- `out_proj.weight [2048,4096]`。
- `conv1d.weight [8192,1,4]`。
- `A_log`、`dt_bias` 各 32 元素。
- GDN gated norm 权重 128 元素，逐 value head 使用。

16 个 Q/K head 分别服务两个连续的 value head：value head h 使用 Q/K head floor(h/2)。这不意味着必须物理复制 Q/K；CPU 可以直接使用索引，但 NPU 是否可共享权重/输入要按物理布局验证。

### 2.2 单 token 核心递推

令每个 value head 的状态 `S[128,128]`，第一维 key、第二维 value。

1. Q/K/V 投影结果先做 causal depthwise conv，再做 SiLU。
2. Q/K 做 L2 normalization；Q 再乘 `1/sqrt(128)`。
3. `beta = sigmoid(b)`。
4. `g = -exp(A_log) * softplus(a + dt_bias)`，`alpha = exp(g)`。
5. `S_decay = alpha * S_prev`。
6. `prediction = k^T * S_decay`。
7. `delta = beta * (v - prediction)`。
8. `S_new = S_decay + k * delta^T`。
9. `y = q^T * S_new`。
10. `u = RMSNormGated(y,z) = RMSNorm(y; direct_weight) * SiLU(z)`。
11. `output = out_proj(u)`。

**该递推不需要矩阵求逆或三角求解。** 三角求解属于 chunk/prefill 的并行化组织方式，不是单 token GDN 定义中的必需算子。

### 2.3 精度和顺序要求

- 状态读取必须使用衰减后的旧状态；输出必须使用更新后的新状态。
- 普通 decoder RMSNorm、full attention Q/K Norm 使用 `1 + weight`；GDN gated RMSNorm 使用直接的 `weight`，不能混用。
- conv history 保存的是卷积前的原始投影历史，不是卷积后 SiLU 的输出。
- 4-tap 卷积至少需要前三帧历史。可以用三帧 ring buffer，或者沿用四帧 cache 接口；抽头顺序和写回时机必须对齐参考实现。
- Padding token 不推进 conv/state；prefill 的最后有效状态直接作为 decode 初态。

## 3. 方案 A：NPU 大投影 + CPU 完整 GDN 动态核心（推荐首版）

### 3.1 分工

| 运算 | 执行位置 | 说明 |
|---|---|---|
| Decoder input RMSNorm | NPU，保留 CPU fallback | 验证 `1+weight`、统计维度和 epsilon |
| Q/K/V 大投影 | NPU | 可拆分 Q/K/V 权重分别输出，避免未经验证的 split |
| Z 大投影 | NPU | 与 QKV 共用 normalized hidden |
| a/b 小投影 | CPU 或普通小输出 NPU MVM | CPU 方案需读取 normalized hidden；不为头结构将 32 行扩展到 4096 行 |
| conv + SiLU | CPU | 原始投影历史常驻 CPU |
| Q/K L2Norm | CPU FP32 | 避免 RMSNorm/L2Norm epsilon 不一致 |
| Q/K 16→32 映射 | CPU | 使用索引共享，通常不需要复制 |
| beta、g、alpha | CPU FP32 | 敏感小算子；A_log 的 exp 可预计算 |
| 状态衰减、预测、delta、outer product、更新、输出 | CPU | 状态长期 FP32 常驻，不经 PCIe 往返 |
| GDN gated RMSNorm + SiLU(Z) | CPU | 与核心合并，减少边界 |
| GDN out projection | NPU | CPU 结果转 FP16，按指定 HBM layout 写回 |
| Attention residual add | NPU，保留 CPU fallback | 验证物理布局一致性 |
| MoE norm、routed/shared 大矩阵 | NPU | 独立 MoE 路径 |
| Router top8、归一化、缓存管理 | CPU | 256 logits，不沿用 128 固定合同 |

### 3.2 Decode 数据流

1. NPU 输入 norm，得到 normalized hidden。
2. NPU 执行 QKV、Z；a/b 若选 NPU 小 MVM也在本段执行。
3. 等待投影完成后，把投影输出读回预分配 CPU buffer。
4. CPU 统一 unpack，更新 conv history，计算 conv/SiLU、L2Norm、gates。
5. CPU 对 32 个 value head 执行 FP32 GDN 状态递推。
6. CPU 计算 gated norm，pack 为 NPU out projection 所需的 feature layout。
7. 写回 gated output，NPU 执行 out projection 和 residual。
8. NPU/CPU 按 MoE 合同继续执行下一子层。

边界应集中为“投影段→CPU 核心→out projection 段”，不要每个小算子单独 DMA。

### 3.3 Prefill 数据流

按层批量执行：

1. NPU 对一批真实 token 做 norm、QKV/Z 投影。
2. CPU 按 token 原始顺序执行 conv 和递推状态；不依赖 Neumann。
3. CPU 将所有 gated outputs 批量打包写回。
4. NPU 批量 out projection。
5. MoE 根据该层实际路由执行；可以按专家组织 token 以复用权重，但必须正确 scatter/累加。
6. 下一层消费完整的本层 hidden。

内存不足时按块处理；块之间必须连续维护 conv/state。序列超过一批的长度不意味着要改变 GDN 数学算法。

### 3.4 状态和通信估算

- 单层状态：`32*128*128*4 = 2 MiB`。
- 30 层 FP32 状态：**60 MiB / session**。
- 三帧原始 conv history 若 FP32：30 层约 **2.81 MiB / session**。
- a/b 在 NPU 时，一层逻辑 FP16 边界：QKV 16 KiB + Z 8 KiB + a/b 128 B + 回写 u 8 KiB。
- 30 层约 **0.94 MiB/token**，不含 padding 和 DMA 调用开销。
- a/b 在 CPU 时还需读取 normalized hidden，约增加 120 KiB/token（30 层合计）。

这些是逻辑估算，不是实测性能；物理 layout、每端口最小传输和对齐可能放大流量。

### 3.5 优点

- 保留 GDN 原数学语义，不引入 Neumann 算法近似。
- FP32 长期状态，便于定位量化误差与状态误差。
- 避开 NPU state feature/weight 互转和逐 head 广播。
- Prefill/decode 可以共用一份 CPU 递推参考。
- 大矩阵仍在 NPU，不是整层/整网 CPU 模拟。

### 3.6 限制与未知

- CPU 核心和 PCIe 边界带来开销；需实测是否成为瓶颈。
- NPU 投影输出是 FP16，CPU FP32 状态不能恢复投影阶段丢失的精度。
- CPU SIMD/多线程策略未实现、未测；不能承诺 token/s。
- Norm、投影、专家矩阵本身仍需板级验证；A 不自动消除这些已有问题。

### 3.7 准入

- 单层连续 token 的 conv、beta/alpha、state、y、u、hidden 对拍通过。
- 不同 prefill 分块方式产生的最终状态和后续 decode 在约定数值误差内一致。
- 多会话、reset、padding、首 token 状态正确。
- 记录 CPU math、unpack/pack、DMA、NPU 和专家 miss 分项计时。

## 4. 方案 B：CPU 小算子 + NPU GDN 状态核心（后续优化候选）

### 4.1 分工

CPU：conv、SiLU、Q/K L2Norm、beta/alpha、Q/K head 映射、必要的 layout packing；首轮建议 gated RMSNorm 也留 CPU。

NPU：QKV/Z/out 大投影，以及状态衰减、prediction、delta、outer product、state add、output state read。

与 A 的本质差别：**GDN 状态常驻 HBM，以 FP16 状态路径参与递推**。

### 4.2 NPU 核心调度候选

1. `S_decay = alpha * S_prev`：EW multiply。
2. `prediction = k^T * S_decay`：FP16 dynamic MVM，缩放设为 1。
3. `delta = beta * (v - prediction)`：EW sub + multiply。
4. `outer = k * delta^T`：收缩维为 1 的 FP16 dynamic MVM；必要时补齐物理收缩维。
5. `S_new = S_decay + outer`：EW add。
6. `y = q^T * S_new`：FP16 dynamic MVM，注意 Q 已缩放，不能再次套默认 attention scaling。
7. CPU 或验证通过的 NPU 路径执行 gated norm；out projection 回到 NPU。

### 4.3 必须先解决的 layout 合同

至少区分以下物理表示：

- CPU canonical `[head,key,value]`。
- EW 读写的 feature/surface layout。
- TRP 使用的 FP16 weight layout。
- F2W 使用的 FP16 weight layout。
- 向量 feature 的 packed-head / per-head layout。

“数学上同一个矩阵”不代表这些物理表示可以直接共用地址。

NPU 状态更新后，供下一次动态 MVM 读取的 weight-format 状态要正确生成；可以评估 KVcache2HBM，但它不是通用 transpose 指令。若最终需要 CPU 每 token 读写整份状态，该方案失去主要优势，应退回 A。

Q/K/V/beta/alpha 尽量一次写回；CPU 不读取整份 state。必要的 layout 转换应在设备侧完成，或者使用明确验证过的等价布局。

### 4.4 状态生命周期

- 每层、每会话独立 state 区域。
- 建议 A/B 双 buffer，明确当前旧状态和下一状态；是否允许原地更新取决于真实读写时序验证。
- 衰减后的状态、outer scratch、更新结果不能被下一算子提前覆盖。
- CPU golden state 只用于调试审计，不作为实时缓存回填。
- Prefill/decode 若切换状态后端，必须显式转换，并审计数值与布局。

### 4.5 Prefill 选择

第一轮先保持 token 递推，不引入 Neumann，确认 B 的 state core 正确性。

如果逐 token CSR 很慢：

- 保留 A 的 CPU prefill、只使用 B 的 decode；需把 prefill 最终 FP32 state 转为 HBM FP16 state，评估切换误差。
- 或研究 CPU chunk 小系统 + NPU 大矩阵，但这是新增变体，不是已经验证的 B。

### 4.6 开销和精度

寄存器文档显示动态 MVM 常需逐 weight head 发射。32 heads、每 token 两个状态读取和一个 outer product、30 GDN 层，可能达到数千次启动/token，另加 EW 和 layout 转换。最终启动数以实际 lowering 为准。

逻辑 FP16 state 是 30 MiB / session；物理 padding、双 buffer 和 dynamic-weight 副本会增加 HBM 占用。

FP16 state 近似可能导致：

- alpha 接近 1 的小衰减被舍入；
- 小 delta 更新丢失；
- 长序列误差累计；
- 中间算子多次 FP16 落地造成与融合 CPU/官方核心不同的舍入。

### 4.7 升级准入

同时满足：

1. layout 微测试通过，不使用已知死锁的 `in_head_pack=1` 组合。
2. 单层长序列状态误差、hidden/logits、路由变化符合预先制定的容差。
3. 整网连续生成和 reset 正确。
4. **端到端总耗时优于 A**，不是仅 NPU math 时间更短。
5. 没有整份 state 的常规 PCIe 往返。

## 5. 方案 C：尽量全 NPU 的 GDN 组合实现（研究路线）

### 5.1 目标与边界

尽量让 GDN 从输入 norm 到 out projection 都由 NPU 命令完成。CPU 保留 tokenizer、生成控制、MoE top8/专家缓存管理，以及尚未下沉的必要布局控制。

这里的“全 NPU”主要指 GDN 数值核心，不表示整个 demo 不需要 CPU，也不表示当前硬件已经支持以下所有组合。

### 5.2 算子组合

- Q/K/V/Z/a/b：MVM。
- 4-tap causal depthwise conv：历史窗口乘逐通道常量，再逐元素加和；不能直接套普通 dense CONV 并默认等价。
- SiLU/sigmoid/softplus/exp：ACT 参数表/分段近似。
- Q/K L2Norm：研究 RMSNorm 补偿，或通过求平均系数控制实现 sum-of-squares 语义。
- 动态 beta/alpha 广播：矩阵乘物化、已验证的 stride 特例，或其他明确支持的布局方案。
- state core：方案 B。
- gated norm：逐 value head norm + SiLU(Z) + multiply。
- history/state 更新：真实写回，避免仅用视图节点宣称数据已搬运。

### 5.3 两类 prefill 路线

**C1：逐 token 递推**

- 不需要三角求解；保留核心数学定义。
- 启动数随 prompt token 数增长，可能非常慢。

**C2：chunk 并行 prefill**

- 构造累计 decay、Gram、因果 mask 和下三角系统。
- 用已有矩阵乘展开精确前代，或使用截断 Neumann + 残差修正。
- 保持 chunk 间 state 递推、历史卷积和最后有效 token 处理。
- chunk width 不一定与硬编码 128 匹配，需要额外 padding/搬运。

### 5.4 可以尝试的近似

- ACT 的 LUT/分段误差。
- FP16 状态。
- RMSNorm→L2Norm 的 epsilon/统计系数近似。
- 仅 prefill 的 Neumann 下三角求解近似。

Neumann 的阶数、修正参数、chunk size 必须重新验证。工程4的冻结 `N3/S15/binary` 不是本模型精度保证。

理想 RMSNorm 的 `1/sqrt(128)` 补偿只在统计维度和 epsilon 正确匹配时等价；不能把旧脚本注释里的数学近似当作板级验证结果。

### 5.5 不接受的默认“拟合”

- 用 softmax attention 替换 GDN。
- 去掉旧状态预测/校正项。
- 固定 beta 或 decay。
- 减少 top8，删除 shared expert。

这些改变模型结构，不是通常意义上的小数值误差。

### 5.6 主要限制

- 多头 EW/ACT/norm 的已有板级问题。
- 通用广播缺失。
- split/concat/reshape 的视图与物理布局问题。
- 128 维动态矩阵乘类型检查硬编码。
- 用 identity/one-hot MVM 搬运数据的计算与启动成本。
- a/b 标量为符合 head layout 而大幅补零的无效计算。
- FP16 多次中间落地和长期状态误差。
- 编译图中矩阵幂的符号表达式膨胀；已有 Neumann 脚本记录 chunk 符号化阻断。

### 5.7 准入

除 B 的准入外，还需分别验证 ACT 输入范围/尾部、conv history、广播、L2Norm、chunk 边界、下三角系统残差和 prefill 最终状态。必须报告哪些是数学等价重排，哪些是近似，不混用“编译通过”和“上板通过”。

## 6. A/B/C 对照

| 维度 | A：首版 | B：优化候选 | C：研究 |
|---|---|---|---|
| 大投影 | NPU | NPU | NPU |
| conv/L2/gates | CPU | CPU | 尽量 NPU |
| state core | CPU FP32 | NPU FP16 路线 | NPU FP16 路线 |
| state 常驻 | CPU | HBM | HBM |
| 默认 prefill | CPU 精确递推 | 先递推；可保留 A prefill | 递推或 chunk |
| Neumann 必需吗 | 否 | 否 | 否，只有 chunk 变体考虑 |
| 是否保留 GDN 结构 | 是 | 是 | 是；允许受控数值近似 |
| 主要难点 | CPU/DMA 边界、投影精度 | state layout、逐头启动、FP16 状态 | B 的难点 + 广播/ACT/conv/chunk |
| 当前板级验证 | 未做 | 未做 | 未做 |
| 推荐角色 | 默认交付主线 | 实测胜出后升级 | 后续探索 |

## 7. 与工程4的比较

工程4：`/home/metachip/junyi/qwen35_p023_native16_final_20261201/`。

### 7.1 已确认事实

- 复现指南明确面向 ASIC Native16 软件模拟器。
- `runner_layer.cpp` 使用 `LpuSimFacade`、`ChipConfig::asic()`，不是 XDMA FPGA 运行器。
- 模型为 24 层 2B，GDN value heads=16；新模型为 40 层、GDN value heads=32，并有 MoE。
- Prefill 冻结物理 T64、有效 18 token。
- 单层完整 GDN decoder decode 为 277 次 START，含该层后续 MLP/residual，不应解释为纯状态核心启动数。
- Layer0 prefill 为 958 次 START，其中 Neumann 316 次，冻结 N3/S15/binary。
- 单层 decode 入口限制 `last_token=18..36`，由 ordinal 绑定状态 A/B。
- 完整研究 Greedy20 证据复用；发布报告写明 `production_promoted=false`、正式 Greedy20 NOT_RUN，原 G128 等关口 BLOCKED。

### 7.2 值得借鉴

- state/conv/KV 的生命周期和地址审计。
- 初态、有效物理区域、读回范围和不变量。
- CSR、完成轮询和超时。
- prefill→decode bridge 与缓存一致性验证。
- 单层、单步、整网分层验收。
- 固定输入回放与真实 token 反馈分别验收。

### 7.3 不宜直接移植

- Native16 地址和物理 layout：工程2当前是 32 ports * 256 MiB，不能套 16 ports * 1 GiB。
- 固定 token/位置范围与冻结调度。
- 模拟器 AVX2/ID1/K64 优化的性能结论：不是 FPGA 测速，也不自动等于 host fallback。
- 私有 assembler/lowerer/链接资产依赖：清单引用的原始源多数不在本机给定目录。
- “冻结参考逐位一致”不能直接推导“与官方模型精度一致”。

本文对工程4的判断来自交付文档、运行器和部分生成头，而不是对所有私有原始 lowering 的完整审计。

## 8. GDN 之外的必做适配

### 8.1 Full attention 的 256 维 head

旧动态 MVM 类型检查固定 128，不能直接把 256 改成 128，更不能把一个真实 head 当两个独立 softmax head。

候选等价分解：

- `scores = Q0*K0^T + Q1*K1^T`，每段 128 维。
- 合并后乘 `1/sqrt(256)`，做一次 softmax。
- `O0=P*V0`、`O1=P*V1`；按原通道顺序真实拼回。

需额外处理：256 维 Q/K norm、64 维 partial RoPE、16:2 GQA、KV append、Q projection 中逐 head Q/gate 排列、sigmoid output gate。

首版可将 Q/K norm、RoPE、gate 留 CPU；QK/AV 分解微测试通过后使用 NPU，保留 CPU attention core fallback。

### 8.2 MoE

- 256 router logits，CPU FP32 softmax/top8，再对 top8 权重归一化。
- 8 个执行槽即可，不需要 256 套执行函数。
- shared expert 的 gate/up/down 与 sigmoid scalar gate 不可遗漏。
- fused `gate_up_proj [256,1024,2048]` 要按专家和 gate/up 轴正确拆分。
- 原缓存/路由/pack 辅助代码的 48 层、128 experts、768 intermediate、151936 vocab 固定值需要独立替换，不改旧文件。

### 8.3 HBM 规划与专家流量

工程2当前 host window 合同为 32 ports * 256 MiB = 8 GiB。

按现有 INT4+scale 打包公式估算：

- 一个专家 gate/up/down 约 1.594 MiB。
- 全部 40*256 routed experts 约 15.94 GiB，不含额外元数据。
- 冷 miss 下 40*8 专家约 510 MiB/token。

以上不是新量化产物实测大小；group、scale/zero-point、padding 改变会影响估算。

建议常驻非 routed 权重、shared expert、LM head、KV、scratch；其余空间划给 expert cache 和 staging。按每端口最高地址验收，不能只看总容量。

专家缓存/DMA 可能比 A 的 CPU GDN 更影响速度，必须分项测量后再优化。

## 9. 编译和目录设计

所有新增实现放在本 demo 目录，以下仅是拟议布局，尚未创建代码：

- `compiler/`：配置前端、GDN/full-attn/MoE 模板、layout planner、代码生成。
- `runtime/`：XDMA/HAL、CPU GDN、router、expert cache、生成控制。
- `weights/`：量化合同解析与 HBM pack 工具；数据输出路径另行参数化。
- `generated/`：参数地址头、单层头、专家槽头、整网调度头。
- `tests/`：算子、单层、四层、整网对拍。
- `docs/`：设计、量化合同、验收与使用指南。

关键合同：

1. `.h` 生成和 HBM pack 共同消费一份 layout manifest。
2. CPU boundary 显式声明 dtype、shape、物理 layout、地址、有效 token 和同步点。
3. 源权重与重排权重分开，保留可追溯 manifest。
4. 生成通用 prefill/decode 入口，不把固定 prompt/greedy token 序列烘焙为正式 runtime。
5. 独立扩展或固定版本只读依赖旧编译器，不在旧工程写输出。
6. 可切换 GDN backend A/B，便于同输入、同权重、同配置 A/B。
7. 新源码/头/文档标注 `Created by hanjunyi`；JSON/二进制使用合法元数据或配套 manifest，不破坏格式。

## 10. 量化合同与验证计划

### 10.1 量化现状

本机 `/home/metachip/junyi/Qwen3.6-35B-A3B-Quant/` 在本次分析时为空，未能读取 `save_norms.py`、`save_weights.py`。量化在其他机器进行中，不能假定其输出与旧 Qwen3 完全相同。

后续需确认：signed/unsigned INT4、group size、scale/zero-point、nibble 排列、矩阵轴、GPTQ g_idx/列置换/act-order、fused 权重拆分、Norm `1+weight` 是否已处理。

保留 A_log、dt_bias、conv、GDN norm 的高精度输出选项；a/b 与 router 也应保留高精度候选。**不建议 GDN state 使用 INT4。**

### 10.2 验证顺序

1. 配置、tensor shape 和量化合同检查。
2. 算子微测试：128 动态 MVM、256 attention 分解、norm、ACT、EW、物理 layout、轮询。
3. 单层 GDN：连续 token 的 conv/gates/state/y/u/hidden。
4. 单层 full attention：Q/gate、norm、partial RoPE、scores/probs、KV、output。
5. 单层 MoE：256 logits、top8、route weights、各专家、shared expert、最终 hidden。
6. 连续四层：三个 GDN + 一个 full attention，全部带 MoE。
7. 40 层真实生成：prefill→decode、多步反馈、两个 EOS ID、会话 reset、无离线中间值回填。
8. 性能：NPU compute、CPU math、layout、DMA、expert cache hit/miss 和端到端耗时。
9. B/C 只在其数值和总性能准入通过后升级。

对拍分两个层级：

- FPGA vs 相同量化权重 CPU 参考：定位硬件/layout/调度误差。
- 混合量化推理 vs 原始模型参考：定位量化与近似误差。

不要求不同浮点路径普遍逐位相等；容差、长序列误差和路由变化必须预先定义。也不能只凭最终文本看起来正常验收。

## 11. 证据入口

### 模型

- `/home/metachip/models/Qwen3.6-35B-A3B/config.json`
- `/home/metachip/models/Qwen3.6-35B-A3B/model.safetensors.index.json`
- `/home/metachip/models/Qwen3.6-35B-A3B/generation_config.json`
- 本机参考实现：`/home/metachip/anaconda3/envs/qwen3/lib/python3.11/site-packages/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py`
  - gated norm：约 221 行。
  - recurrent GDN：约 446 行。
  - GDN projections/gates：约 517 行。
  - full attention Q/gate：约 759 行。
  - router/shared expert/zero-centered norm：约 894、913、936 行。

### 编译器与寄存器

- 工程3入口：`/home/metachip/dlavm_simtool/script/only_hbm/qwen3_moe_stream_1022.py`
- 动态 MVM 类型检查：`/home/metachip/dlavm_simtool/dlavm/op/nn/_nn.py`，约 61 行。
- EW 同形状限制：同文件约 150 行。
- 动态 MVM lowering：`/home/metachip/dlavm_simtool/dlavm/driver/op/nn/ohbm/mvm.py`，OHBM0807 段约 2030 行。
- KV layout 转换和死锁记录：`/home/metachip/dlavm_simtool/dlavm/driver/op/nn/ohbm/kvcache.py`，约 187 行。
- split/concat/reshape：`/home/metachip/dlavm_simtool/dlavm/driver/op/generic/compute.py`。
- 已有 GDN 探索：`/home/metachip/dlavm_simtool/script/only_hbm/gdn_chunk.py`、`gdn_chunk_neumann.py`。
- 用户提供的 `HBM32x256版 寄存器文档.xlsx`：本机文件名编码异常，但内容已通过只读 ZIP/XML 方式读取；关注 EW、LN、TRP、F2W、KVcache2HBM、ACT sheets。

### 工程2

- `/home/metachip/MoE_Flow_Release/multi_block_gptq_261012_generate_time.cpp`
  - 32*256 MiB 地址合同：约 181 行。
  - CPU assist 与板级限制说明：约 374 行。
  - CPU router：约 1359 行。
- `/home/metachip/MoE_Flow_Release/Generate_weight_qwen3_moe.cpp`
- `/home/metachip/MoE_Flow_Release/qwen3_router_bn_dma.h`，约 92 行。
- `/home/metachip/MoE_Flow_Release/qwen3_expert_cache.h`，约 21 行。

### 工程4

- `/home/metachip/junyi/qwen35_p023_native16_final_20261201/run.txt`
- 同目录 `REPRODUCE_GUIDE.md`、`HANDOFF.md`、`REPORT.md`。
- 同目录 `tools/runner_layer.cpp`，约 22、81 行。
- 同目录 `inputs/VERSION_MANIFEST.json`、`inputs/ADDRESS_PLAN.json`。
- 同目录 `generated/CONFIG_MANIFEST.json`。
- 同目录 `wall/generated/qwen35_p023_wall_layer00.h`，固定 decode 位置合同约 35286 行。
- 同目录 `evidence/LONG_ACCEPTANCE.json`：记录为软件模拟器研究运行口径，不是本机 FPGA 测速。

---

**决策总结：A 先交付，B 以实测收益决定是否升级，C/Neumann 后续研究；不改旧工程，不将未验证的图或模拟器回放宣称为 FPGA 已通过。**
