<!-- Created by hanjunyi -->
# Qwen3.6-35B-A3B FPGA Demo：推理性能深入统计与提速方案

> 面向"MoE + GDN 的 NPU 优化"阶段的前置测量报告。目的不是证明某个优化有效，
> 而是把"时间到底花在哪一层、哪台设备、哪条总线"讲清楚，供后续学习和方案选择。
> 采集日 2026-12-11。所有数字来自**本机同一次真实板级运行**，不是估算。

## 0. 读前须知：本报告用了哪些"尺子"

| 名称 | 含义 | 来源 |
|---|---|---|
| wall | `time.perf_counter()` 墙钟 | `tools/generate.py` |
| inclusive | 某个函数从进入到退出的墙钟（含子调用） | 本次新增的调用树 profiler |
| self / 阶段分解 | inclusive 减去**直接子调用** inclusive，即"这一段自己占的时间" | 同上 |
| dma_s | 所有 pwrite/pread 传输调用本身的耗时之和（同步，不重叠） | `runtime/fpga_hal.cpp` / `runtime/fpga.py` 计数 |
| exec_s | CSR start 写入到 done 位返回的窗口之和 | `native_io.inc::q36_graph_io` 及各 native 入口 |
| launches | 对 start 寄存器（reg34 / reg145）的写次数，即"设备启动次数" | `q36_launches` |
| native_calls / bytes | 原生 DMA 次数/字节 | `q36_io_stats` |
| 阶段标记 | `expert_cache.phase` = prefill / decode | 真实运行期状态 |

**采集方法**：新增 `runtime/profiler.py`（可选调用树包装器）与
`tools/profile_pipeline.py`（在同一进程里先安装包装器，再 `runpy` 执行
`tools/generate.py`）。它**不改变 CLI 的任何默认行为**：生产路径不 import profiler，
只在测量命令里启用。包装器记录 inclusive/self、每阶段的启动数增量、原生
DMA 次数/字节/dma_s/exec_s 增量，并在板子关闭前快照所有 native 计数器。

测量命令（与用户验收命令一致，只多一层 profiler 包装）：

```
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -I tools/profile_pipeline.py \
  --profile-output evidence/pipeline_profile_v6.json \
  --no-mtp --backend fpga --moe-backend batch --moe-prefill-groups \
  --expert-slots 86 --fpga-wait-seconds 120 \
  --prompt '你好，请用一句话介绍自己。' --max-new-tokens 64 \
  --output runs/prof_v6
```

原始数据：`evidence/pipeline_profile_v6.json`（schema `q36-pipeline-profile-v1`），
精简可携带版 `PERFORMANCE_PROFILE_SUMMARY.json`（`q36-performance-summary-v1`），
`runs/prof_v6/run.json`，运行日志 `/tmp/prof_v6.log`。
`evidence/`、`runs/` 在 .gitignore 中，报告里的全部数字都已落到随工程的 summary 文件；
§14 补测了纯 NPU GDN 实验臂，回答"NPU 优化为何仍用 CPU GDN 生产基线"。
重复测量 `evidence/pipeline_profile_v1..v5.json` 用于交叉校验，波动见 §12。

**测量口径的局限**（重要，避免误读）：
1. 短 prompt（19 tokens）、22 个反馈 token、单板单次；不是长上下文/批量服务场景。
2. profiler 自身有 `perf_counter` + ctypes 计数器读写的开销（估计 0.05~0.15s），
   所以 inclusive 之和与 wall 有小的残差，不代表"丢时间"。
3. `dma_s` 与 `exec_s` 是各自独立计时窗口，二者不重叠；
   剩下的 `wall - dma_s - exec_s` 是 host Python/NumPy/ctypes、SSD preadv、打印等。
4. `_ln()` 一次调用可能内部循环多行（prefill 的 2D 输入），所以"调用次数"
   不等于"归一化向量数"；耗时是准确的。
5. 没有 bitstream 的时钟频率、ILA 波形或片上 cycle 计数器，
   所以本报告做到 **start 级 + DMA beat/调用级**，cycle 只在 §9 做**结构性推算**并明确标注。

---

## 1. 总览

```
prompt 19 tokens  →  prefill 10.905 s (1.742 tok/s)
                  →  decode  10.918 s (2.015 tok/s, 22 tokens, 0.496 s/token)
setup(常驻权重/缓存准备) 1.842 s   首 token head 0.009 s
wall 23.696 s；生成 23 个 ID，文本与基线逐位一致。
```

**最关键的结论（三分法，全 wall）**：

| 类别 | 时间 | 占比 | 说明 |
|---|---:|---:|---|
| DMA（pwrite/pread 传输本身） | **18.443 s** | **77.8%** | 专家权重 H2C 7.664s；特征/结果小包 7.309s；其它 Python `_dma` 2.255s |
| NPU 执行（start→done 窗口） | **1.704 s** | **7.2%** | 真正的硬件计算 + done 位轮询 |
| Host 侧（Python/CPU 数学/SSD/控制） | **3.549 s** | **15.0%** | 含 SSD preadv 0.551s、CPU GDN 0.285s、路由/策略/残差等 |

也就是说：**NPU 真正干活只占 7%，四分之三以上的时间在搬数据**。
把每 token 折算：0.496 s/token ÷ 40 层 = **12.4 ms/层**；
其中约 9.6ms 是 DMA、0.9ms 是 start→done、约 1.9ms 是 host 侧。

---

## 2. 阶段级分解（互斥、可直接相加）

### 2.1 Prefill（wall 10.854 s，`prefill.total` 的直接子阶段）

| 阶段 | 时间 | 占比 | 启动数 | 原生DMA调用 | 说明 |
|---|---:|---:|---:|---:|---|
| `experts.prefill_groups`（分组专家缓存） | **6.549 s** | **60.1%** | 24320 | 10368 | 40 层 × 分组专家执行/加载；其中专家上传 5.479s |
| `npu.group.qwen36_gdn_projection` | 1.082 s | 9.9% | 7980 | 57000 | 30 层 ×19 token 的 qkv/z/a/b 投影 |
| `proj.gdn_out`（4096→2048） | 0.653 s | 6.0% | 1140 | 36480 | GDN out_proj |
| `attention.device_step`（FA core 10 步图） | 0.608 s | 5.6% | 2660 | 36608 | 10 个全注意力层 ×19 token |
| `proj.router`（2048→256 gate） | 0.600 s | 5.5% | 760 | 36480 | 40 层 ×19 token 路由 MVM |
| `npu.group.qwen36_full_attention_projection` | 0.415 s | 3.8% | 1900 | 24320 | q/k/v 投影 |
| `ln.npu` | 0.366 s | 3.4% | 343 | 21952 | NPU RMSNorm |
| `proj.fa_o`（4096→2048 o_proj） | 0.213 s | 2.0% | 380 | 12160 | |
| `experts.execute`（cache 之外的专家执行） | 0.170 s | 1.6% | **27360** | 15488 | 分组专家批，启动数极高 |
| `gdn.cpu_cpp` | 0.122 s | 1.1% | 0 | 0 | CPU FP32 GDN |
| `ln.cpu` / `router.top8` / `cpu.sigmoid` | 0.060 s | 0.6% | 0 | 0 | CPU 数学 |

注意 prefill 的 `experts.prefill_groups` 是一个**复合阶段**（内部还含
`experts.upload_dma` 5.479s、`experts.execute` 0.906s、策略 0.050s），
表中它是 `prefill.total` 的直接子阶段，所以各行互斥、可相加到 10.854s（残差 0.047s = 自身开销）。

### 2.2 Decode（wall 10.772 s，`decode.step_hidden`）

顶层：`layer.gdn` 7.582 s (**70.4%**，660 次)，`layer.full_attn` 3.181 s
(**29.5%**，220 次)，即 30:10 的层数比例；**单层** GDN 11.5 ms、FA 14.5 ms，
FA 层更贵（多一次 full-attention core 与 o_proj）。

把两类 layer 的直接子阶段合并（互斥，合计 10.645s + 0.118s 自身开销）：

| 阶段 | 时间 | 占 decode | ms/token | 位置/精度 |
|---|---:|---:|---:|---|
| `experts.cache_policy`（缓存命中判定+miss 装载） | **3.307 s** | **30.7%** | **150.3** | host 策略 + SSD→DRAM→HBM |
| `experts.execute`（7 步常驻专家链） | **2.449 s** | **22.7%** | **111.3** | NPU（INT4 MVM/ACT/EW/down） |
| `qwen36_gdn_projection`（qkv/z/a/b） | 1.270 s | 11.8% | 57.7 | NPU MVM |
| `proj.gdn_out`（4096→2048） | 0.759 s | 7.0% | 34.5 | NPU MVM |
| `proj.router`（gate 2048→256） | 0.708 s | 6.6% | 32.2 | NPU MVM |
| `attention.device_step`（FA core + host gate/RoPE） | 0.698 s | 6.5% | 31.7 | 混合 |
| `qwen36_full_attention_projection`（q/k/v） | 0.484 s | 4.5% | 22.0 | NPU MVM |
| `ln.npu` | 0.417 s | 3.9% | 18.9 | NPU LN 图 |
| `proj.fa_o`（4096→2048） | 0.251 s | 2.3% | 11.4 | NPU MVM |
| `gdn.cpu_cpp`（GDN 递推/状态） | 0.162 s | 1.5% | 7.4 | **CPU FP32 C++** |
| `ln.cpu` | 0.107 s | 1.0% | 4.9 | CPU FP32 |
| `router.top8`（softmax + 稳定 argsort） | 0.023 s | 0.2% | 1.0 | CPU FP32 |
| `cpu.sigmoid`（共享专家门控） | 0.010 s | 0.1% | 0.4 | CPU FP32 |
| `lm_head_argmax`（含 NPU argmax） | 0.146 s | 1.4% | 6.6 | NPU |

**按用户关心的"attention vs FFN"归类（decode）**：

| 大类 | 组成 | 时间 | 占比 |
|---|---|---:|---:|
| **FFN / MoE** | cache_policy + experts.execute + router MVM + top8 + 共享门控/加权和 | **≈6.5 s** | **≈60%** |
| **Attention / GDN + LN + 投影** | 两组投影 + GDN CPU + FA core + out_proj/o_proj + LN | **≈4.1 s** | **≈38%** |
| LM head / argmax | | 0.146 s | 1.4% |

MoE 中"专家装载（cache_policy）"比"专家计算（execute）"还贵，
这正是后面所有提速方案要瞄准的地方。

---

## 3. 哪些算子在 CPU、哪些在 NPU

| 算子 | 执行位置 | 数值精度 | 全运行调用 | 全运行耗时 |
|---|---|---|---:|---:|
| 30 层 GDN 核心（conv1d/SiLU/L2Norm/32 head 128×128 递推/状态/门控范数） | **CPU** `cpu_kernels.so` | FP32（`-ffp-contract=off`） | 1230 | 0.285 s |
| 前 31 层 RMSNorm（LN0/LNQ/LNK/LN1） | **CPU** NumPy | FP32 → FP16 | 1984 次 `_ln` 调用（含批量行） | 0.151 s |
| 其余层 + OutLayer RMSNorm | **NPU** `q36_ln` 图 | FP16/FP20 | 599 次 `_ln` 调用 | 0.808 s |
| top8 路由（softmax + stable argsort） | **CPU** NumPy | FP32 | 1640 | 0.038 s |
| 缓存淘汰/命中策略（decay_lfu, horizon16） | **CPU** Python | 整数 | 1640 次 begin | 0.130 s |
| 共享专家 sigmoid 门控、残差与加权和 | **CPU** NumPy | FP32 → FP16 边界 | 920 / 每层 | ≈0.03 s（含在各层 self 里） |
| 所有线性投影 MVM（qkv/z/a/b、q/k/v、gate、o_proj、out_proj、lm_head） | **NPU** `mvm_f16xi4` 图 | FP16 特征 × INT4 权重 + FP16 group scale，FP20 累加、FP20→FP16 输出 | 35539 个输出向量 | `exec_s` 的一部分 |
| decode 专家 FFN（gate/up/down） | **NPU** 7 步常驻链 | 同上 + 16 段 ACT 表 | 880 批 ×9 专家 | 2.449 s |
| full attention core（RoPE/KV/score/softmax/context） | **NPU** 10 步图（host 侧 gate/格式） | FP16/FP20 | 410 | ≈1.305 s |
| LM head argmax | **NPU** | FP16 | 23 | 0.130 s |

（`QWEN3_LN_CPU_LAYERS=30` 是用户命令显式指定；CLI 自身默认 -1 即全 NPU LN。）

---

## 4. 数据都在哪里：SSD / 内存 / HBM / 板内 runtime

### 4.1 物理布局与容量

- 32 个 HBM 端口，`PORT_STRIDE = 1<<28`（256 MiB/port）；权重按端口切分，
  同一"逻辑权重"的 32 份分别放在 32 个端口的**相同 local 地址**。
- 常驻权重（非专家投影、router、shared expert、完整 LM head）起始 `0x00100000`，
  到 `cache_base = 0x01f97000`（约 31.6 MB/port）。
- 路由专家缓存：`86 slots/layer × 40 层`，`expert_stride = 53248 B/port`
  （= align4096(52224)，其中 52224 = gate 16896 + up 16896 + down 18432，尾部 1024B padding）。
  全局 staging 槽 8 个，`staging = 0x0ce47000`，`cache_end = 0x0ceaf000`。
  上限由 `(0x0d000000 - cache_base - 8*stride - mtp_bytes) // (40*stride)` 自动算出 = 86（`--no-mtp`）。
- 板内 runtime scratch：`MOE_RES_INPUT=0x0e900000`、`SCRATCH=0x0e910000`、
  `OUT=0x0e920000`、`LUT=0x0e930000`、`PLANES=0x0e940000`；
  FA core 输入 `0x0fa10000`、scratch `0x0fa20000`、KV `0x0fc00000`、LN `0x0fd80000`。
- SSD 侧：`assets/experts_packed/BLOCK{layer:02d}.pack`，每层 256 专家 ×32 ports ×52224B
  = 427.8 MB/层，40 层共 **17.11 GB**（含已量化 INT4 + FP16 group scale）。
  一个"完整专家"（32 端口）= **1,703,936 B ≈ 1.62 MiB**。

### 4.2 数据搬运路径（decode 一次 miss）

```
SSD / page cache  ── os.preadv(3389 次, 5.757 GB, 0.551 s, ≈10.4 GB/s) ──▶
主机 DRAM 复用对齐缓冲 aligned_array((32,8,stride))  ──▶
XDMA H2C pwrite(每 DMA group 32 次，共 32320 次, 5.870 GB, 7.664 s, ≈0.766 GB/s) ──▶
HBM 专家缓存槽（local = cache_base + (layer 前缀 + slot)*stride） ──▶
NPU MVM 读权重 + 读取输入特征（0x0e900000 等 runtime scratch） ──▶
板内中间结果留在 runtime scratch（7 步链） ──▶
结果 pwrite/pread 小包回 host（result_read 252312 次, 51.98 MB, 3.639 s）
```

### 4.3 DMA 分类（`io_breakdown`）

| 类别 | 调用 | 字节 | 时间 | 有效带宽 | 观察 |
|---|---:|---:|---:|---:|---|
| `expert_upload`（专家权重 H2C） | 32320 | 5.870 GB | **7.664 s** | 0.766 GB/s | 单笔约 182 KB，受 XDMA/HBM 端口跨距限制 |
| `feature_upload`（特征上传） | 235136 | 34.28 MB | 3.670 s | 9.3 MB/s | 单笔 ~146 B，**延迟主导** |
| `result_read`（结果读回） | 252312 | 51.98 MB | 3.639 s | 14.3 MB/s | 单笔 ~206 B，**延迟主导** |
| `other`（BN/LUT/零 padding 等） | 71808 | 113.09 MB | 1.215 s | 93 MB/s | |
| 原生小计 | 559256 | **199.35 MB** | 8.525 s | | `q36_io_stats.dma_seconds` |
| Python `_dma`（BN 表等） | 40225 | 1.093 GB | 2.255 s | | 未进 native 分类 |
| **合计** | **631801** | **7.161 GB** | **18.443 s** | | |

另外，专家上传的 5.870 GB 比 SSD 读出的 5.757 GB 多 **113 MB**：
正是 3448 次 miss × 32 端口 × 1024B 的 4096 对齐 padding（写进 HBM 的全零），
约占专家上传量的 1.9%；这属于 B2 打包格式可以消除的纯浪费。

**这里有一个容易被忽略的事实**：特征+结果只占 86 MB 数据，却花掉 7.31 s
（有效带宽 ~12 MB/s）。487448 次几十~几百字节的 pwrite/pread，每次约 15 µs，
完全被 PCIe/XDMA 每次事务的固定开销支配，而不是被带宽支配。
`zero_narrow`（会话级零 padding + 窄端口读取）已经省掉 26240 次写和 100040 次读
（合计约 22.6% 的原生调用），否则这个数字会更差。

---

## 5. 专家缓存与 SSD 读取

| 指标 | 数值 |
|---|---|
| 专家"使用次数" | 9672 hits + 3448 misses = 13120（≈ 1640 层-token × top8） |
| 命中率 | **73.7%**；miss 率 26.3% |
| 淘汰次数 | 282（几乎全在 decode，272） |
| `preadv` 次数 / 字节 / 时间 | 3389 / 5.757 GB / **0.551 s**（≈10.4 GB/s，多为 page cache 命中） |
| preadv 合并 / 短读 | 55 次合并 / 0 短读 |
| HBM 专家上传 | **32320** 次 pwrite、**5.870 GB**、**7.664 s**；1010 个连续 DMA group |
| prefill 分组 | 2328 个不同专家、3.967 GB 上传、306 个 DMA group；`experts.prefill_groups` 6.549 s |
| decode | 1117 misses、1.903 GB 上传、0.187 s SSD、cache 事件累计 3.259 s |
| miss 最多的层（decode 上传量） | layer0 129.5 MB、layer2 117.6 MB、layer1 107.3 MB、layer4 75.0 MB、layer3 66.5 MB；前 5 层占 decode 上传约 26% |

**结论**：SSD 只花 0.551 s（2.3% wall），**不是瓶颈**；真正贵的是
"SSD→DRAM 的 5.76 GB 再经 XDMA 写到 HBM"这 7.664 s（32% wall，42% 的 DMA 时间）。
也就是说"专家从 SSD 读取"这个直觉并不成立，瓶颈在**H2C 写入 HBM 的跨端口事务**，
以及**miss 率导致的重复写入**。

---

## 6. 路由计算耗时（区分"决策"与"由决策引起的装载"）

| 项目 | 时间 | 占 decode |
|---|---:|---:|
| gate MVM（2048→256，40 次/token） | 0.708 s | 6.6% |
| `top8` softmax + 稳定 argsort | 0.023 s | 0.2% |
| 缓存策略 `begin`（decay_lfu 决策） | 0.077 s | 0.7% |
| **路由决策合计** | **≈0.81 s** | **≈7.5%** |
| **因 miss 而触发的专家装载**（`cache_policy` 3.307s 中的绝大部分） | **≈3.26 s** | **≈30%** |

路由 arithmetic 本身极便宜；路由的**后果**（8 个专家 ×40 层的权重是否已在 HBM）
才是 30% 的时间来源。任何"加速 top8"的优化上限只有 0.2%。

---

## 7. Attention / GDN / FFN 的耗时占比

- GDN 层 70.4% vs 全注意力层 29.5%（与 30:10 层数一致）；单层 11.5 / 14.5 ms。
- **GDN 核心（CPU FP32 C++）只有 0.162 s / decode = 1.5%**：
  把 GDN 完全 NPU 化，即使做到零成本，也只省 1.5%；
  它的价值在于**消除 GDN 前后 4 次 host↔HBM 边界**（投影输出读回 → CPU → out_proj 重新上传），
  而不是 CPU 计算本身。
- FA core（10 步 NPU 图 + host gate）0.698 s = 6.5%。
- FFN/MoE ≈60%，其中专家装载 ≈31%、专家计算 ≈23%。

这解释了历史实验的结果：wave26 把 GDN 从 NumPy 换成 C++ FP32 省了 0.8s（+4.1%），
但 wave22 的 7 步专家链、以及所有"减少小包 DMA"的改动，
对整网的影响都远大于 CPU 数学优化。

---

## 8. CSR 启动（start）级统计

| 指标 | 数值 |
|---|---|
| 总启动数 `launches` | **129050**（≈5446 starts/s，约 2703 starts/decode token） |
| decode 常驻专家链 | **63360（49.1%）** = 880 批 × 9 专家 × 8 starts |
| prefill 专家执行 | **51680（40.0%）**（`prefill_groups` 24320 + `experts.execute` 27360） |
| MoE 合计 | **115040 / 129050 = 89.1%** |
| 其余 | ≈14010（投影图、LN 图、FA core、argmax 等） |
| `mvm_s` / `exec_s` | 1.704 s（全部 native 入口 start→done 窗口之和） |
| 每次 start 平均窗口 | **13.2 µs** |
| `csr_stats` | 4 项全 0 → 主路径的图头仍是逐寄存器 `CSB_Write`，没有用合并 burst 入口 |

**为什么 7 步链是 8 次 start**：`generated_moe_resident/q36_moe_resident.h`
的 `model_run` 有 7 个 step，其中 `mvm_f16xi4_step_7`（down MVM）内层
`for(ch=0;ch<2;++ch)` 写两次 start；所以每个 item 是 8 次。
每个 decode layer 的 9 个专家（8 routed + 1 shared）→ **72 starts/layer/token**。

每个 start 的完整开销链条（当前实现）：
```
33 个（MVM 类）或 16 个（F2W/ACT/EW 类）volatile MMIO 寄存器写
  → 写 reg34/reg145 触发 start
  → q36_posted_write_flush：1 次 MMIO 读回作为 posted-write 栅栏
  → while(CSB_Read(device, 1/129) != 1) 轮询 done
```
129050 次 start 意味着约 2~4 百万次 volatile MMIO store、129050 次读回栅栏、
以及同样数量级的 done 位轮询；再叠加"每步结束读回结果、下一步重新上传特征"。
历史 wave25 把 7 步减到 6 步（每 item 7 starts），三轮配对 decode 持平——
说明**启动数本身不是当前主瓶颈**，但它与"小包 DMA 次数"同源。

---

## 9. 到 cycle 级了吗？——本轮的判断与结构性推算

**决定：本轮做到 start 级 + DMA 事务(beat/调用)级，不宣称实测 cycle 级。**
原因：本机可读的 NPU 算子设计包里没有时钟约束/实现频率，bitstream 不提供
片上 cycle 计数器或 ILA 波形，也没有可跑的 RTL 仿真/SDF 环境；
没有频率就无法把 13.2 µs/start 换算成 cycles，硬凑一个"cycle 分析"会是编造。

可以做的**结构性 cycle 推算**（来自只读 RTL 常量，标明为推算）：

- 算子设计：`MPMAC_Tin=128`（一次 MAC 归约 128 输入）、
  `FP_MAC_TOTAL_DLY = 1+4+2*log2(128)+1+2 = 22` cycles（FP16INT4 MAC 流水）、
  `ACC_LATENCY=3`、`BN_LATENCY=3`、`FP20_to_FP16_dly2clk`（2 cycles）、
  `CONV_OUT_DW=20`（FP20 累加输出）、`FP16INT4_MAC_ADD_R_DW=5`（5-bit guard adder tree）。
  即一次 128 输入的 INT4×FP16 乘加链，纯组合/流水深度只有几十 cycle。
- 若**假设** NPU 时钟 200 MHz（未证实），13.2 µs/start ≈ **2640 cycles/start**，
  远大于 22-cycle MAC 流水 → 每个 start 的窗口主要被 HBM 权重流读取、
  CSR MMIO 与 done 位轮询占用，而非算术。
- 一个 MVM 的权重读取量举例：2048×512 INT4 = 256 KiB（32 端口各 8 KiB，
  按 256-bit 行即 256 个 beat/port）。这类"beat 预算"可以与 start 数相乘，
  得到理论上界，但要变成实测 cycle 仍需频率与 ILA。

**要做到别人那种 cycle 级，需要补齐的证据**：
Vivado implementation 的 `report_clock_utilization`/时序报告给出实际频率；
在 CSR `start`/`done`、HBM AXI `rvalid/rready`、MAC `dat_o` 上插 ILA 抓波形；
或加 AXI beat 计数寄存器、start-to-done cycle 计数器；
再或用 VCS/Verilator 对 MVM 顶层做带真实 HBM 延迟模型的仿真。
这些都属于"改 RTL/bitstream"范畴，本轮只读、不改。

---

## 10. 瓶颈排序（按可释放的 wall 时间）

| # | 瓶颈 | 证据 | 可释放上界 |
|---|---|---|---|
| 1 | 专家权重 H2C 写 HBM（32 端口跨距、26% miss 率） | 5.870 GB / 7.664 s / 32320 次 | 7.664 s（32% wall） |
| 2 | 特征/结果小包 DMA 延迟（487k 次、86 MB） | 7.309 s / 559256 次中的绝大部分 | 7.309 s（31% wall） |
| 3 | 专家链/权重装载带来的串行等待（prefill 60%、decode 31%） | 6.549 s / 3.307 s | 与 #1 重叠，不重复计算 |
| 4 | Python `_dma` 侧 BN/LUT 表上传 | 2.255 s / 40225 次 | 2.255 s（9.5% wall） |
| 5 | Host 侧 Python/ctypes/策略/CPU 数学 | 3.549 s（含 SSD 0.551s） | ~3.5 s（15% wall） |
| 6 | NPU start→done + CSR 握手 | 1.704 s / 129050 starts | 1.704 s（7.2% wall） |

**理论上限感**：若 #1 完全消失且其它不变，wall 23.696→16.03 s，
decode 2.015→≈3.0 tok/s、prefill 1.742→≈2.5 tok/s。
这只是"上界"，不是承诺；实际受串行依赖、缓存一致性和精度约束限制。

---

## 11. 可行的提速方案（按依赖与风险分档）

### A 档：只动两个自有工程（Compiler / Demo），不改 RTL、不改资产

> 更新（wave29）：下表 A1 类"边界优化"里，`router MVM → 专家链`的重复特征上传
> 已由 B 档联合方案实现并验收通过（decode +4.6%、IDs/text 逐位一致），
> 见 `WAVE29_FEATURE_REUSE.md`。

| 方案 | 具体做法 | 预期 | 风险 / 已有证据 | 验证方式 |
|---|---|---|---|---|
| A1 **连续图链扩展到 prefill/投影边界** | 用 `adr → infer_type → backend.build → get_source` 生成 LN→投影、投影→out_proj 的多步图，中间结果留在 HBM runtime | 直接打 #2（7.31s 小包 DMA 的一部分），历史估计 ~2% DMA（LN→投影），全做可能 ~1s | 数值风险高：`--fa-resident`(#5) 整链 vs host rel L2 0.121、IDs 分叉、DMA +29%；`--moe-resident-prefill` 启动数 count×7 使 dma_s 17.912→18.485 | `tools/compare_fa_resident.py`、三轮配对 IDs/text 精确 + decode/prefill 三小数 |
| A2 **专家链步内多输出/合并** | 把 gate/up 两个 MVM 输出、down 的 ch=2 循环合并为一次 start | 减少 starts 与一次结果读回 | wave25 的 7→6 步实验 launch 72→63 但 decode 三轮持平；说明单项收益 <噪声 | `tools/compare_moe_resident.py` 三轮配对 |
| A3 **异步双缓冲预取专家** | 用一个后台线程/DMA 队列，为下一层/下一 token 预读 preadv 并在 HBM staging 预置；主线程与 NPU exec 重叠 | 隐藏部分 7.664s H2C 与 0.551s SSD（NPU 只有 1.7s 计算可重叠，理论重叠空间有限） | cache 状态/淘汰、MTP 回滚、共享锁语义都要保持；当前所有 DMA 同步串行 | 先做"隐藏 SSD"的小步，A/B 验 IDs/text + `io_breakdown` |
| A4 **缓存策略/池再优化** | 按本次逐层 miss 分布（前 5 层占 decode 上传 26%）做非均匀 pool，或调 horizon、预热热专家 | miss 率 26.3% 每降 1pt≈0.29s（0.22GB 少上传） | 86 是 HBM 容量自动上限；历史 `--cache-policy` / pool 调优无收益 | `tools/compare_cache_policy.py`、`compare_expert_pool.py` |
| A5 **Python `_dma` 表上传合并/常驻化** | BN/LUT/scale 平面按 (层,类型) 一次性上传后复用；减少 40225 次调用 | 上限 2.255s（9.5% wall） | 需保证与生成头地址、zero padding witness、MTP 回滚不冲突 | `io_breakdown['other']` 与 Python `_dma` 调用数前后对比 |

### B 档：需要 Compiler 与 Demo 联合设计（仍是自有工程）

| 方案 | 具体做法 | 预期 | 风险 |
|---|---|---|---|
| B1 **GDN 纯 NPU 化（用户下一阶段目标）** | 让 conv/递推/state/norm 全部上设备，消除 4 次 host↔HBM 边界；用 FP16 输入/FP20 累加的补偿、LUT/scale 校正把 CPU 严格精度门做到 hidden<0.05、state<0.001 | 直接目标不是 0.162s CPU 数学，而是"投影输出读回 + 重传"的小包 DMA；理论可影响 4 层边界×40 层 | 现有 C-family 后端精度门 FAIL（hidden≈4.96%、state≈2.72% vs 0.1%）且更慢；`c-k-narrow` 的冷零 padding/暖 K 窄搬运只是搬运优化，不改精度 |
| B2 **专家打包格式改进** | 让 32 端口数据在同一段连续地址（或让一次 pwrite 覆盖多端口），把 32320 次 H2C 降到 ~1010 次 | 每次事务 ~15µs 的固定开销 ×31200 ≈ 0.47s，加上更好的突发效率 | 需要重新生成 17.11GB 资产；quant-side 只读，需用户授权做数据迁移 |
| B3 **on-device 残差/加权和** | 把 `hidden+routed+shared*sigmoid(scalar)` 放进生成图，避免 2048 向量读回 | 每层省一次 result_read + 一次 feature_upload | FP16 累加数值风险；#6 在边界盘点里被标为"数值风险" |

### C 档：需要 RTL / bitstream / 量化侧协作（当前不可改）

| 方案 | 预期 | 前置条件 |
|---|---|---|
| C1 一次 start 执行多 step（硬件 graph 调度） | 直接压 129050 starts 与 129050 次 flush/轮询 | RTL 改动、bitstream 重烧、CSR 协议变更 |
| C2 HBM 端口交织/scatter-gather DMA | 消掉 32 端口跨距带来的 32320 次 pwrite，专家 H2C 逼近带宽上限 | DMA 引擎与地址映射改动 |
| C3 FP20 直通（去掉每步 FP20→FP16 量化） | 提升 MTP 接受率与深层精度（历史分析：主模型 hidden 偏移是接受率低的根因） | RTL 累加/存储位宽改动 |
| C4 片上专家缓存 / 更大 HBM 窗口 | 直接消掉 #1 | 硬件容量 |
| C5 加 start-to-done cycle 计数器、AXI beat 计数、ILA 接口 | 才能做真正的 cycle 级优化 | bitstream 改动 |
| C6 量化侧用 FPGA 硬件路径的 hidden 重新校准 MTP | 接受率 39.8% → 量化服务器 72.6% 方向的根治 | quant 工程只读，需用户侧配合 |

**推荐顺序**：先 A5 / A3 的"小改可验证"项（都能用本报告同一套 profiler 量化收益），
再进入用户计划的 B1 纯 NPU GDN 精度补偿；A1 因 #5 失败先例要谨慎；
B2/C 档需要与用户确认资产/RTL 授权后再动。

---

## 12. 复现、交叉校验与数据文件

```
# 复现本报告（需要 FPGA 空闲；共享锁有限等待 120s，忙则自动停止）
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python3 -I tools/profile_pipeline.py --profile-output evidence/my_profile.json \
  --no-mtp --backend fpga --moe-backend batch --moe-prefill-groups \
  --expert-slots 86 --fpga-wait-seconds 120 \
  --prompt '你好，请用一句话介绍自己。' --max-new-tokens 64 --output runs/my_profile

# 只分析已有 json（不需要 FPGA）
python3 - <<'PY'
import json;d=json.load(open('evidence/pipeline_profile_v6.json'))
t=d['call_tree'];root=t['decode.step_hidden@decode']
for k,v in sorted(root['child_seconds'].items(),key=lambda x:-x[1]):
    print(k,round(v,3),'s',round(v/root['inclusive_s']*100,1),'%')
PY
```

| 文件 | 用途 |
|---|---|
| `evidence/pipeline_profile_v6.json` | 本报告的权威原始证据（调用树、DMA 分类、启动数、1640 条 cache 事件）；`evidence/` 被 .gitignore 忽略 |
| `PERFORMANCE_NPU_ARMS.json` | §14 三臂对照的精简数据（可携带） |
| `evidence/pipeline_profile_npu_c-full-stage.json`、`..._c-k-narrow.json` | 两个纯 NPU 实验臂的原始证据 |
| `PERFORMANCE_PROFILE_SUMMARY.json` | **随工程可携带的精简数据**（全部表格所需的计数/耗时/阶段分解/逐层 cache 统计），约 40KB，不被忽略 |
| `evidence/pipeline_profile_v1..v5.json` | 交叉校验；v4 起有 child_seconds，v6 起有 per-stage delta |
| `runs/prof_v6/run.json` | 墙钟/速度/配置/布局 |
| `tools/profile_pipeline.py`、`runtime/profiler.py` | 采集工具（可选，不进生产路径） |
| `PERFORMANCE_DEEP_DIVE.md` | 本报告 |
| `HOST_HBM_BOUNDARY_AUDIT.md`、`WAVE22_RESIDENT_CHAIN.md`、`WAVE23_FA_RESIDENT.md`、`WAVE25_SCALE_MERGE_FAILURE.md`、`MTP_ACCEPTANCE_ANALYSIS.md` | 与方案相关的历史实验证据 |

**多次运行的波动**（同命令，v1/v2b/v3/v4/v5b/v6 六次）：
decode 2.015~2.034 tok/s（±1%）、prefill 1.742~1.750 tok/s、wall 23.535~23.696 s；
v6 单次 decode token 延迟 0.415~0.681 s，均值 0.496 s、p50 0.483 s。
所以后续任何 A/B，**小于 ~2% 的差值都不能算提速**，必须三轮配对且 IDs/text 逐位一致。

---

## 13. 术语速查（学习用）

- **HBM 端口 / PORT_STRIDE**：32 个独立 256MiB 地址窗口；一个逻辑向量按端口拆成 32 段，
  所以"上传一个 2048 维 FP16 特征"= 32 次小 pwrite。这是小包 DMA 泛滥的结构原因。
- **runtime storage**：生成头里的板内中间结果区（`0x0e...`/`0x0f...`），
  与 `hbm` 常驻权重区区分；7 步专家链的中间值留在这里，不回 host。
- **start / done**：CSR reg34(MVM) 或 reg145(F2W) 写一次 = 一次设备启动；
  reg1/reg129 是 done 位；`q36_posted_write_flush` 用一次 MMIO 读回保证 start 已落地。
- **零 padding / narrow**：`zero_narrow` 只为"活跃端口"上传/读回特征，
  其余 padding 端口维持会话级正零窗口（本运行 4 次冷初始化、0 witness 失败）。
- **专家 cache slot**：一个"完整路由专家"（gate+up+down 的 32 端口权重）占一个槽；
  `--expert-slots 86` 是**每层**槽数，上限由 HBM 布局公式自动算。
- **decay_lfu / horizon16**：带衰减窗口的最近最少使用淘汰策略；
  `staging` 8 个全局槽用于绕过缓存的专家。
- **inclusive / self / child_seconds**：调用树的三种时间口径；
  本报告所有"互斥阶段表"都用父节点的 `child_seconds`，所以可以直接相加。

---

## 14. 补测：纯 NPU GDN 实验臂（回答"为什么基线仍是 CPU GDN"）

### 14.1 基线是什么，不是什么

2.019/2.134 验收命令**不是"CPU 模型基线"**，而是**当前生产默认、实测最快且逐位一致的配置**：

| 位置 | 该命令里的实现 |
|---|---|
| NPU | 全部投影 MVM（INT4×FP16/FP20）、decode 7 步专家 FFN 链、10 步 full-attention core、其余层 RMSNorm、LM head/argmax |
| CPU | GDN 核心（`cpp`，FP32 C++）、前 31 层 RMSNorm（`QWEN3_LN_CPU_LAYERS=30`）、top8 路由、共享门控/残差/加权和 |

"基线"是**尺子**，不是"要被优化的对象"：判断某个 NPU 化方案有没有收益，
只能拿它和当前最优、可复现、输出逐位一致的配置比；否则测出的"提速"没有参照。
另外历史 A/B（wave22/25/26/27）、用户实测 2.134 t/s、精度门、MTP 回滚验证
全部建立在这条命令上，换基线会切断所有证据链。

但用户的质疑在**方案设计**上是对的：只量 CPU 臂，无法知道"纯 NPU 臂现在差多少、
差在哪"。因此用**同一 profiler、同一命令、只改 `--gdn-backend`**补测两个
RESEARCH_ONLY 实验臂，数据存 `PERFORMANCE_NPU_ARMS.json`（可携带）与
`evidence/pipeline_profile_npu_*.json`（原始证据）。

### 14.2 三臂同口径对照

| 指标 | `cpp`（生产基线） | `c-full-stage`（全 NPU GDN） | `c-k-narrow`（K 窄搬运） |
|---|---:|---:|---:|
| decode tok/s | **2.015** | 1.218 (**-39.5%**) | 1.285 (-36.2%) |
| prefill tok/s | 1.742 | 1.106 | 1.157 |
| wall | 23.696 s | 43.338 s | 41.344 s |
| 生成 IDs / 文本 | 23 / 与基线一致 | 30 / **分叉** | 30 / **分叉** |
| `launches` | 129050 | **466104（3.61×）** | 466104 |
| `dma_s` / DMA calls | 18.443 s / 631801 | 30.939 s / 1092457 | 29.366 s / 1092497 |
| `exec_s`（start→done） | 1.704 s | **7.277 s（4.27×）** | 7.282 s |
| `mvm_s` / `mvms` | 1.704 s / 35539 | 7.277 s / 38850 | 7.282 s / 38850 |
| 专家上传 | 7.664 s / 5.870 GB | 8.431 s / 6.386 GB | 8.420 s / 6.386 GB |
| `gdn_device_s`（板上 GDN） | 0 | 16.125 s | 14.166 s |
| `cpu_math_s` | 1.604 s | 1.539 s | 1.537 s |

### 14.3 差在哪（每 token 归一化，最有说服力的对比）

| 层类 | `cpp` | `c-full-stage` | `c-k-narrow` |
|---|---:|---:|---:|
| **30 个 GDN 层** | **345 ms/token** | **670 ms/token** | **628 ms/token** |
| **10 个 FA 层** | **145 ms/token** | **144 ms/token** | **143 ms/token** |

**只有 GDN 层变了，FA 层完全没变**——这正是"NPU 化 GDN"的纯粹代价：
把 CPU 上 1.5% 的算术搬到板上，换来 GDN 层每 token 多 283~325 ms。
原因不是算术慢，而是控制/状态搬运：GDN 层启动数从 59004 涨到 **264828**
（归一化约 304 starts/层/token，其中 staged 图的 recurrence 段为 196 次 start，
见 `generated_gdn_kn/manifest_gdn_kn.json`），
prefill 的 `npu.native_io_block` 从 1.708 s 涨到 6.172 s（`c-k-narrow` 5.407 s），
`exec_s` 4.27×、DMA 1.6×。再加上 FP16 state 与近似 `appx_*` 运算，
CPU 严格精度门 FAIL（hidden≈4.96%、state≈2.72% vs 0.1%），
所以 IDs/text 分叉（23 vs 30 IDs）。

`c-k-narrow` 相对 `c-full-stage` 的改进是真实的：冷零 padding + 暖步单端口
K-column 搬运把 `gdn_device_s` 从 16.125→14.166 s（-12%）、
GDN 层 670→628 ms/token（-6.3%）、prefill GDN native I/O 6.172→5.407 s；
配合 117120 次跳过写、203520 次跳过读、69120 次 narrow_read_skips，
0 witness 失败。但**离生产基线仍差 1.8×**，且精度门仍不通过。

### 14.4 对"NPU 优化"的实际含义

1. **基线继续用生产配置**，所有提案按同一命令 A/B：三轮配对、
   IDs/text 逐位一致、decode/prefill 三小数、CPU 严格精度门不放宽。
2. **纯 NPU 臂单独作为"实验参照"**，不替换基线；它的价值是指出
   NPU 化要解决的**具体工程目标**：把 264828 次 GDN 启动与对应控制 DMA
   压下来（RTL 一次 start 多 step / FP20 直通 / 状态常驻），
   并补偿 FP16 state 与近似运算的精度，而不是"把基线换成 NPU 后端"。
3. 因此 §11 的 C1（硬件多步图调度）、C3（FP20 直通）、B1（精度补偿）
   是 NPU 阶段的真正主线；A 档小改和 MoE 侧优化继续以生产基线衡量收益。

复现（需 FPGA 空闲，共享锁有限等待 120 s）：

```
for arm in c-full-stage c-k-narrow; do
  QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -I tools/profile_pipeline.py \
    --profile-output evidence/my_npu_${arm}.json --gdn-backend ${arm} \
    --no-mtp --backend fpga --moe-backend batch --moe-prefill-groups \
    --expert-slots 86 --fpga-wait-seconds 120 \
    --prompt '你好，请用一句话介绍自己。' --max-new-tokens 64 \
    --output runs/my_npu_${arm}
done
```
