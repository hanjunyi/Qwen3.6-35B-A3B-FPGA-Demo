<!-- Created by hanjunyi -->
# Wave 32：把专家链的 BN/scale 平面构造搬进 C++ HAL（NPU 臂 host 侧优化）

## 起点

代码已回退到用户提交的 HEAD（cpp 默认 2.22 t/s + wave29 特征复用）。
先复测纯 NPU 臂 `c-k-narrow --no-mtp`：`evidence/pipeline_profile_npu_head_v1.json`，
decode **1.325 t/s**、dma_calls 1055377、GDN 层 611 ms/token；
与 wave28（wave29 之前）1.285 相比，说明**特征复用已自动作用于 NPU 臂**（D2 已完成）。

当前 NPU 臂 decode 21.7 s 的分解里，`experts.resident_chain@decode` 的
**host self 1.18 s**（1160 次调用 × ~1 ms）是纯 Python/NumPy 开销：
每次调用为 9 个专家构造 32 端口 ×352 B 的 BN/scale 平面
（`identity_bn`/`np.full`/`view`/`reshape`）并展开 72 个图绑定地址，
然后再 `board.upload(planes, ...)` 做 32 次 pwrite。
低端板 CPU 弱，这类 host 工作比本机服务器更贵，因此是"尽可能用 NPU"的合理目标。

## 做法（Demo 内，Compiler 主线不动）

`runtime/moe_resident_io.inc`：
- 把原 `q36_moe_resident_io` 的链执行抽成 `q36_moe_resident_run`（行为不变）；
- 新增 `q36_moe_resident_fast_io`：接收每专家 3 个权重地址 + 每行输入 factor，
  在 native 侧构造**逐位相同**的平面（`uint32(q36_half(gain)<<16)` 的 identity BN、
  FP16(2^8) 的 scale 平面、1/2^8 的 down BN），一次一个端口填充并 `io.transfer`，
  再展开 8×count 个图绑定参数调用同一个 `q36_moe_resident_run`。
  仍是 32 次 pwrite、同样的 7 步生成链、同样的复用特征与结果读回。

`runtime/moe_resident.py` / `runtime/linear.py` / `tools/generate.py`：
`--moe-resident-fast` 开关（**默认关闭**），`run.json optimization.moe_resident_fast`。
关闭时保留原来的 Python 平面构造作为逐位一致性参照。

## 过程中发现并修掉的内存 Bug

第一版 fast 入口 `io.reserve(bytes+4096)` 只留了 1 个端口的平面大小，
却按 `port*bytes` 写满 32 个端口（count=9 时写 101376 B 到 7264 B 缓冲），
进程结束出现 `double free or corruption (!prev)`（Aborted/134）。
**该版全部 A/B 数据作废**；改成"填充一个端口→立即 transfer→复用缓冲"，
`io.reserve(bytes+4096)` 与写入量一致，重跑短命令 rc=0 无 core dump 后才重新采样。

## 验收（修复后，三轮配对，同命令仅差开关）

| NPU 臂 round | off | on | IDs/text | resident_chain self |
|---|---:|---:|---|---:|
| 1 | 1.323 | 1.355 | 逐位一致 | 1.177→0.151 s |
| 2 | 1.338 | 1.365 | 逐位一致 | 1.146→0.146 s |
| 3 | 1.350 | 1.366 | 逐位一致 | 1.134→0.147 s |

decode 均值 **1.337→1.362（+1.9%）**，host 侧 self 稳定减少约 **1.0 s/运行**；
prefill 基本不变。cpp 默认路径三轮：2.120/2.165/2.216 → 2.162/2.164/2.159
（均值 2.167→2.162，**持平**），IDs/text 三轮全一致。
缓存策略扫描（lru / horizon32）无额外收益，与历史结论一致。

**为什么 self 少 1.0 s 但 decode 只快 1.9%**：32 次平面 pwrite 本身仍在
（约一半原 self 时间），只是从 Python 侧移进了 native 入口；真正省掉的是
NumPy 平面构造与地址展开。本机 CPU 快，所以收益接近噪声门槛（2%）；
**低配板 CPU 弱时这部分 Python 工作的权重会放大**，这是保留该开关的主要理由。

## 决定

**保留为 opt-in `--moe-resident-fast`，默认关闭**：本服务器实测 +1.9% 未过
既定 2% 门槛、cpp 路径持平，按用户"无效改动不保留为默认"的口径不推广；
但它逐位一致、风险低、且专门减少 host CPU 工作，适合在低配板上做 A/B，
若那里收益明显再把默认打开。契约 `tests/test_moe_fast_wave32.py`。

复现：基线命令加 `--gdn-backend c-k-narrow --moe-resident-fast`，
对照去掉该开关；`tools/profile_pipeline.py` 可直接看
`experts.resident_chain@decode` 的 self_s 变化。

本轮未提交、未改 Compiler、未改只读工程、未改硬件/RTL/bitstream。
