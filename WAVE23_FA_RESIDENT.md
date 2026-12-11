<!-- Created by hanjunyi -->
# 第二十三次：#5「FA gate→o_proj」30b 式连续链（实现完成，验收不通过）

用户授权最大权限做 `HOST_HBM_BOUNDARY_AUDIT.md` 的 #5：把 `q36_fa_io` 读回 o0/o1 → host norm/rope/gate/concat → `o_proj` 上传 变成生成头内连续 CSR、中间留 HBM、一次 native 入口。

## 1. 实现（Compiler + Demo）

**Compiler** `script/only_hbm/qwen36_fa_gate.py`：生成 `output_fa_gate/q36_fa_gate.h`（3 个 CSR step：`activate(sigmoid)` → `elementwise mul(ctx,act)` → `elementwise mul(scale)`）、`bindings_fa_gate.h`、manifest `q36-fa-gate-v1`；`export_demo.py` 导出到 `generated_fa_gate/`。主线仍 `adr → infer_type → backend.build → get_source`。

**Demo** `runtime/fa_resident_io.inc`：`q36_fa_resident_io` 一次 native 入口内连续执行
```
上传 6 个 FA 输入 + gate 平面
→ q36_fa_full_bind (10 CSR steps)
→ q36_fa_gate_bind (3 CSR steps)
→ q36_run_backend_graph(case 11 = qwen36_linear_4096_2048 o_proj MVM, 1 step)
→ 一次 q36_receive_feature 读回 attention (2048)
```
`runtime[4]=runtime[3]+128` 把两个 2048 通道 FA 输出拼成连续 4096 通道 ctx 输入；`runtime/fa_resident.py` 上传 `table('sigmoid','optimal')`、固定 `2^8` scale 平面、`identity_bn(2048,2^-8)` 作 o_proj BN gain，把 host 二进制缩放等价搬进设备。`runtime/fa.py`、`runtime/model.py` 的 `layer/prefill` 加 `--fa-resident`（**默认关闭**）分支：链开启时 `step()` 直接返回 attention，`model` 跳过 o_proj 调用。

## 2. 逐段隔离实验（全部板级，用于定位）

| 检查 | 结果 |
|---|---|
| 紧凑 runtime4 绑定是否破坏 FA core：`q36_fa_resident_core_io` vs `q36_fa_io`，同 session 与干净 session 两种 | out0/out1 **逐位一致**（rel L2 0.0） |
| 紧凑区 256B/port 读回 vs `concat(out0,out1)` | **逐位一致**（cos 1.0） |
| sigmoid ACT 步（optimal 表）vs host sigmoid | rel L2 0.0040~0.0045（16 段表固有近似） |
| gate EW 输出（scratch）vs `core*sigmoid(gate)` | rel L2 0.0042 |
| scale EW：`FA_RES_CTX/256` vs scratch | **逐位一致**，scale 平面=256、BN gain=1/256 正确 |
| 链 attention vs `W@(FA_RES_CTX/256)`（同链中间值） | rel L2 **6.6e-6**（o_proj 缩放等价成立） |
| **链 attention vs host 路径 `W@ctx_host`** | **cos 0.993、rel L2 0.121（约 12%）** |

即：**每个单独环节都正确，串起来与 host 路径差 12%**。差异出现在 `q36_fa_full` 输出被 `q36_fa_gate`（4096 通道 EW/ACT 图）读取时的跨图 stride 语义：单图各自读回时布局一致，但跨图连续执行时 4096 通道 EW 的 head/group 解释与 `q36_receive_feature` 的 2048 通道读回不完全等价。没有 VCS/RTL 级 step 对拍，不能断言具体寄存器；因此不改 RTL、不猜补偿系数。

## 3. 整网 A/B（`tools/compare_fa_resident.py`，`/tmp/fa_resident_ab_v3/SUMMARY.json`）

| 项 | host 路径 | resident 链 |
|---|---|---|
| decode TPS | 1.948 | 2.039 |
| prefill TPS | 1.695 | 1.728 |
| dma_calls | 631,833 | **816,178（+29%）** |
| dma_s | 18.468 | **22.281（+3.8s）** |
| native_graph_calls | 4,920 | 5,940 |
| IDs/text | 基准 | **分叉**（23 vs 36 IDs，文本完全不同） |

与用户"少搬运"目标相反：链本身省掉 o0/o1 读回与 context 上传，但新增 gate/scale/BN 平面上传与 3 个设备 step，且数值偏差使生成路径分叉。

## 4. 结论与后续

- **验收不通过**：`--fa-resident` 保持**默认关闭**（`--no-fa-resident` 可显式对照），manifest `RESEARCH_ONLY`/`production_promoted=false`；不放宽任何精度门槛，不宣称 #5 完成。
- 现有 `decode 专家链`（第22次）仍是默认唯一的 30b 式融合链；`HOST_HBM_BOUNDARY_AUDIT.md` 的 #5 状态从"下一阶段最高优先"更新为"已实现、验收不通过、失败证据见本文"。
- 要继续 #5 需要：① RTL/VCS 级对 `q36_fa_gate` 的 4096 通道 EW 做逐 step 布局对拍，定位跨图 stride 语义；或 ② 把 gate 图改成两张 2048 通道 EW 并在设备内完成拼接（需要新的 layout 算子，历史 `adr.reshape` 对 HBM 张量在 `infer_type` 失败）；两者都属独立大改。
- 保留诊断入口 `q36_fa_resident_core_io`、`q36_fa_resident_act_probe` 与 `tools/compare_fa_resident.py`，便于后续复现上述隔离结论。

旧工程/工程6/Quant/远端只读，不改 bitstream/驱动/系统配置，共享锁有限等待、不 kill 他人进程；不 commit/push。
