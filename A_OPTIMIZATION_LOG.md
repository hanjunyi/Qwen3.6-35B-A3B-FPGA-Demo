<!-- Created by hanjunyi -->
# 方案A性能优化日志（未提交Git）

日期：2026-12-05。方案B未提交源码/头/patch已归档到两个新工程的archive/scheme_b_20261205，正式运行回退A。B分析保存在SCHEME_B_PERFORMANCE_ANALYSIS.md。四个旧工程未改，不重烧FPGA，不改系统配置。

## 已实施优化

### 1. 输出清零仅调试

- 默认不逐MVM清零输出；`--debug-clear`保留旧检查。
- 重复覆盖与Python清零路径对拍15个case；首次50usguard版本出现偶发不一致，证据保留a_native_io_exact_v1.json。
- 启动握手guard加到100us后15case全部逐位一致：evidence/a_native_io_guard100_v2.json。不能为提速消除同步。

### 2. C++数据路径

- runtime/native_io.inc完成FP16pack/unpack、32portDMA循环与backendgraph执行，Python每子图一次调用。
- 复用对齐缓冲；专家SSDpreadv/directDMA仍保留。
- 软件FP16round-to-nearest-even避免系统libgcc新_Float16依赖，65536个FP16模式和50000随机FP32转换对拍通过。
- 6个真实FPGA MVM门槛通过，保持原结果。

### 3. LM head连续执行+硬件argmax

- 本地Compiler新增script/only_hbm/qwen36_scheme_a_optimized.py，经adr/infer_type/backend.build生成248320输出argmax图。
- 输入仅上传一次，243个设备输出块连续执行，生成读取R40；正常不读全logits。
- `--full-logits`保留旧分片完整logits诊断，top5在正常硬件argmax模式为null（未读logits不能伪造top5）。
- 3组随机hidden：硬件token等于同次实际full-logits软件argmax。跨靠前/中间/末尾词表测试ID100901、130843、221274。
- 短聊天8生成ID与CPU参考一致。

### 4. 专家设备侧串联（可选，不默认）

- 编译gate/up->分段SiLU->EWmul->down真实NPU图；只上传normalized hidden、读回down。
- `--fused-experts`开启，shared/routed都复用；CPU最后加权合并仍保留。没有声称全部合并已下沉。
- SiLU参数沿用旧工程分段表，非精确CPU SiLU；不能对非线性链用输入缩放。
- 3个真实expertdown与同FPGA未融合参考对比relativeL2约0.010~0.014，通过3%诊断门槛；当前仅有限样本，不作为广泛精度保证。
- 短聊天生成ID保持一致，但路由权重/缓存request会有细小差别；默认保留CPU激活安全路径。

## 已测速度（早期50usguard版本，仅留作过程记录）

相同19prompttoken、8生成token，Linux页缓存/温度等未严格控制，不作精确speedup承诺：

| 版本 | Prefill tokens/s | Decode tokens/s |
|---|---:|---:|
| A历史baseline | 0.411 | 0.343 |
| Native I/O +取消清零、full logits | 0.678 | 0.568 |
| +硬件argmax，默认CPU SiLU | 0.682 | 0.657 |
| +可选fused expert，24cache | 1.010 | 0.959 |
| fused expert，86cache | 1.010 | 1.125 |

硬件argmax早期首tokenhead约0.017s（原nativefull-logits约0.250s）。最终增加guard100us为了覆盖首次偶发同步差异，因此上表不是最终版本计时。

### 最终100usguard版本（实际复测）

| 模式 | Cache/层 | Prefill tokens/s | Decode tokens/s | Head秒 |
|---|---:|---:|---:|---:|
| 默认安全（CPU SiLU） |24|0.563|0.547|0.029|
| 安全（CPU SiLU） |86|0.588|0.637|0.029|
| 可选fused SiLU专家 |86|0.773|0.867|0.030|

三组短聊天都与量化CPU参考8token一致，见runs/a_safe_final_guard100_v1、a_safe_guard100_cache86_v1、a_final_guard100_cache86_v1。最终安全路径建议用户先用86cache验证；fused近似显式选择，不默认启用。条件未完全控制，不能将cache两次运行差值全部归因于槽数。

当前速度仍低于旧3tokens/s；安全同步、CPU中间边界和每专家设备串行成本尚未消除。优化不等于达到目标。

## 专家缓存数量与策略

- 默认 **每层24个完整routed专家**，40层独立配额；另有8全局staging。
- 不是全板仅24个专家，也不是一层所有256expert都驻留。
- 当前最大 **86slots/层**；87超过HBMcache0x0d000000预算。已单元测试24/86允许、87拒绝。
- 新运行时动态计算maxslots，CLI/JSON打印当前配置；后续resident布局改变需重新算。
- 参数：`--expert-slots N`、`--cache-policy lru|lfu|window_lfu|decay_lfu`、`--cache-horizon N`。
- 默认decay_lfu/horizon16。策略含Top8pinning、低频bypass、失败不发布新tag。
- Shared expert、router、GDN/attention、完整LMhead常驻，不参与routed淘汰。
- 86cache短聊天hit5639/miss2681（24fusedhit4829/miss3491）；口径含prefill原顺序policyreplay，非只decode。速度影响实测存在但不保证任意prompt同倍数。

## FPGA互斥锁诊断修正（2026-12-06）

用户86cache/64tokens命令在flock处报Errno11；不是HBM预算问题，而是同一块FPGA被其他进程持锁。

- 增加runtime/fpga_lock.py，匹配/proc/locks的实际inode和内核PID，不把锁文件文本当当前持有者。
- CLI显示PID/命令，--fpga-wait-seconds可等待，默认立即报告占用。保留互斥，不删锁不终止其他任务。
- 4项临时锁单元测试通过：真实owner、忙时明确报错、等释放、参数校验/创建。
- 86槽、64tokens复现等待120秒仍未进入推理：期间观测旧Qwen3原生程序PID1533875和1537784连续持锁。输出为busy诊断，64token推理本次NOT_RUN；没有声称通过。
- 失败目录保留，新运行选择新输出路径。以上修改未提交Git，旧工程未动。

## 使用

安全默认：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py --backend fpga --expert-slots 24 --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 --output runs/my_safe_a
```

可选加速（有SiLU近似，需用户验证）：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py --backend fpga --fused-experts --expert-slots 86 --cache-policy decay_lfu --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 --output runs/my_fast_a
```

源码/头/文档均未提交；用户验证后自己提交。原CPU-vs-FPGA四层~13%relativeL2仍是已知问题，不放宽阈值掩盖。更接近旧3tokens/s仍需要进一步减少CPU边界/设备batch、不是当前已实现承诺。
