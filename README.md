<!-- Created by hanjunyi -->
# Qwen3.6-35B-A3B 独立 FPGA Demo（方案A）

## 部署时只需本工程

**构建和推理不依赖 Compiler、Quant、MoE_Flow、旧dlavm、Qwen3.5或原模型目录。**

已经包含：本地 backend.build 头文件、FPGA HAL、CPU GDN/attention、全部文本量化打包权重、norm、BF16 embedding、GDN参数和tokenizer。没有指向旧工程的运行期symlink。

迁移需保留 `assets/`、`generated/`、`generated_opt/`、`runtime/`、`tools/`；可排除 `.git/`、`archive/`、`packed/`（旧原型缓存）、`build/`、`runs/`、`evidence/`。Git不包含assets，需单独复制部署数据。目标机器重新build。

`assets/weights`约16.9GiB（31,141矩阵）；embedding约970MiB；新增 `assets/experts_packed` 为按层索引的专家SSD存储，约15.9GiB。当前保留矩阵文件供CPU对拍，部署需包含两者，不是只复制源码。

## 构建与运行

依赖：Linux、Python>=3.11（按requirements.txt中已测NumPy/Transformers版本）、支持C++17的g++；FPGA运行需XDMA驱动和已烧录匹配的32port×256MiB比特流。

```bash
cd Qwen3.6-35B-A3B-FPGA-Demo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --backend fpga --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 \
  --output runs/my_chat
```

输出目录必须不存在。`--backend cpu`使用相同本地量化权重参考；`--ids`只用于绕过模板的原始token测试。batch=1、greedy、context<=2048，纯文本；vision/MTP不支持。

板测默认选CPU14；若目标进程可用核中没有CPU14，自动选首个可用核，并记录实际affinity。可用 `QWEN36_CPU=<核号>` 指定，或 `QWEN36_CPU=inherit` 保持原绑核；跨机器性能不能直接比较。禁止并发操作同一FPGA，使用shared flock和设备占用检查。不重烧bitstream、不改系统配置。

## 真正的旧式编译链对接

开发端 Compiler 使用 `adr` 算子图 → `infer_type` → `backend.build`。

Demo `generated/`中的每个子图头包含 `hbm*`、`runtime*`、参数装载、CSR step和`model_run()`。HAL调用这些真实函数，不解释JSON节点、不使用LayerGraph/callback。

- GDN输入：一次子图连续运行QKV、Z、a、b，然后CPU GDN核心。
- Full attention输入：一次子图连续运行Q/gate、K、V，然后CPU attention核心。
- Routed/shared expert：一次gate/up子图，CPU SiLU乘法，再运行down子图。
- out、router和LM head tiles：独立MVM子图。

`model_manifest.json`只描述backend分配的地址与形状，不是第二套模型调度语言。host模型流程在 `runtime/model.py`，CPU数学在 `runtime/cpu_math.py`。

动态权重装载使用runtime的signed-INT4 pack布局和直接DMA，按manifest绑定地址。头文件保留旧式文件load函数；当前HAL不调用文件装载，若误调用会明确报错，不静默跳过。

## 准备/更新部署数据（开发机器操作，已完成）

下列操作是显式的一次性数据导入，不是成品运行依赖：

```bash
python3 -I tools/prepare_assets.py \
  --quant /path/to/all_weights --model /path/to/original-model
```

只读来源，将compact HBM权重、scales、norm、embedding、GDN小参数和tokenizer写到本工程 `assets/`。源工程不修改。已有完整manifest时拒绝覆盖；更新资产请用 `--output` 指定新目录，验收后再替换部署目录。LM head按tile处理，不整体加载巨型权重。原模型许可证原文保留在assets。

Compiler更新时，由开发端 `compiler/export_demo.py --demo ...`显式复制新头，随后Demo本地build；部署端不需要Compiler。

## MoE优化与速度输出

已将非routed权重（包含每层shared expert、router和完整LM head）常驻HBM；routed expert使用每层默认24槽+8个全局staging槽，默认decay-LFU，支持LRU/LFU/window-LFU。完整gate/up/down专家记录从本工程SSD indexed pack按需preadv读取，合并连续专家和连续HBM目标，复用对齐DMA buffer。Shared expert不参与top8或淘汰，每token都会执行。

默认prefill按层/专家聚合；GDN/KV保持token顺序，合并保持原top8累加顺序。`--serial-prefill`可切回同缓存策略的token串行对照。

```bash
python3 -I tools/generate.py --backend fpga --expert-slots 24 \
  --cache-policy decay_lfu --cache-horizon 16 --prefill-chunk 32 \
  --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 --output runs/my_moe_check
```

CLI和`PERFORMANCE.txt`分别打印prefill、decode速度和耗时，均三位小数。decode只统计反馈decoder+LM head，首token单独统计TTFT；JSON保留完整精度。专家hit/miss、淘汰、bypass、读取/DMA台账见run.json和expert_cache.json。

详细分工、数据量、验收与限制见 **MOE_OPTIMIZATIONS.md**。

## 方案A提速（本地未提交）

方案B已归档并回退A。分析见 `SCHEME_B_PERFORMANCE_ANALYSIS.md`；逐项优化/计时/对拍见 `A_OPTIMIZATION_LOG.md`。

默认使用C++32port DMA/FP16pack，取消逐输出清零，LMhead连续执行读取硬件R40argmax。`--python-io`保留原DMA诊断路径；`--debug-clear`启用输出清零；`--full-logits`保留CPUargmax和top5诊断（正常硬件argmax没有读取top5）。

`--expert-slots N`表示**每个decoder层保留N个完整routed专家缓存槽**，不是每token执行N个专家。每token仍top8，shared expert另行常驻。默认24、当前预算最大86；40层各有独立配额，另留8个全局staging槽。超预算明确拒绝。`--cache-policy lru|lfu|window_lfu|decay_lfu`、`--cache-horizon`可配置。

### FPGA正在被其他进程使用

`BlockingIOError: [Errno 11]`若发生在flock阶段，表示另一任务持有xdma0锁，尚未运行NPU，也与专家槽数无关。已改为显示内核真实持锁PID/命令，不使用锁文件内可能陈旧的PID判断。

可用 `--fpga-wait-seconds 600` 最多等600秒；默认0立即报告占用。如果旧Qwen3程序持续重复测试，新Demo可能一直拿不到锁，需要先让该任务正常结束。不要删除 `/tmp/moe_flow_xdma0.lock` 或绕过互斥，否则两个独立锁inode可能允许同时访问板卡。

示例（使用新输出目录）：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --backend fpga --expert-slots 86 --cache-policy decay_lfu --fpga-wait-seconds 600 \
  --prompt '你好，请用一句话介绍自己。' --max-new-tokens 64 --output runs/junyi-a-opt-1
```

已失败的run目录保留错误记录，不会覆盖。重新运行请选择新的输出目录。

安全推荐验证：
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py --backend fpga --expert-slots 86 --prompt '你好，请用一句话介绍自己。' --max-new-tokens 8 --output runs/my_safe_a
```

可选 `--fused-experts` 把gate/up->SiLU->mul->down串联NPU，使用分段SiLU近似，有限对拍通过但不默认开启。最终100usguard测得安全24cachedecode0.547TPS、安全86cache0.637TPS、fused86cache0.867TPS。三组短聊天8ID一致，不是广泛精度保证，不承诺旧3TPS。

新增nativeFP16和cachecapacity单元测试、hardwareargmax/fusedexpert微测试及native/Python exact对拍工具。首次短guard对拍失败保留；加长guard后15case逐位一致。

## 验证

```bash
python3 -I tests/test_cpu_math.py
python3 -I tests/test_layout.py
python3 -I tests/test_compiled_schedule.py
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_deployment.py
OPENBLAS_NUM_THREADS=1 python3 -I tools/test_fpga_mvm.py \
  --real --output evidence/my_mvm.json
OPENBLAS_NUM_THREADS=1 python3 -I tools/compare_layers.py \
  --layers 0,1,2,3 --tokens 108386,3837 --output evidence/my_four_layers.json
```

独立部署测试复制本地源和资产到新目录，不带build，重建HAL并禁止读取其他工程，然后运行CPU单层。测试中的hardlink是节省磁盘的本地测试手段，**不是部署软链接依赖**；成品复制得到同样字节。无真实异机FPGA验证，不保证其他驱动/bitstream直接兼容。

## 当前验收结果

- 新backend头三组FPGA合成MVM通过。
- 新多输出GDN + MoE子图两token单层对拍通过。
- 40层、19-token聊天输入生成8token：`你好！我是通义千问，`，与本地量化CPU参考一致。
- 四层第二token layer3仍约13.17% relative-L2，超过10%门槛，且一个route expert不同。**失败保留，精度未全通过。**
- 原始token smoke历史差异未解决。
- MoE优化已补齐并测试：shared/non-routed常驻、完整专家cache、decay-LFU/staging、preadv/DMA合并、buffer复用、grouped prefill。NPU单次子图仍token=1，未实现batch MVM或异步预取；短聊天不是长序列/广泛质量验收。
- 方案B试验已归档并回退A；方案C未启动。新的A优化未提交，等待用户验证。

原LayerGraph实现、旧产物及旧测试证据保存在archive/evidence/runs，正式build不引用。不要将归档中的说明当成当前部署步骤。

完整进度见 `PROGRESS.md`。
