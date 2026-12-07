<!-- Created by hanjunyi -->
# MoE提速：批量特征DMA与旧工程执行组织对齐

历史阶段记录；用户已将batch提交为Demo `a33d558d`。后续prefill跨专家合批与可选BN/设备累加见 **MOE_REMAINING_ALIGNMENT.md**，勿将下面历史“未实现/未提交”当当前状态。

日期：2026-12-07。基线Demo `3fb19dee` / Compiler `6cb100b`（用户已提交C）。本轮未提交/推送；旧四工程未修改。

## 本次做了什么

新增 `--moe-backend batch`；默认仍为 `serial`，用户验证后再决定默认。保留原A/C后端选择，MoE优化独立于GDN后端。

对照MoE_Flow_Release的实际主程序：它批量运行top8 gate、CPU ACT、top8 up、CPU MUL、down BN路由缩放及设备累加；并不是整个MoE毫无CPU边界。参考位置：旧程序3911–3975。**本轮先对齐批量执行/小DMA组织，尚未移植旧版BN路由量化和设备累加。**

- Decode：top8实际专家加always-on共享专家，共9组。完整专家缓存一次pin，输入只上传一次。
- 所有gate/up使用原backend.build生成图，每item输出到连续HBM feature记录。
- 一次/port读取9组gate/up；CPU使用与原A完全相同的FP32 SiLU、乘法及FP16舍入。
- 一次/port上传9组down输入，执行原down MVM，再一次/port读取9组down。
- 路由权重仍FP32、原Top8rank顺序累加、共享专家gate仍per-token GEMV。没有ACT近似、新BN量化、设备FP16累加。
- Grouped prefill保持resident-before-eviction、原policy replay；同一专家所需token的输入/输出合并，实际MVM仍T1，不宣称batch GEMM。shared专家对整个chunk批量。
- 特征buffer只在同步C ABI调用期间存活，不与缓存加载异步重叠。最多128item；prefill chunk必须1..128。

## 为什么不先开启已有fused-experts

已有fused路径使用分段SiLU并可能改变路由，且不是原默认A的逐位等价计算。本轮优先降低主机/PCIe调用成本，不改数学和舍入位置。`--moe-backend batch`与`--fused-experts`互斥。

## 接口和内存

- `runtime/moe_batch_io.inc`：复用HAL native aligned buffer；两次C ABI调用；CSR仍调用本地generated/runtime_bindings.h的原gate_up和linear_512_2048图，未手写另一套CSR。
- `runtime/linear.py::expert_batch`保留原projection `_scaled`、逆缩放FP16、product再量化/缩放、down逆缩放FP16边界。
- `runtime/model.py`保持top8rank顺序，只替换专家compute调用。
- 每port scratch：input `0x0e900000`，gate/up `0x0ea00000`，product `0x0eb00000`，down `0x0ec00000`。最大128item每区不超过16KiB；与C numeric/scratch/state、expertcache、BN/LUT区域分离。所有图顺序执行，同一FPGA互斥仍有效。
- 9expert正常路径feature DMA从1440降到128次，数据体积不是主要变化；首次BN初始化可能再增加64次，两种结果须分清。
- Compiler没有源码修改：本轮复用已交付图，避免引入新布局/新数值链。Demo独立部署不新增外部依赖或资产。

## 验证与实际速度

### CPU/布局

- 原始packing测试失败仅因为预期数组shape未flatten；改测试后逐位一致。测试使用与生产相同portpacker，不复刻另一份公式。
- native128/9item featurepack、缩放/舍入/激活对照、非法CLI组合测试通过。
- 原5项cache/prefill/shared回归通过。

### FPGA（互斥锁、板空闲使用）

- 微测9组实际routed+shared：相同输入和不同输入/不同binary scale输出均逐位一致。
- Same input：原约28.38ms，新约7.56ms；首次原包含BN初始化1504次DMA，新128次。
- Different inputs（BN已就绪）：原约25.99ms，新约6.95ms；DMA1440→128；字节相同；MVM27→27。
- 四层2token serial与grouped-batch：hidden/state/Top8routes和followdecode逐位一致。
- 整网同prompt、同86cache、同numpyGDN、同默认decayLFU、19prompt+27generated EOS：生成27ID完全一致。

| 模式 | Prefill(tokens/s) | Decode(tokens/s) |
|---|---:|---:|
| serial原路径 | 0.599 | 0.659 |
| batch新路径（最终源码复测） | 0.956 | 1.364 |

第二个prompt“请用两句话解释为什么天空是蓝色的。”：serial prefill0.594/decode0.650TPS，batch prefill0.915/decode1.323TPS（decode约2.03倍），32个生成ID完全一致。此prompt达到max32而未EOS，不能称完整长回答已验收。

第一个prompt最终复测decode约2.07倍，**未达到旧工程3TPS，不承诺所有prompt同倍率**。两次启动新会话，页缓存状态并非严格冷盘控制；减少的小featureDMA不依赖专家缓存命中，但不能把这一次试验当全面质量/性能验收。

全请求DMA：3,143,808→981,504；MVM65,511不变。缓存策略/路由数学不改。已存在的A-vs-CPU四层约13%误差和C精度失败仍未解决，不能被同FPGAexact掩盖。

证据：
- `evidence/moe_batch_micro_v1.json`
- `evidence/moe_batch_fourlayer_v1.json`
- `runs/moe_serial_baseline_v1/run.json`
- `runs/moe_batch_generation_v1/run.json`（初轮）
- `runs/moe_batch_final_generation_v1/run.json`（最终源码）
- `runs/moe_serial_prompt2_v1/run.json`、`runs/moe_batch_prompt2_v1/run.json`
- `evidence/moe_batch_final_exact_v1.json`
- **`evidence/moe_batch_acceptance_v1.json`**（两prompt总报告）
- `evidence/moe_batch_host_regression_v1/SUMMARY.json`

最终5项新增batch测试及原全套主机回归通过，Demo干净路径重建/CPU单层通过。尝试独立子agent review因父工作目录非Git仓库而未能启动；不声称做过独立review。

## 用户复测

Demo根目录，选择新输出目录：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend numpy --moe-backend batch --expert-slots 86 \
 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
 --max-new-tokens 64 --output runs/my_moe_batch
```

对照改 `--moe-backend serial`并换output目录。`--serial-prefill`只改prefill组织，MoEbackend仍独立可选。

严格同板对照工具：

```bash
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_moe_batch.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_moe_batch.py --output evidence/my_moe_batch_exact.json
```

下一步才是独立考虑旧版down BN路由权重表、top8设备累加、跨层HBM连续数据流；这些改变FP16舍入位置，需要自己的精度门槛，不能直接包装成本轮exact优化。
