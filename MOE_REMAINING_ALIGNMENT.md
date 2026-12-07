<!-- Created by hanjunyi -->
# 旧Qwen3-30B剩余MoE优化对齐

日期：2026-12-07。开始时用户提交的Demo基线 `a33d558d`、Compiler基线 `6cb100b`。本轮新改动不commit/push，旧四工程只读。

## 结论与推荐

1. **推荐：`--moe-backend batch --moe-prefill-groups`**。保持已提交batch的数值边界，进一步跨同批缓存内的不同专家合并prefill任务。两个prompt的生成ID相同，四层hidden/state/routes/followdecode逐位一致。主要收益在prefill，decode路径未改变。
2. **实验：`--moe-backend device`**。对齐旧工程的down投影BN路由权重表和rank顺序设备累加。改变FP16舍入位置，有限数值对照通过，但没有明确优于精确batch的速度优势，不默认、不推荐替换精确batch。
3. 缓存、top8和shared规则不变：测试86slot/层，默认仍24；策略decay_lfu/horizon16；8全局staging；shared常驻且不占routed配额。
4. **不是旧工程整条无host中间值数据流的完全移植**。CPU激活、router选择、GDN/普通norm、最终MoE残差仍有host边界。没有声称达到旧3TPS或完成所有模型质量验收。

## 与旧工程具体对照

旧只读主程序 `MoE_Flow_Release/multi_block_gptq_261012_generate_time.cpp`：

| 旧能力/位置 | 当前状态 |
|---|---|
| 缓存pin/动态专家权重：3896附近 | 已有完整专家cache/policy/staging，沿用 |
| Gate×8/ACT/Up×8/MUL：3911–3940 | 已有批量特征DMA＋精确CPU激活；非全NPU，保留 |
| BN LUT：1652–1714；down路由BN：3952–3963 | **本轮新增可选device路径**；本地32port参数布局，初始化一次 |
| Down0/Down1/add，后续rank迭代：3967–3975 | **本轮新增可选device路径**；同rank顺序，FP16双buffer加法 |
| prefill合并专家任务：3560附近 | 本轮跨多个同时驻留专家合并任务，保留cache寿命和原rank贡献索引 |
| 单tokenLN1输入和MoE结果保留HBM：3651–3664、3978–4004 | 仅部分对齐：decode输入已复用，但本模型仍有hostnorm/GDN/最终residual；不做跨block假融合 |
| SSD preadv/coalescing、复用DMA buffer | 已有实现，未新增异步预测预取/O_DIRECT；旧代码不是这些功能的证据 |

## 精确跨专家prefill合批

原batch按单专家收集多个token：小chunk中不同专家经常只有1–3个任务，每个专家发起两组native调用/128次featureDMA。

新路径：
- Cache区分**初始resident（先消费再替换）→最终resident→staging每8专家**。
- 每个区的实际专家及地址以一组同步交给模型；先将所有token/rank任务拼接，每128item一批。
- `active`中同时保存该组所有专家地址。**每次gate/up和down全部完成后才允许覆写相关缓存槽**，不保存延迟回调或异步weight指针。
- contributions仍写到原 `(token,rank)`，后续8次FP32rank累加不变；shared仍原per-token GEMV gate。
- cache policy仍按原token顺序clone/replay；整个group执行成功后才发布，失败poison session。
- batch组最大128是featureDMA批量，不是NPUbatch GEMM：MVM仍T1、次数不变。

### 实测

同prompt短run8generated：

| 选项 | Prefill TPS | Decode TPS |
|---|---:|---:|
| 已提交batch | 0.948 | 1.324 |
| batch＋prefill-groups | 1.330 | 1.408 |

prefill明确提速；decode算法未变化，不将短run差异归因于此选项。19prompt＋27generated较长run：prefill **1.341TPS**、decode **1.393TPS**，27个ID与已提交batch相同。第二个promptprefill **1.270TPS**、decode **1.362TPS**，32ID相同（达到max32，未EOS）。历史batch两个promptprefill约0.956/0.915TPS，页缓存/负载未严格冷盘控制，不保证固定倍率。

短run26decoder tokens整请求：feature+cacheDMA651648→370560，字节5716756480相同，MVM36004相同。减少的是小syscall/native调用，不改变expert选择或权重数据。

## 设备BN路由＋FP16累加（实验）

- `runtime/moe_bn.py`生成正FP16位型0..1的驻留BN表，0x3c01条记录，每记录256B/port，总约120MiB/板；收益/启动成本分别看，初始化计入setup。
- 地址 `0x0d200000 .. 0x0d5c0100`（每port），不与resident/cache、LMheadBN、ACT表或C-state重叠。扩展有限gain临时区 `0x0d600000`；不读取旧工程资产。
- CPU router权重先round为FP16，down MVM BN高16gain、低16zero bias；shared身份gain=1、shared scalar仍host。
- gate/up和SiLU保持原batch的精确数学。down输入改用9item共用幂次scale（取各item安全scale最小值），在设备保持放大输出，完成累加后统一还原。
- rank0输出作为初态，rank1–7各运行down＋add，两个独立sum buffer pingpong，无in-place假设。shared输出另写最终sum旁边；一次连续DMA取回routed sum与shared。
- **量化/舍入不同于FP32host加权累加**；不能声称逐位等价。包含权重FP16量化、共同inputscale引入不同FP16量化、逐次FP16sum。
- device模式prefill也执行相同device算术，暂为token-serial；不偷偷用精确batch prefill再切近似decode。`--moe-prefill-groups`不能与device合用。

### 失败与修正

最初将每expert逆输入scale直接塞入BN，tiny routed输出relativeL2约7%–19%，固定1%门槛FAIL。证据 `moe_device_micro_v1.json` 保留。

改共同幂次scale并统一逆缩放后：四层随机真实专家weighted sum微测relativeL2 **0.106%–0.278%**，共享输出误差0或极小，通过原1%门槛。16真实teacherforced token单层hidden最大 **0.208%**，routeIDs不变。这里只是有限MoE/单层对照，不是广泛模型精度保证。

初次shared与sum分开读回为160featureDMA/层；最终写相邻记录后降至128，与精确batch相同，仅减少down读取字节。**新增7次deviceadd START**：100us握手保留，额外调度成本抵消小数据读取节省。

正常steady micro：batch约6.34ms、device约6.96ms；device更慢。整网最终27token介绍：prefill **1.174TPS**、decode **1.390TPS**，ID与batch一致；精确groups约1.341/1.393TPS。不宣称device是性能升级，也没有覆盖第二prompt的device质量。

## 本轮文件/编译部署

Compiler：新增 `script/only_hbm/qwen36_moe_device_sum.py`。

```bash
python3 script/only_hbm/qwen36_moe_device_sum.py
python3 compiler/export_demo.py --demo /path/to/Qwen3.6-35B-A3B-FPGA-Demo
```

生成 `output_moe/`：add2048的真实adr/infer_type/backend.build图、old-styleCSR/model_run、bindings和清单；复制到Demo `generated_moe/`。没有新模型IR或CSR解释器。

Demo：新增BN表生成、设备down/sumnative桥；修改cache同步group接口和模型prefillgroups。构建/运行仅用本地头/源码/资产，目标机器无需Compiler或旧工程。**迁移必须多带 `generated_moe/`**，HAL无论选哪条backend都要包含它。共享权重/专家数据不变。

## 用户复测

推荐精确优化（新output目录）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend numpy --moe-backend batch --moe-prefill-groups \
 --expert-slots 86 --cache-policy decay_lfu --cache-horizon 16 \
 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
 --max-new-tokens 64 --output runs/my_moe_groups
```

对照移除 `--moe-prefill-groups`。默认serial未改，必须显式指定batch。GDN选项独立；以上速度是numpy（方案A）搭配新MoE，不是C速度。

实验设备累加：将 `--moe-backend batch --moe-prefill-groups` 换为 `--moe-backend device` 并换output目录。它会明确打印近似警告，不是推荐生产路径。

单项验证：

```bash
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_moe_remaining.py
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_moe_batch.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_moe_batch.py --prefill-groups --output evidence/my_groups_exact.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_moe_device.py --real-layer --output evidence/my_device_errors.json
```

Compiler独立迁移测试 `tests/test_moe_standalone.py`、Demo本地迁移build、原全部host回归通过。旧A-vs-CPU四层13%误差和完整C质量门槛失败未解决，不能被本轮MoE对齐掩盖。

关键证据：
- **`evidence/moe_remaining_alignment_report_v1.json`**（本轮总报告）
- `evidence/moe_prefill_groups_exact_v1.json`
- `evidence/moe_groups_staging8_exact_v1.json`（8槽下staging/淘汰仍逐位一致）
- `evidence/moe_device_micro_v1.json`（FAIL）
- `evidence/moe_device_scaled_micro_v2.json`
- `evidence/moe_device_final_coalesced_v3.json`
- `evidence/moe_device_real_layer_v1.json`
- `evidence/moe_remaining_host_final_v1/SUMMARY.json`
- `runs/moe_remaining_groups_long_v1/run.json`
- `runs/moe_device_final_readback_v3/run.json`
- `runs/moe_groups_prompt2_v1/run.json`

本轮不自动提交/推送。FPGA通过互斥锁使用，其他人持锁则只有限等待；不kill、不移除lock、不重烧bitstream。