<!-- Created by hanjunyi -->
# GDN对齐与阶段合批优化（未提交）

日期：2026-12-08。用户已提交基线Demo78947336 / Compiler2d3abbe。本轮不commit/push，四个旧工程只读，FPGA使用现有互斥锁，不取消100us握手保护。

## 参考实现核对

本地 `qwen35_p023_native16_final_20261201` 的REPORT/REPRODUCE_GUIDE明确是16port ASIC Native16软件模拟器研究包，不能把它当成同32port FPGA的5TPS证据。此次未定位到用户所述5TPS的原始FPGA执行/计时入口；不否认该结果，但不能声称已直接移植那条运行链。

参考CONFIG_MANIFEST记录：有效state为16head×64×64；本模型为32head×128×128，state元素量8倍。参考prefill固定物理T64、有效18token，NeumannN3/S15/binary316START；decode是持久State/Conv/KV递推，非每token做矩阵求逆。参考还包含Native16 ID1packed/K64F2W、Kpad省略、AVX2/TBB4核模拟器优化，这些不等于当前FPGA硬件可直接用的算子。

当前Qwen3.6与参考遵循同类GatedDeltaNet递推：

```
conv4(raw) -> SiLU
q,k = L2Norm(q,k); q *= 1/sqrt128
beta=sigmoid(b)
alpha=exp(-exp(A_log)*softplus(a+dt_bias))
D=alpha*S
prediction=k^T*D
update=beta*(v-prediction)
S_new=D+outer(k,update)
y=q^T*S_new
context=RMSNorm(y,direct_norm_weight)*SiLU(z)
```

16个q/khead映射到32valuehead：每个q/khead对应连续2个valuehead。普通decodernorm使用1+weight，GDNnorm直接weight；不改变这些定义。参考模型的有效维度、权重、norm/epsilon或端口间距不能直接套用。

本地vendored kvcache.py第190–240行已有历史硬件bug记录：强制headpack可能deadlock，多head每头独立输入转换有拍首索引问题。**这些是代码中的历史记录，不是本轮重新复现的芯片结论。** 因此本轮保留安全逐head F2W/MVM，仅在布局连续、元素独立阶段做合批；不盲目开启多head转换。

## 实现的优化

新增可选 `--gdn-backend c-full-stage`，仍是GDN算术NPU的完整C后端，不是切回A。另有定位对照 `c-hybrid-stage`，CPU精确非线性、NPUstate。

### 1. 按阶段合并32head EW

原C每head完整链，共320次recurrent START。新链：

```
全部head decay（1）
32head F2W+prediction（64）
全部head sub+beta（2）
32head F2W+outer（64）
全部head state-add（1）
32head F2W+qread（64）
=196 recurrent START
```

不改每个元素的FP16舍入位置/递推顺序。State仍同HBM双bank、相同head4096B/port；只改变独立head之间调度顺序。整GDN c-full339→215次START（投影/outprojection在外，不包含），c-hybrid327→203。

### 2. conv→SiLU消费者连图

卷积加法和x*sigmoid在同一真实dlavm图内执行，省去8192维conv读回再上传（64次小DMA/层）。最终混合QKV仍返回host用于head重排/归一化的范围调整，不能称整个GDN无host中间边界。

### 3. 实际128维head只传有效8port

state/value/query实际128channels，物理512padding。新control每port0x44000B：前8port每步更新，其余24port只初始化补零一次；qread只读取8个有效port。原C recurrent写同control区域时清除padding-ready标志，再次stage会重新初始化零padding，不复用脏数据。标志存在本会话nativeIO对象，不跨进程持久化。

每步主要control传输从32port×266240B降到8port×278528B；尽管对齐后的单port略增，总量下降约74%。整个模型仍串行复用scratch，不支持同板并发decoder。

## 数值与启动/性能验证

- 初始仅EW合批：5步hybrid输出/state逐位一致；约49.7→37.2ms/层/token。
- fullC32步：输出/state逐位一致；339→215START，约56.4→44.0ms。
- 加conv消费者融合：8步逐位一致，约42.9ms。
- 加有效port传输：32步输出/state全部逐位一致；稳定约**56.4→33.0ms/层/token**，降低约41%，首step另有补零初始化约8ms。
- 四层同stage grouped/serialprefill、state、followdecode逐位一致；reset正常。
- Compiler干净目录重建新图/头编译通过；原A编译回归通过；Demo独立迁移和主机回归通过；MoE原测试通过。
- 早期stage版本整网相同MoEbatch/groups、同numpy之外的完整C：8generated decode0.419→0.505TPS，IDs相同。该数字只对应未做有效port优化版本，不冒充最终。

**对原C逐位一致不代表对CPU模型精度通过。** 原C真实输入state误差/路由差异等仍然存在，严格门槛不放宽。当前仍不快于方案ACPU GDN，不称已达到Qwen3.5的5TPS。

最终较长同条件运行：19prompt、max32，原C和stage均31token后EOS、所有生成ID完全一致。原Cprefill **0.413TPS**、decode **0.422TPS**；stageprefill **0.575TPS**、decode **0.592TPS**（decode约1.40倍）。16个真实teacherforced单层hidden/state/routes与原C逐位一致。

严格CPU数值复测仍FAIL：最大hiddenrelativeL2约4.961%、state约2.721%，原state0.1%门槛未放宽，路由改变与原C相同。不能把scheduleexact误认为模型精度通过。

关键证据：
- **`evidence/gdn_stage_acceptance_v3.json`**（功能/速度/精度分开的总报告）
- `evidence/gdn_stage_compact_seq32_v3.json`
- `evidence/gdn_stage_execution_v3.json`
- `evidence/gdn_stage_real16_exact_v3.json`
- `evidence/gdn_stage_cpu_accuracy_v3.json`（FAIL）
- `evidence/gdn_stage_host_regression_v3/SUMMARY.json`
- `runs/gdn_original_matched_long_v3/run.json`
- `runs/gdn_stage_compact_long_v3/run.json`


## 文件与内存

Compiler `script/only_hbm/qwen36_gdn_stage_batch.py`输出output_gdn_fast的6个真实子图：decay/read/delta/outer/update/conv_silu。复用 `compile_graph`，增加可选init_addr参数，仅本路径显式指定dynamic-weight区；A默认生成不变。仍adr→infer_type→backend.build→get_source，不引入新模型IR/手写CSR。

Demo新 `generated_gdn_fast/`、`runtime/gdn_stage.py`、`gdn_stage_io.inc`；C原文件仅提取可替换recurrent/conv_silu入口。原c-full/c-hybrid默认入口保持，numpy仍全局默认。

每port：
- EW临时decay0x0e600000/128KiB，outer0x0e620000/128KiB。
- prediction/delta/y分别0x0e640000/0x0e641000/0x0e642000，均1KiB。
- control0x0e800000..0x0e844000。
- 旧C numeric0x0e4、conv0x0e5、MoE0x0e9..0x0ed、dynamicweight0x0ef、persistentstate0x0f000000..0x0fa50000各自分离。
- generated内部runtime0x0e000000复用须同步完成、只用于当前图临时生命周期。

专家cache仍86上限（默认24）、shared常驻、decayLFU不变。权重/资产未转换或裁维。

部署需保留本地generated_gdn_fast/及新runtime源码，目标机器tools/build.py重建；不依赖Compiler、参考包、旧项目或原模型目录。

## 用户验证

Demo根目录，输出新目录：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend c-full-stage --moe-backend batch --moe-prefill-groups \
 --expert-slots 86 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
 --max-new-tokens 32 --output runs/my_gdn_stage
```

同条件原C对照只改 `--gdn-backend c-full`。A对照改numpy，不能将A性能算在C名下。

```bash
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_gdn_stage.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_stages.py --full --tokens 32 --output evidence/my_gdn_stages.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_gdn_stage_layer.py --tokens 16 --output evidence/my_gdn_stage_layer.json
```

CPU严格数值检查 `compare_c1_layer.py --gdn-backend c-full-stage --tokens 16`仍使用hidden5%/state0.1%原门槛，预计原C精度问题仍FAIL；不因为排程提速而忽略。

尚未实现：参考chunkprefillNeumann并行化、完全无host重排/非线性边界、rank1outer无需逐head转换的安全低START实现。不能声称已经完整移植Qwen3.5性能链。
