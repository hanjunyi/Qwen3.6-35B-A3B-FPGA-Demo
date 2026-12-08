<!-- Created by hanjunyi -->
# MTP量化预测头与校验逻辑接入（未提交）

日期：2026-12-08。用户提供只读MTP量化目录及两份Compiler参考文件。本轮仅两新工程修改；不commit/push、不修改Quant/旧工程/原模型。用户未跟踪 `qwen3-8b.py`、`server_last_token_2048_qwen3_8b-mtp.h` 保持原样。

## 使用

- **MTP默认开启**，`--mtp-steps 2`默认每轮最多2个草稿token。
- `--mtp-steps N`支持1..8，最后预算不足/EOS会减少草稿，不超context。
- **`--no-mtp`完全关闭**，保持普通greedy路径，不读MTP资产、不预留其HBM。
- `--mtp-verify serial`默认：主模型逐token原数学/硬件argmax校验，发现首拒绝立即停止，不将拒绝后缀写进targetstate。
- `--mtp-verify batch`实验：保留全部主模型candidatehidden，多行共享LMhead校验；拒绝后精确snapshot恢复并重放接受输入。多行计算可能改变FP16舍入，不默认，非广泛等价保证。
- 首版支持FPGA nativeI/O；CPU/Python-I/O/完整logits诊断请显式 `--no-mtp`。已验证组合限定numpy/cpp/c-full-stage，其余GDN组合明确拒绝并提示--no-mtp，不静默回退别的后端。近似fused-experts/deviceMoE与MTP组合尚未验证也明确拒绝；主模型MoE使用serial/batch。

Demo根目录：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
 --backend fpga --gdn-backend numpy --moe-backend batch --moe-prefill-groups \
 --expert-slots 85 --mtp-steps 2 --fpga-wait-seconds 120 \
 --prompt '你好，请用一句话介绍自己。' --max-new-tokens 32 --output runs/my_mtp
```

关闭：加 `--no-mtp`，换output新目录。无MTP时仍可设置86slot，MTP开启目前上限85（同样部署、非C1扩展权重）。超预算明确拒绝，**不会悄悄将86降成85**。

## 真正的MTP模型

MTP不是复用主模型冒充草稿，也不是仅一个linear：

1. sourcehidden为主模型最终norm后的2048维hidden。
2. `mtp.pre_fc_norm_embedding(next_token_embedding)`、`mtp.pre_fc_norm_hidden(sourcehidden)`；普通RMSNorm采用1+weight。
3. concat顺序embedding在前、hidden在后，FC `[2048,4096]`。
4. 一层fullattention：Q8192含gate、K/V512、O2048×4096，Q/K norm256、partialRoPE64、GQA16/2。
5. 一层MoE256专家top8、intermediate512、sharedexpert和scalar gate。
6. `mtp.norm`后共享主模型LMhead；**不重复施加main finalnorm**。
7. 递归后续草稿输入是本次MTP归一化hidden。

对应vLLM `qwen3_5_mtp.py`的forward，及v0.19 `eagle.py::set_inputs_first_pass`移位规则：主模型hidden(position i)与token(i+1)embedding配对，位置仍i。prompt全部hidden都保留，用实际prompt后继token预填MTPKV，最后一个prompt位置等待主模型firsttoken。拒绝后将draftKV恢复到轮初，使用确认主模型hidden/token重新同步，不保留错误drafthidden历史。

## 本地量化资产

一次性导入工具 `tools/prepare_mtp_assets.py`：显式 `--quant .../all_weights/mtp --model ...`，只读来源，输出不存在才写入。实际来源1556文件，int32逐元素[-7,7]整数＋group128FP16scales，约3.39GB；专家文件无`.weight`，shared/attention/fc有`.weight`，router特殊名字已处理。

量化目录没有norm，7个MTPnorm从原checkpoint的mtp.*小tensor导入并转FP16。所有778矩阵转换compact32portINT4布局，约448MB；另独立专家indexedpack约428MB。embedding/LMhead共用本Demo，不重复大词表资产。sourceSHA256/尺寸、packunpackfirst/mid/lastrow一致检查保留manifest。首次导入因专家filename误带`.weight`在任何输出创建前失败，修正后成功，未改源文件。

成品必须包含 `assets/mtp/manifest.json`、weights/norms/experts_packed；资产继续不入Git。运行无需Quant或原模型目录。缺MTP资产时在打开FPGA前报错并提示导入或 `--no-mtp`，不静默假开启。

## 独立HBM缓存与预算

- MTPfixedprojection/router/shared常驻，单层8 routed cache＋8独立staging，不复用主模型layer0缓存标签。
- 根据当前模型布局新增约1,507,328B/port（约46MiB/板），先纳入预算，再计算主模型slot最大值。
- 85slot测试：maincache结束0x0cca7000，MTP位于其后且结束低于0x0d000000。准确地址见run.json/hbm_layout；不碰BN/LUT/GDNstate/运算scratch。
- `ExpertCache/ExpertStore`泛化可配置layers/prefix，默认40layer完全不变。MTP一层indexed pack和policy独立，shared始终resident。
- 关闭MTP不加载新权重、不占用这个区域，原86slot预算保持。

## 多tokenLN/LMhead对接

参考用户去掉 `dlavm.gather(data)`思路：`Decoder.prefill(...,return_all=True)`保留每token最终hidden，不只返回最后一行。Compiler新 `qwen36_mtp_verify.py`生成1..9token的finalLN和全词表LMhead图，标准adr/infer_type/backend.build；输出本地generated_mtp，无第二套IR。

Native读取遵循 `[port,channel_block,token,16FP16lanes]`，逐port流式更新每行argmax，跳过vocabpadding，tie选最小ID。返回N个ID，**不把单个R40当多行结果**，也不向Python返回N×248320完整FP32矩阵。

1/2/3/9行LMheadArgmax与单行R40对拍通过，同deviceLN1/2/3/9行输出也与逐行deviceLNexact。默认主模型norm仍CPU原数学；batch校验不偷偷用不同deviceepsilon来替代原CPUfinalnorm。多行norm接口已实现/板测，生产默认校验不改变原finalnorm语义。

## Speculative校验与回退

- 每轮维护confirmedprefix、当前未消费的pendingtoken、草稿及主模型candidatehidden。
- serial：原主模型逐tokengreedy决策，一旦拒绝立即停止。此模式不需要targetsnapshot，错误suffix不会进入GDN/KV。
- batch：全部candidate同时保留hidden并多行head，一旦拒绝恢复轮初所有模型状态，重放已经接受的输入；耗时纳入decode。
- numpyGDN保存FP32state/history/position；nativecpp新增snapshot/restoreABI；FPGA保存原始FP16两bank及history整个layerregion、bank/ring/position，**不反量化重构**。
- attentionKV只回退有效长度，后缀在重新写入前不可见；下次decode验证与原greedyexact。
- expert缓存是权重缓存，可保留推测产生的warmcache，不当作模型state回退；事件标记mtp_verify，计时统计包含所有推测读取和重放。
- MTP草稿永不直接输出：仅接受与targetgreedy相同的最长前缀，拒绝时输出target替换token，全接受可以输出bonus；EOS/输出预算/context边界有单测。
- 计算或DMA异常会将speculative/draftsession标记failed，明确报错；不静默切换CPU/FPGA数学继续生成。关闭开关用于新会话重跑。

## 已验证与真实性能

- 7项toy接受/首拒绝/第二拒绝/EOS/预算/step界限检查通过。
- numpy/nativecpp state+history snapshot恢复逐位一致，attention长度回退后下一输出exact。
- 真实MTP（非toy草稿）serial/batch校验的8个原始token续写输出及生成结束时targetstate都与greedyexact，覆盖接受和拒绝。此测试使用原始ID不是聊天模板，不把其文本当质量验收。
- 真实四层强制错误草稿：numpy/cpp/c-full-stage均恢复到正确targetstate，nextdecodehiddenexact。包含主模型部分GDN、fullattn及MoE。
- 1/2/3/9行deviceLN和LMheadArgmax对拍通过。
- MTPCompiler干净目录重建18图/头编译、Demo独立迁移build、原主机回归通过。
- 首轮默认2draft短生成8ID与noMTP一致，有接受也有拒绝。
- 最终介绍prompt：关闭27token后EOS，MTP2steps也27token后EOS，**全部ID一致**。
- 天空prompt：1step及3steps各生成16token，均与ordinarygreedy前缀一致（未EOS，不宣称完整长回答质量）。
- cpp与c-full-stage搭配MTP4tokensmoke正常完成，主要大样本仍numpy；C原数值误差未因此修复。

| 配置 | DecodeTPS | 草稿接受 |
|---|---:|---:|
| 关闭MTP，85slots，同介绍prompt | 1.437 | N/A |
| 默认MTP2，serial校验，27token | 1.286 | 12/28≈42.9% |
| MTP1，天空16token | 1.241 | 7/7 |
| MTP3，天空16token | 1.199 | 9/14≈64.3% |

首轮serial错误后缀仍全部验证，约0.747TPS；改首拒绝earlystop后改善。初轮batch校验约0.736TPS，拒绝回退/小batch额外成本较大；保留实验，不推荐默认。**当前MTP功能完成但没有提速收益，不承诺接受率高就一定更快。** 当前主模型GDN和很多投影仍T1，serial校验计算量未减少，多行head仅减少部分启动；后续才是全模型短序列verification优化。

计时：setup包括MTPfixed/cache；MTPpromptKVsync单列；decode包括draft/verify/targetcheckpoint/rollback/replay/draftKVsync全部耗时，首head/输出reportIO排除；CLI3小数，JSON全精度。不能把草稿数量作为正式输出TPS。

## 验证入口

```bash
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_speculative.py
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_state_checkpoint.py
OPENBLAS_NUM_THREADS=1 python3 -I tests/test_mtp_contract.py
OPENBLAS_NUM_THREADS=1 python3 -I tools/test_mtp_head_rows.py --output evidence/my_mtp_head.json
OPENBLAS_NUM_THREADS=1 python3 -I tools/test_mtp_rollback.py --gdn-backend numpy --output evidence/my_mtp_rollback.json
```

总报告：**`evidence/mtp_acceptance_v3.json`**。证据：mtp_head_rows_v1、mtp_ln_head_rows_v2、mtp_rollback_numpy/cpp/device_v1、mtp_final_state_serial/batch_v3、mtp_final_host_regression_v3；runs/mtp_off_long_v2、mtp_on_long_v2、mtp_steps1_sky_v2、mtp_steps3_sky_v2、mtp_steps8_final_v3。step8真实10token续写前缀一致；关闭MTP86slot/单tokendecodeN/A也复测通过。现有GDN/MoE测试和verify_full_c生成子命令显式 `--no-mtp`，保持其测试含义。

MTP草稿本身尚未与vLLM同量化fixture逐数值对拍，本轮保证的是主模型校验后的输出/状态在测试范围内一致，不声称草稿质量或通用模型精度完全验收。

默认MTP开启是按本需求实现；目前速度较慢，实际使用可 `--no-mtp`关闭。所有新代码/头头部Created by hanjunyi，本轮不提交/push。MTP跨机器需要复制本地数据和generated_mtp并重新build；不保证任意FPGA bitstream兼容。
