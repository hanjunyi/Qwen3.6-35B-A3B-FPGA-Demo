<!-- Created by hanjunyi -->
# 方案C完整功能开发与验收日志（未提交）

更新：2026-12-07。

## 结论先行

**方案C完整GDN算术路径已实现并完成端到端运行；但真实输入严格精度和相对A的提速准入未通过。** 交付为可选实验后端 `--gdn-backend c-full`，不替代默认A，不宣称生产精度/性能验收通过。

用户已验证并提交的A基线：Demo `b3af1bf2`、Compiler `e94715b`。本轮新源码、头、文档均未commit/push。四个旧工程保持只读；不重烧bitstream、不改系统配置、不终止其他使用者。板卡占用时仅有限等待。

## 后端与准确范围

| `--gdn-backend` | GDN算术执行 | 状态 | 角色 |
|---|---|---|---|
| `numpy` | CPU NumPy | CPU FP32 | 默认已验证A |
| `cpp` | CPU C++，不是纯C++整网 | CPU FP32 | 语言实现对照 |
| `c1` | CPU递推，设备输出norm/SiLU/mul，CPUepsilon修正 | CPU FP32 | 早期实验 |
| `c1-fused` | C1门控和outprojection设备融合 | CPU FP32 | 早期padding布局实验 |
| `c-hybrid` | NPU conv4、完整state递推；CPU精确非线性/norm | HBM FP16双buffer | 数值定位对照 |
| **`c-full`** | **NPU conv、SiLU、L2Norm、beta/decay、state递推、gatednorm** | **HBM FP16双buffer** | **完整C算术实验** |

Full attention层、模型普通norm和MoE host控制仍沿用方案A。这里的“完整C”指GDN attention算术，不是整个模型所有操作都NPU，也不是CPU不参与。

`c-full` CPU承担：张量打包/解包、padding、head对应、广播、常量epsilon通道、精确幂次范围调整、驱动调度。某些子图输出仍跨PCIe返回host再打包给下一图。因此**不称为全设备常驻、无host中间边界的单一融合内核**。Full-C没有CPU数值回退来隐藏不支持的算子。

## 完整C算子链

1. 大投影QKV/Z/a/b沿用dlavm NPU图。
2. 四抽头因果depthwise卷积在NPU EW乘加；三个raw-history帧在HBM ring中持久维护。
3. SiLU在图中用 `x * ACT_sigmoid(x)` 实现，零输入保持零，避免旧直接SiLU分段表在零附近的非零bias。
4. Q/K使用NPU RMSNorm约化到L2：逻辑维128，物理行512，gain=1/sqrt128；额外常量通道放sqrt(epsilon)。
5. NPU sigmoid生成beta，softplus/add/mul/exp生成alpha。训练后 `-exp(A_log)` 是一次性预计算常量，不是运行期CPU gate替代。
6. C++一次批量上传32head控制记录，再在C++中调度真实设备recurrence图；不再逐head调用Python DMA。
7. 每head recurrence是**一个dlavm图**：decay → feature-to-weight转换 → k读取 → delta → outer → state update → q读取；中间结果和state不读CPU。
8. 更新后的state写另一bank，读取结果按32head一次/port批量返回。仅诊断state属性读回完整state，推理不用。
9. NPU RMSNorm、SiLU(z)、multiply生成4096维context，再沿用A的outprojection。

所有图走本地 `adr → transform.infer_type → backend.build → get_source`，无新RTL、无自建LayerGraph，无手写替代CSR。

## 文件与编译

Compiler：

```bash
python3 script/only_hbm/qwen36_gdn_scheme_c.py
```

产物 `output_c/`：
- `q36_c_conv4.h`
- `q36_c_activate.h`
- `q36_c_l2norm.h`
- `q36_c_gates.h`
- `q36_c_recurrence.h`
- `q36_c_gated_norm.h`
- `bindings_c.h`、`manifest_c.json`、各图prototxt。

清单包括header SHA256、真实backend分配的inputs/constants/outputs和state区域合同。`compiler/export_demo.py`将C头复制进Demo `generated_c/`，C1头也可一同导出。

Demo构建/运行只用本地 `generated/`、`generated_opt/`、`generated_c/`、`generated_c1/` 和assets，不读Compiler或旧工程。新机器 `tools/build.py`重新构建本地HAL与CPU库。迁移检查通过，未做另一服务器真实FPGA兼容性测试。

## 状态/空间/范围

- Routed/shared专家预算与A兼容，`c-full/c-hybrid`仍支持当前86slot/层。
- State：每port `0x0f000000 .. 0x0fa50000`，40层预留，每层stride `0x42000`，两bank各32head×4096B，history在层末独立区。
- 三个history帧为卷积前raw投影，不是SiLU输出；ring按token推进，prefill/decode连续。
- 控制记录：每head8320B/port，32head一次上传到 `0x0e800000`；native recurrence先后复用scratch，不并发执行。
- 中间graph scratch `0x0ee00000`，dynamic-weight转换区 `0x0ef00000`，独立于state和expertcache。
- State存 `1024*S`，V/delta同尺度；qread输入放大16，输出除回。仅幂次尺度变换，不改模型实数方程；FP16舍入仍存在。
- Norm每行选择有界2的幂，目标最大值约4~8；epsilon通道随行缩放，避免CPU计算norm修正。
- FP16输入NaN/Inf或scaled-V超过65504时明确报错；alpha/beta范围检查。**未实现自适应state重新缩放，未证明所有内部MAC和长上下文永不溢出。**
- 重复live decoder占用同一层设备state会拒绝，必须close旧实例；reset和error后状态合同有单元测试。失败后不允许继续沿用部分更新的C session。

## 激活近似及失败记录

ACT引擎使用16段slope/bias和15个递增边界，最后一个region为哨兵。未读取完整RTL实现，本次格式依据旧数据转换/参数表及实际硬件probe验证，不能声称做过完整RTL审计。

最终表在 `runtime/c_activations.py`：sigmoid/softplus/exp边界由离散minimax搜索选定，系数为解析secant，最终转换FP16。CPU密集采样绝对误差门槛分别0.005/0.01/0.01通过；硬件FP16运算仍需sequence对拍。

保留的失败：
- 旧SiLU LUT零附近bias对tiny conv输出引入较大误差，早期fullCrelativeL2>1；未掩盖。
- 归一化按512补零简单gain补偿不保持epsilon；早期C1tiny误差约41%。
- 最初LN参数按BN roundrobin错误布局，cos约0.72；已改连续8gain/port。
- 1024无界放大norm输入会使FP16平方溢出；已改每row有界幂次缩放和常量epsilon通道。
- softplus least-squares/对称sigmoid候选在真实输入state更差；失败证据保留，未择优后删除历史。

## 验证结果：分开看功能、数值、速度

### 通过

- Clean-copy Compiler C图重建与C++头syntax检查；仅本工程源。
- Demo独立迁移重建、CPU单层、原A/MoE单元回归。
- Full-C同FPGA grouped/serial四层prefill hidden/state逐位一致；后续decode逐位一致；reset后重新推进正常。
- C状态所有权、FP16输入范围、epsilon通道代数、layout非别名和header指纹检查。
- 最终minimax表32步合成投影sequence：最大输出relativeL2 **2.804%**，最大state **2.040%**，通过该工具固定3%门槛。
- 40层真实聊天：指定max64，最终表生成31token后EOS，完整文本通顺，运行中无NaN/Inf或设备错误。

### 未通过/不能升级默认

- 最终表16个真实teacher-forced token单GDN+MoE：hidden最大 **4.961%**；state最大 **2.721%**；top8ID有变化。原严格state门槛0.1%未通过；工具返回FAIL。没有为全C改阈值。
- 原A相对CPU四层约13%误差仍未解决。
- A同prompt生成27token；最终C生成31token，文本不同，**不是逐token一致**。旧表曾同A27ID一致，但不能用旧表结果冒充最终表。
- 最终带运行安全检查的C复测：Decode **0.312TPS**、prefill **0.302TPS**。A对照Decode **0.655TPS**、prefill **0.606TPS**。前一版同表C曾测0.306/0.297TPS，两次最终C的31个生成ID相同。C功能完成但速度目标未通过，不能作为提速升级。
- >128真实token、多prompt、长上下文/质量评测仍未覆盖。设置max64因EOS实际只生成31，不称“64个生成token已测”。

最终C文本：
> 你好！我是通义千问，由阿里云通义实验室独立研发的大语言模型，致力于成为你得力的思考伙伴和智能助手。

A文本：
> 你好！我是通义千问，由阿里云通义实验室独立研发的大语言模型，致力于成为你值得信赖的智能助手。

关键证据：
- `evidence/c_full_minimax_sequence32_v1.json`
- `evidence/c_full_minimax_layer16_v1.json`（FAIL）
- `evidence/c_full_execution_final_v1.json`
- `runs/c_full_minimax_long_v1/run.json`
- `runs/c_full_final_guarded_long_v1/run.json`（最终源码复测）
- `runs/a_compare_c_generate64_v1/run.json`
- `evidence/full_c_final_host_regression_v1/SUMMARY.json`
- **`evidence/c_full_final_report_v1.json`**（最终功能/数值/速度/未覆盖范围总报告）

## C++对照及C1历史

- CPU GDN C++16stepstate/output/reset对拍通过；100step CPU14微测0.375ms/层/token，NumPy0.774ms。整网收益很小：cpp短聊天0.644TPS，A默认回归0.665TPS，不能说整份换C++已提速。
- C1输出门控短聊天0.616TPS；C1-fused0.639TPS，padding out权重使cache最大79；32tokenhidden误差4.85%、12次routeID变化。不推荐默认。
- C-hybrid的NPUconv/state、精确CPU小算子短聊天0.333TPS，作为数值定位对照。

## 一次性用户验证命令

不需要再编译Compiler（Demo已经带本地头），在Demo根目录：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/build.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --backend fpga --gdn-backend c-full --expert-slots 86 --cache-policy decay_lfu \
  --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_full_c
```

对照A：移除 `--gdn-backend c-full` 或用 `--gdn-backend numpy`，换新output目录。CPU/FPGA语义和已知近似差异请按上面数值结果判断，不以文本通顺单独验收。

一键完整验证（每项日志和结果分开，不改阈值；当前严格真实输入项预期FAIL，脚本最终会返回非零）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/verify_full_c.py --output runs/my_full_c_verification
```

只做主机/迁移回归、不使用板卡：加 `--skip-board`。脚本发现FPGA忙会停止后续板测，不杀进程、不无限重试。

更多检查：

```bash
python3 -I tests/test_c_full_contract.py
python3 -I tests/test_c_validation.py
python3 -I tests/test_c_state_reset.py
OPENBLAS_NUM_THREADS=1 python3 -I tools/test_c_state.py --full --tokens 32 --output evidence/my_c_sequence.json
OPENBLAS_NUM_THREADS=1 python3 -I tools/verify_c_execution.py --output evidence/my_c_execution.json
OPENBLAS_NUM_THREADS=1 python3 -I tools/compare_c1_layer.py --gdn-backend c-full --tokens 16 --output evidence/my_c_real_layer.json
```

最后一个检查目前预期FAIL，应保留，而不是降低门槛。等待用户完整验证；所有新改动不提交、不推送。
