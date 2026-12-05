<!-- Created by hanjunyi -->
# 方案B为何更慢：计时分析与方案A优化顺序

记录日期：2026-12-05。此文为性能分析存档；不是方案B验收或性能承诺。

## 实测

同一19-token短聊天、8个生成token（7步feedback decode）：

| 指标 | A：scheme_a_after_b_v1 | B：scheme_b_chat_final_v1 |
|---|---:|---:|
| Prefill tokens/s | 0.411 | 0.138 |
| Decode tokens/s | 0.343 | 0.129 |
| Decode s/token | 2.915 | 7.734 |
| 请求DMA调用次数 | 3,106,272 | 8,699,456 |
| DMA封装累计时间/s | 59.350 | 164.109 |
| 普通MVM执行及等待/s | 3.359 | 3.360 |
| B额外状态graph调用 | — | 149,760 |

DMA计时包含拷贝和调用封装，不是纯PCIe带宽时间。B的cpu_math_s包含整个GDN方法中DMA/设备等待，与其他计时重叠，不能相加或解释为CPU数学本身慢。

## A已经存在的主要瓶颈

每次MVM：32port上传输入、32port输出清零、32port读回。组合投影省掉部分重复上传，仍约134,048次DMA/decoder+LM-head token。很多请求只32/64/128bytes，实测DMA封装平均约19微秒/次，粗估2.55秒/token，接近A实际2.915秒/token。

LM head分243片，每片重复输入上传/输出清零/全logits读回，约23,328次DMA/token。旧工程生成主要使用硬件argmax/R40，完整logits只在诊断时读。

当前A的CPU边界比旧工程多；gate/up读CPU做激活，再把product写HBM执行down，各expert结果又读CPU合并。多数时间是细碎边界，而非模型大矩阵。

## B额外增加

30GDN层*32head，逐head6graph/约10START，7次32port上传/读回。每token新增215,040次DMA和约9,600次启动；50微秒启动握手保护本身约0.48秒/token。

state不读回CPU仍不意味着通信少：alpha在CPU物化为128*128矩阵，key-column和feature布局padding，B每token额外约245MiB物理数据。

B把CPU便宜运算变成大量小设备操作，证明了NPU可以维持GDN状态，但未达到提速目标。FP16固定state缩放也需长序列验证。

## 专家SSD不是当前主瓶颈

A的7步decode专家加载合计约2.152秒（0.307秒/token），其中逻辑文件读取约0.119秒；Linux页缓存未分离。专家加载仍需优化，但不足以解释其余2秒多/token。

## 不能仅归因于模型变大

旧模型48层top8 intermediate768；新模型40层top8+shared intermediate512。仅专家大矩阵量新模型更小；GDN和词表另算。不能用35B>30B解释3tokens/s降到0.343。旧3tokens/s为用户基线，给定旧工程目录未找到对应计时报告，因此尚不能作严格同口径对比。

## 推荐优化顺序（先A，B归档）

1. 输出清零仅保留为debug选项，验证有效输出完整覆盖。
2. DMA循环/pack-unpack/边界流程下沉C++，保留Python外层控制；必须同时减少调用次数，不能只换语言。
3. LM head连续执行、输入只上传一次、硬件argmax，正常生成不读全logits；诊断仍支持full logits。
4. 专家gate/up->ACT/multiply->down->累加尽量设备侧串联；新512维布局和旧ACT/EW问题须单独对拍，未通过不启用。
5. 如以后研究B，统一多head布局/输入/读回、减少state格式转换和广播；否则继续CPU核心。

每项记录优化日志、数值准入和prefill/decode速度。不保证达到3tokens/s；必须实测。不提交新的A优化代码，由用户验证。

## 当前A专家缓存配置（回退B后）

默认每层24个完整routed专家槽，共40*24槽；另有全局8个staging。Shared expert/router/attention/完整LM-head常驻，永不参与routed淘汰。

参数：`--expert-slots N`、`--cache-policy lru|lfu|window_lfu|decay_lfu`、`--cache-horizon N`；默认decay_lfu/horizon16。

按当前resident_end、stride53248bytes/port、cache_limit0x0d000000：每层最多86槽，87槽超预算；不是模型256个expert全部驻留。后续布局变化要重新计算。
