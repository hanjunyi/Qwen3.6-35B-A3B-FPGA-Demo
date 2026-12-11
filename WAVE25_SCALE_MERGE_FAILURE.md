<!-- Created by hanjunyi -->
# 第二十五次：把 scale EW 合进 up_bn gain（7→6 steps）尝试与否决

目标：第22次 decode 专家链的代价是每 item 7 个 CSR step（启动数 36→72/层）。尝试去掉独立的 `elementwise mul(binary scale)` step，把 `2^8` 缩放合并进 `up_bn` gain（`2^8 / input_factor`，2 的幂 FP16 精确），使 `elementwise_step_5` 直接输出 `product*2^8` 作为 down MVM 输入，down_bn gain 仍 `2^-8` 还原。

## 实现与逐项证据（已回退）

- Compiler 6-step `q36_moe_resident.h`（7 常量 + 3 scratch），Demo 桥 `MOE_RES_PARAMS=10`、`PLANE_BYTES=384`、每 item 两张独立 64B BN 平面（gate_bn=1/factor、up_bn=2^8/factor）+ down_bn 256B；数值上与原 7-step 链等价（2 的幂精确）。
- 同板微测（`tools/compare_moe_resident.py`）：单层输出 rel L2 0.006~0.0115（与原链一致），**launches_chain 72→63**（-12.5%）；整网 A/B PASS，IDs/text 逐位一致。
- 三轮配对（`--no-moe-resident-chain` vs 默认链）：off 1.923/2.017/2.010（均值1.983），on 2.038/1.948/1.959（均值1.982）→ **整网速度均值持平**，且 `dma_bytes` 略增（up_bn 独立平面）；相比之下 7-step 链历史三轮均值 +0.054 TPS。

结论：启动数下降不转化为整网收益，与第十波"MVM CSR 合写无提速"、第十九波"guard 去掉后每 MVM 约51us 主要来自设备执行/done 轮询的结论一致 —— 当前 bitstream 下瓶颈不在 host 启动次数，而在设备执行/专家数据搬运。6-step 改动已完整回退到已验证的 7-step 链（HEAD 版本），本文件只保留失败证据；不放宽门槛、不改默认、不 commit/push。

## 附：小批 prefill 融合链尝试（同样否决）

思路：第23次 prefill 扩展否决是因为 count 可到128（896 starts/批）；若只让 `count<=9` 的小批 prefill 走 7-step 融合链（≤63 starts），可能有利且不会启动暴增。改 `MoeResident.apply` 的 prefill 门槛后做三轮配对（`--no-moe-resident-prefill` vs `--moe-resident-prefill`）：

| 轮 | base decode / prefill | small decode / prefill | dma_calls |
|---|---|---|---|
| 1 | 1.948 / 1.697 | 2.045 / 1.715 | 631833 → 631769 |
| 2 | 2.045 / 1.752 | 1.955 / 1.692 | 同 |
| 3 | 2.036 / 1.724 | 2.045 / 1.751 | 同 |

decode 均值 2.010→2.015、prefill 1.724→1.719，DMA 只少 64 次；但**三轮 IDs/text 全部分叉**（ACT 表近似在 prefill 路径改变 greedy 决策）。小批限制已回退，`--moe-resident-prefill` 语义恢复为 HEAD 版本（默认关、宽批诊断），代码与用户已提交版本逐位一致。

## 当前结论

第22次 7-step decode 专家链仍是实测最优配置（IDs/text 一致、三轮均值约 +0.054 TPS、dma_calls -4.3%）。本轮两个方向（每 item 少一个 EW step、prefill 小批融合）都未带来可推广的提速；结合第十波（CSR 合写无收益）、第十九波（guard 去掉后每 MVM 约51us 主要是设备执行/done 轮询）、第二十波（槽池/策略调参无效）、第二十三波（宽批 prefill 更慢）、第二十四波（#5 链验收不通过），**在当前 bitstream / 8GiB 窗口 / 16.89GiB 权重与现有 backend.build 主线约束下，host 侧搬运与启动次数的优化已到极限**。再提速需要改变硬件执行粒度或数据格式（见下），不是继续挪 host 边界能拿到的。

下一阶段候选（需用户授权/外部配合）：
1. 工程6 RTL：一次 start 多 step、FP20 中间结果直传下一层（减少启动与 FP16 边界）；
2. 资产格式压缩 / 专家 pack 重打包（减少约 5.5GB/请求的专家上传，属部署数据迁移）；
3. #3 LN→投影融合（约 2% DMA，改动可控但预期收益低于测量波动）；
4. #5 需 VCS/RTL 级跨图 stride 对拍后才可能收敛。
