<!-- Created by hanjunyi -->
# 第二十次：缓存策略 A/B 与 per-layer 槽池（新增未提交）

按上一轮结论继续优化：先零改动测策略/horizon 与 miss 的相关性，再实现并验证"全局槽池/热点层配额"。**两条候选都验证为无实质收益**；池化能力保留为默认关闭的可选开关（同板 IDs/text 一致）。不改默认路径、不降精度门槛、不 commit/push。

## 1. 策略/horizon 零改动 A/B

新工具 `tools/compare_cache_policy.py` 用同一条 2.019 基线命令跑 6 臂（decay_lfu h16/h8/h32、lru、lfu、window_lfu h16），`/tmp/cache_policy_ab_v1/SUMMARY.json`：

| 臂 | expert_misses | decode TPS | prefill TPS | IDs/text |
|---|---|---|---|---|
| decay_lfu h16（默认） | 3449 | 1.907 | 1.666 | 基准 |
| lru | 3445 | 1.996 | 1.667 | 一致 |
| lfu | 3449 | 1.912 | 1.668 | 一致 |
| window_lfu h16 | 3446 | 1.903 | 1.664 | 一致 |
| decay_lfu h8 | 3448 | 1.999 | 1.708 | 一致 |
| decay_lfu h32 | 3449 | 2.003 | 1.723 | 一致 |

**miss 数几乎不变（3445~3449）**，6 臂 IDs/text 全部一致；decode 1.902~2.003 的差异来自页缓存/负载波动，不是策略收益。结论：86 槽/层下命中率由请求分布决定，策略调参不是提速方向。

层间 miss 分布（`expert_cache.json` events，40 层）：min 59 / max 172 / mean 86.2，最高层 `evictions=86`（槽位全换过）。热点差异约 3 倍，是评估槽池的依据。

## 2. per-layer 槽池（已实现，默认关闭）

- `runtime/expert_policy.py`：`slots` 支持标量或 40 项 per-layer plan；`self.slots_by_layer` 决定每层 tags 长度，`self.slots` 作为 bypass/staging 编号基准。
- `runtime/expert_cache.py`：`pool=` 参数、`cumulative` 前缀和、`address()` 用前缀和定位槽内地址、staging 用 `staging_slot` 编号；校验 `sum(slots_by_layer) <= layers*slots`（同一 HBM 预算）。
- `runtime/linear.py`/`tools/generate.py`：`--expert-cache-pool <plan.json>` 可选开关（默认 None），`hbm_layout.expert_pool_plan` 与 `run.json.optimization.expert_cache_pool` 记账。
- `tools/build_expert_pool_plan.py`：从若干 `expert_cache.json` 的平均 per-layer miss 按比例分配总槽预算（clamp 8..128/层，归一化到 40×86=3440），输出 schema `q36-expert-pool-v1`；`evidence/expert_pool_plan_v1.json` 为 43~128 槽/层、总 3440。
- `tools/compare_expert_pool.py` 同板 A/B；`tests/test_expert_pool_wave20.py` 校验 uniform 默认不变、池地址不重叠、plan schema。

**A/B 结果**（`/tmp/expert_pool_ab_v1/SUMMARY.json`，IDs/text 一致、PASS）：

| 项 | uniform | pool | 变化 |
|---|---|---|---|
| expert_misses | 3449 | 3447 | -2 |
| upload_bytes | 5,871,763,456 | 5,870,059,520 | -0.03% |
| evictions | 285 | 351 | +66 |
| decode TPS | 1.924 | 1.999 | 波动范围 |
| prefill TPS | 1.682 | 1.689 | 波动范围 |
| dma_s | 18.794 | 18.485 | 波动范围 |

即使给热点层加到 128 槽，miss 仍几乎不变：miss 主要由 token 序列引入的新专家决定，而总槽数 3440 已是 HBM 预算上限（8GiB 窗口下 `max_slots=86`/层）。池化不构成实质优化，保留为 RESEARCH_ONLY 可选能力、不设默认。

## 3. 结论与下一步

- 第十九次分解出的 `expert_upload` 8.001s / 42.1% DMA（3449 miss × 1.67MB）在"减少 miss"这条路上已到物理上限：策略调参无效、总槽预算不能加、按层重分配也无效。
- 剩余可行方向（按代价）：
  1. **改 Compiler 侧生成图 stride 后重新评估小 DMA 合批**（第十九次失败根因是 host 地址重排与图 stride 假设冲突），属独立改动；
  2. **资产格式层**：只缓存 gate/up、down 按需或压缩 INT4 记录以减少每次上传字节，需重新打包 `assets/experts_packed/` 并改 `ExpertStore`/`ExpertCache` 几何，属部署数据迁移；
  3. **上传与计算重叠**：`store_read_s` 仅 0.549s，可隐藏空间小，性价比低。
- 也可以按当前 2.019 TPS 收口：该 bitstream/8GiB 窗口下，专家流式加载是结构成本。

## 4. 回归与约束

`/tmp/vkn_wave20/SUMMARY.json` 全套回归 `CHECKS_PASSED_FOR_REQUESTED_SCOPE`（新契约、新 `expert_pool_ab` 板级步骤、原全部主机/板级步骤与 2prompt 对话）。`tests/test_expert_pool_wave20.py` 曾因示例 plan 总和写错失败一次，已修正并重跑 PASS；uniform 默认路径在所有板级步骤中行为不变。

验收命令（默认路径，速度复核）：

```bash
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --no-mtp --backend fpga --moe-backend batch --moe-prefill-groups --expert-slots 86 \
  --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_wave20
python3 -I tools/compare_cache_policy.py --output evidence/my_policy_ab
python3 -I tools/compare_expert_pool.py --plan evidence/expert_pool_plan_v1.json --output evidence/my_pool_ab
```

旧工程/远端只读，不导入 AUX/ELF/PDI，不改 bitstream/驱动/系统配置，共享锁有限等待、不 kill 他人进程；不 commit/push。
