<!-- Created by hanjunyi -->
# 第十九次：专家 I/O 分类计时与小 DMA 合批核验（新增未提交）

按用户批准的"先做分类计时，再据数据做小 DMA 合批"推进。结论：**第1项完成且给出关键分解；第2项经三次同板 A/B 验证为不可行，已完整撤回**。不改默认路径、不降精度门槛、不 commit/push。

## 1. 分类计时（已交付，零风险）

- `runtime/native_io.inc`：`Q36NativeIO` 增 `io_tag` 与四类计数（`other`/`feature_upload`/`result_read`/`scratch`），`Q36IOTag` RAII 在 `q36_upload_feature`/`q36_receive_feature` 上打标，`transfer`/`transfer_at` 按类别累计 calls/bytes/seconds；导出 `q36_io_breakdown`。
- `runtime/fpga.py`：`upload_aligned`（专家记录 H2C，Python 侧 `pwrite`）单独计 `expert_upload_s/calls/bytes`；`io_breakdown()` 合并五类并返回 `total_dma_seconds`。
- `tools/generate.py`：`run.json` 增加 `io_breakdown`。
- `tools/profile_expert_io.py`：对若干 `run.json` 输出每类 calls/bytes/seconds 与占 DMA/wall 百分比；`tests/test_expert_io_wave19.py` 契约。

**基线分解**（`runs/wave19_profile_v2`，用户 2.019 命令同条件；wall 24.663s，`dma_s` 19.004s）：

| 类别 | calls | 字节 | 秒 | 占 DMA |
|---|---|---|---|---|
| `expert_upload`（专家记录 H2C） | 32,384 | 5.872 GB | **8.001** | 42.1% |
| `feature_upload` | 235,136 | 0.034 GB | 3.674 | 19.3% |
| `result_read` | 252,312 | 0.052 GB | 3.648 | 19.2% |
| `other`（含 zero padding / clear） | 128,128 | 0.137 GB | 2.106 | 11.1% |

`expert_store_stats.read_s` 仅 **0.549s**（SSD preadv 等待），证实此前"流式加载瓶颈"的说法应修正为：**专家记录 H2C 大块 DMA（42%）+ 小 DMA 调用固定开销（约 50%）**，SSD 读已被页缓存/preadv 隐藏。`O_DIRECT`/`readahead` 类优化据此排除。

## 2. 小 DMA 合批（尝试后撤回）

实现过 `q36_upload_feature_multi`/`q36_receive_feature_multi`（同一 native 入口内多个输入/输出一次打包、每 port 一次大 transfer）与 `--expert-dma-coalesce` 开关，在 `q36_fa_io`/`q36_fa_slot_io` 上做三次同板 A/B（工具 `tools/compare_expert_dma_coalesce.py`，已随撤回删除）：

| 版本 | 结果 |
|---|---|
| v1 覆盖式合批（原 stride 0x1000 + 输出跨度 0x20000） | `result_read` 3.633→7.590s、`dma_bytes` 7.10→10.35GB、IDs/text 分叉，decode 1.907→1.766；FAIL |
| v2 紧凑输入 + 紧凑输出 | 前10个 ID 一致、第11个起分叉（23→33 token，文本完全不同），decode 1.905→2.076 但不可验收；FAIL |
| v3 仅紧凑输入、输出走原路径 | 同样 23→33 token 分叉，decode 1.916→2.063；FAIL |

根因：
- `q36_fa_full` 等生成图对 `hbm` 输入地址有隐含 stride/head 假设，紧凑排布让相邻输入的 head 数据重叠；
- 原 stride 0x1000 提供足够间隙，覆盖式合批会把间隙写零并放大约 26 倍上传字节，或把输出区跨度 0x20000 一并读回（`result_read` 翻倍）；
- 而高频的 `q36_graph_io` 是"1 输入 + 1 输出"的固有 32-port 结构，XDMA 单字符设备 `pwrite/pread` 无法把不同 port（间隔 1<<28）合成一次调用，改驱动/bitstream 不在允许范围。

`evidence`/`/tmp` 中的三次 A/B 摘要保留为失败证据；`runtime`、`tools/generate.py` 中的开关与 helper 全部撤回，`tests/test_expert_io_wave19.py` 有防回流契约。

## 3. 回归与当前默认

`/tmp/vkn_wave19/SUMMARY.json`：`CHECKS_PASSED_FOR_REQUESTED_SCOPE`（新契约、原全部主机/板级步骤、2prompt 对话）。撤回后本机默认命令不变，复测 decode **1.901/1.908 TPS**、prefill 1.668 TPS；`runs/wave19_profile_v2` 的 23 个 ID/text 与基线一致。

## 4. 下一步（基于分解数据的可行方向）

1. **降低 miss 数**最直接：`expert_misses=3449` 对应 5.872GB 上传与 8.001s DMA。先用现有 `--cache-policy`/`--cache-horizon` 做零改动 A/B；若层间热点明显，再评估"全局槽池/热点层配额"（改 `ExpertCache` 布局与 `hbm_layout`，大改）。
2. **改生成图 stride 后再评估合批**：要让输入地址紧凑而不重叠，需在 Compiler 侧改图的 stride 假设并重新生成头，属于另一个独立改动，不能用 host 地址重排绕过。
3. **`expert_upload` 与计算重叠**（双缓冲后台线程）：收益上限受 `read_s=0.549s` 限制，除非分类计时显示上传等待有可重叠空隙，性价比低。
4. 资产格式压缩/只缓存部分投影：需重新打包 `assets/experts_packed/`，属部署数据迁移。

验收命令（默认路径 + 分解报告）：

```bash
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --no-mtp --backend fpga --moe-backend batch --moe-prefill-groups --expert-slots 86 \
  --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_wave19
python3 -I tools/profile_expert_io.py --runs runs/my_wave19/run.json --output evidence/my_io_profile.json
```

旧工程/远端只读，不导入 AUX/ELF/PDI，不改 bitstream/驱动/系统配置，共享锁有限等待、不 kill 他人进程；不 commit/push。
