<!-- Created by hanjunyi -->
# 第二十六次：C++ FP32 GDN 设为默认 + 内核 scratch 复用（提速 +4.1%）

约束：只改 `Qwen3.6-35B-A3B-Compiler` 与 `Qwen3.6-35B-A3B-FPGA-Demo`；其它工程只读，不改 bitstream/驱动/系统配置，不 commit/push。

## 1. 背景与方向选择

第25次结论：host 侧"少搬运/少启动"已到当前 bitstream 极限，再提速需要 RTL/资产格式大改（本次权限不含其它工程，故不碰）。转向**仍在本工程内**的 CPU 侧热点：方案 A 的 GDN 是 CPU FP32，`model_stats.cpu_math_s`≈2.4s / 24.6s wall（约 10%）。`--gdn-backend cpp` 是同样 FP32 数学的 C++ 内核（`runtime/cpu_kernels.cpp`），历史记录"微测较快，整网未证明显著提速"；本轮用三轮同板配对确认其整网收益并推广，同时优化内核本身。

**不改变数值边界**：仍是 FP32 GDN，不把 GDN 上设备（C-family 后端历史 CPU 严格精度门 FAIL、hidden≈4.96%/state≈2.72%），不放宽任何门槛。

## 2. 代码改动（两个工程内）

- `runtime/cpu_kernels.cpp`：`gdn_step` 每步都 `std::vector<float> mixed(8192),q(2048),k(2048)` 三次堆分配（30 层 × 每 token）；改为 `GDNState` 持有 `mixed,q,k` 并每步复用（三者每步被完整覆写，勿需清零；`q36_cpu_gdn_reset` 不必清理 scratch）。`-O3 -ffp-contract=off` 编译 flags 不变。
- `tools/generate.py`：`--gdn-backend` 默认 `numpy` → **`cpp`**；`--gdn-backend numpy` 保留为回退；`run.json.gdn_backend`/`optimization` 记账不变。
- 部署需带 `runtime/cpu_kernels.cpp` 并在目标机 `tools/build.py` 重建 `build/cpu_kernels.so`（此前已在部署清单内）。

## 3. 同板三轮配对证据（`runs/wave26_pair_*`）

| 轮 | cpp decode / prefill / cpu_math_s | numpy decode / prefill / cpu_math_s | IDs/text |
|---|---|---|---|
| 1 | 2.030 / 1.737 / 1.630 | 2.037 / 1.704 / 2.363 | 逐位一致 |
| 2 | 2.124 / 1.802 / 1.575 | 1.950 / 1.701 / 2.453 | 逐位一致 |
| 3 | 2.041 / 1.777 / 1.618 | 1.964 / 1.699 / 2.436 | 逐位一致 |

均值：decode **1.984 → 2.065 TPS（+4.1%）**、prefill 1.701→1.772（+4.2%）、`cpu_math_s` **2.417→1.608（-33%）**。三轮 IDs/text 逐位一致（23 IDs/EOS），符合已验证方案 A 的输出。

MTP 默认开启的 smoke（`--backend fpga --moe-backend batch --moe-prefill-groups --expert-slots 85`，`runs/wave26_mtp_smoke`）：正常运行，接受率 100%（4/4 草稿，短样本），说明 cpp GDN 与 MTP/回退路径兼容。

契约 `tests/test_gdn_cpp_default_wave26.py`（CLI 默认、scratch 复用、三轮输出/耗时断言）；全套回归见回答中的 SUMMARY。

## 4. 验收命令

```bash
# 默认即 cpp GDN + 7-step decode 专家链（用户 2.019 基线命令形态）
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --no-mtp --backend fpga --moe-backend batch --moe-prefill-groups \
  --expert-slots 86 --fpga-wait-seconds 120 \
  --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_check
# 回退对照：加 --gdn-backend numpy（换输出目录）
python3 -I tests/test_gdn_cpp_default_wave26.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/verify_gdn_kn.py --output evidence/my_wave26
```

## 5. 剩余方向（仍需权限/外部配合）

- 工程6 RTL 一次 start 多 step / FP20 直传；资产格式压缩（约 5.5GB/请求专家上传）——均涉及只读工程或部署数据迁移，本轮未做。
- #3 LN→投影融合（约 2% DMA，预期收益低于测量波动）；#5 需 VCS 级跨图 stride 对拍。
