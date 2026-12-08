<!-- Created by hanjunyi -->
# MTP接受率差异分析与后续优化线索

日期：2026-12-08。状态：**分析记录，尚未据此修复MTP接受率/性能，不自动提交**。本文件供后续从GDN优化任务切回MTP时直接接续。

## 用户问题

Python/vLLM执行MTP量化时接受率超过80%；当前独立FPGA Demo默认2草稿在介绍prompt上只有约43%。需要解释差异并后续优化。

## 确认结论

接受率公式不是主要差异。Python量化脚本和本地vLLM源码均使用 `accepted / drafted`，不含bonus token：

- `/home/metachip/junyi/Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:855`
- `/home/metachip/junyi/vllm/vllm/v1/spec_decode/metrics.py:123`

### 1. 测量条件不可直接比较

Python验证脚本 `quantize_mtp_vllm_native.py`：

- 校准阶段 `MTP_CALIB_NUM_SPEC_TOKENS=8`（`:176`、`:1620`）。
- 验证阶段默认 `VERIFY_TOKENS=1024`、`VERIFY_PROMPTS=4`（`:181-182`）。
- prompt来自多模态图片集，问题为“图片里面有什么？”（`:773-819`），而Demo当前是纯文本聊天，vision未实现。
- `SamplingParams(temperature=0.0)`，greedy（`:983`）。
- 默认verify modes包含 `fp16-nomtp,fp16-mtp,quant-nomtp,quant-mtp`（`:1543-1545`）；另外定义 `quant-main-fp16-mtp`（`:890-900`）。
- 若用户所见>80%属于 `fp16-mtp` 或 `quant-main-fp16-mtp`，则不是“量化主模型＋量化MTP”全量化路径。
- 本地未找到 `_bench_*.json` 或接受率原始日志。需要用户提供 >80% 那一行的 mode、`num_spec_tokens`、`draft_tokens`、`accepted`，才能精确复现。

Demo当前43%：

- 一个纯文本19-token prompt，27生成token后EOS，2草稿，共28个草稿样本、12个接受。
- 相同权重在其他prompt/步数并非固定43%：1步天空prompt 7/7；3步 9/14；8步介绍prompt 7/15。
- 因此43%是小样本文本分布结果，不代表MTP权重固有接受率。

### 2. MTP公式/hidden/position尚未发现系统性错位

本地vLLM源码核对：

- `qwen3_5_mtp.py:145-163`：`pre_fc_norm_embedding(embedding(next_token))` 与 `pre_fc_norm_hidden(target_hidden)` concat → FC → full-attention/MoE → `mtp.norm` → 共享LM head。
- `qwen3_next.py:775`：主模型target hidden为final norm之后。当前Demo `runtime/mtp.py:39` 使用同一顺序；main final norm后再由MTP `pre_fc_norm_hidden`归一是上游行为，不是误加norm。
- `multi_module_mtp/speculator.py:575-600`：target input ids左移一位，positions复制原target位置，hidden使用对应target位置输出。当前Demo `runtime/speculative.py:27-29` 使用 hidden_i 配 token_(i+1)、位置i，递归草稿位置递增，与greedy路径一致。
- `speculator.py:420-423` 的 `sample_src_positions = positions + 1` 是采样key；送入MTP模型的positions来自 `input_buffers.positions`（`:311-314`），不是该值。Python验证是temperature0，不改变greedy argmax。
- `Qwen3_5MoeMTP` 为 `Qwen3_5MTP` 子类（`qwen3_5_mtp.py:309`），仍未发现额外反馈hidden tuple；`speculator.py:333-339` 的tuple分支是对其他MTP模型的通用兼容。

### 3. Python伪量化浮点路径与FPGA实际INT4路径不同

Python MTP量化脚本的GPTQ返回**反量化后的浮点权重**：

- `quantize_mtp_vllm_native.py:518-539` 返回 `shim.weight.data`。
- `quantize_mtp_vllm_native.py:713-759` 将 `.pt` 权重 `copy_` 回vLLM普通Linear，仍由FP/BF16 GEMM执行，不是打包INT4硬件MVM。

当前FPGA Demo使用 `assets/mtp` 中的 signed INT4整数＋FP16 group scale，并执行硬件MVM。二者数值实现不同。

已完成的相同主模型hidden/token/history、同一FPGA LM head隔离对拍（见 `evidence/mtp_acceptance_same_input_probe_v1.json`）：

- CPU FP32反量化MTP vs FPGA INT4 MTP，normalized hidden相对L2约5.8%～6.8%。
- 5个样本中前4个草稿ID一致；第5个CPU草稿给出target token，FPGA草稿给出不同ID。
- 说明FPGA MTP算术会改变Top1，足以拉低接受率；不能把Python伪量化vLLM的hidden直接视为FPGA应得结果。

## 未完成的隔离实验

新增诊断工具 `tools/compare_mtp_draft_numeric.py`：同一FPGA主模型、同一硬件LM head、同一prompt/target hidden、同一MTP q/scales，只切换MTP草稿矩阵计算：

- `fpga`：当前NPU INT4路径；
- `cpu`：本地CPULinear FP32反量化路径，argmax仍委托FPGA主模型。

预期判别：

- 若CPU草稿接受率明显升到接近Python水平：主要差距来自FPGA INT4/FP16数值路径，后续应优化MTP投影量化/缩放/累加或校准；
- 若仍约43%：主要差距来自prompt/输出长度/统计分布，应先用相同多模态长文本条件复现。

工具已写入工程，但当时Bash执行器多次临时超时，**未成功运行，不能引用其结果**。手动复测命令（输出目录必须不存在）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_mtp_draft_numeric.py \
  --tokens 12 --steps 2 --output evidence/mtp_numeric_isolation_v1.json
```

## 后续MTP优化优先级

1. 取得用户Python >80%原始日志，明确mode、draft步数、prompt类型、drafted/accepted计数。
2. 跑上述CPU/FPGA数值隔离实验，定量拆分“统计条件差异”与“硬件算术差异”。
3. 若定位FPGA算术：
   - 检查MTP FC/attention/MoE的INT4 scale、act-order还原及FP16输入范围；
   - 对MTP单独做更细group或保留FP16关键层（需重新打包资产、重新计算HBM预算）；
   - 用同一hidden/token的逐层输出对拍CPU反量化路径，不直接改接受率阈值。
4. 若定位统计条件：
   - 用相同长生成/多prompt/多步草稿测，至少数百draft样本；
   - 固定 `num_spec_tokens=2` 或按用户日志设置，区分校准8步与验证2步。
5. 后续任何优化都必须保持：草稿经主模型校验、拒绝后GDN/KV回退、EOS/预算边界、默认`--no-mtp`可关闭、原C/A精度门槛不放宽。

## 当前交接

用户已指示优先处理工程5 `vhk158_text24_release_20261208/` 的GDN优化对齐到当前Qwen3.6-35B-A3B FPGA Demo。本文件保留为后续切回MTP优化时的起点。当前分析未提交git；新增诊断工具未运行；旧工程/Quant/本地vLLM源码均只读。
