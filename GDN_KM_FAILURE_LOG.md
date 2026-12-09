<!-- Created by hanjunyi -->
# 多head prediction/query试验：未通过，不推广

日期：2026-12-08。状态：**失败实验保留**，`--gdn-backend c-k-multihead`不是可用后端，不得作为验收或性能结果。默认`numpy`、MTP、`c-full-stage`、`c-k-narrow`均不受影响。代码未提交/推送。

## 目标

进一步减少`c-k-narrow`每层196次recurrent START。当前96次来自32head的prediction/outer/query逐head `vcache2hbm + mvm_f16xf16`。本地dlavm的`mvm_f16xf16`有`heads=[Feature_Head,Weight_Head]`属性；设想把prediction/query改为一次32head F2W＋32head MVM图，减少F2W启动。

## 编译分析

- `qwen36_gdn_km_stage.py`生成`q36_km_read`多head dynamic MVM图：vector `[32,1,128]`、state `[32,128,128]`、`vcache2hbm(cache_size=128)`、`heads=[32,1]`。
- 生成头实际是F2W一次 `R145`＋MVM循环`for h=0..31`内各一次`R34`，即33次START/图。prediction和query各调用一次，理论把两组逐head的128次START降到66次；outer保持逐head64次，因此整层约从196降到134（同板实测全层START从268降到206，含该层其它图，趋势一致）。
- 多head outer图会变成32heads×4个W切片=128次MVM START，比逐head outer更差，因此明确不移植。
- `heads=[32,1]`与`[32,32]`在当前type relation下生成完全相同的CSR，因为dynamic weight的`vcache2hbm`输出strides覆盖了MVM heads推断；不能靠换这个属性修正布局。

## 板级结果

- 主机/干净Compiler重建：`evidence/gdn_km_f2w_host_v2/SUMMARY.json` PASS；`tests/test_gdn_km_standalone.py` PASS。
- 同板`tools/compare_gdn_km.py --tokens 8 --witness`：`evidence/gdn_km_board_witness_v1.json` **FAIL**。8步hidden/state均不逐位一致；staged全层START268，multihead206，MVM计数相同。无死锁，100us guard不变，witness零失败，说明问题不是控制padding。
- 为隔离原因，生成两张纯F2W图：`q36_kmf_unsplit`（一次32head F2W，`R140=32`、`R143=2052`）与`q36_kmf_split`（32次单head F2W，`R140=1`、`R143=260`，已有历史板级安全绕过）。同输入state、同输出区的字节对拍：`evidence/gdn_km_f2w_v1.json` **FAIL**：`bytes_equal=false`，不同字节1,010,500，第一处差异offset1024，最大字节差255。1024正好等于`WT_HEAD_STRIDE`，说明一次32head F2W从第2个head起写入的dynamic-weight layout与后续MVM期待不一致。
- 这与旧源码里已记录的多head F2W拍首索引/布局bug一致；`in_head_pack=1`也有历史死锁记录，不能强行启用。

## 结论与处理

- 当前32port FPGA/现有dlavm lowering下，简单一次32head F2W不能保留数值等价；START下降没有意义。
- `c-k-multihead`保留为明确research-only、不可验收的实验入口，CLI要求`--no-mtp`、FPGA native I/O，并打印实验警告；不要把它设为默认，不要用于ID/性能验收。
- 已验证的`c-k-narrow`仍是最高性能的正确路径：会话级冷padding、连续非K control、可选witness，长生成ID/EOS与c-full-stage一致，decode约0.611TPS。
- 后续若要继续减少START，需要重新设计state/dynamic-weight持久布局，或让decay/state EW直接写出MVM期待的weight layout并逐层重新验证；不能用本日志中的一次F2W图直接推广。

## 不变约束

旧四工程、工程5及远端服务器代码未修改；没有重烧bitstream、改系统配置、kill他人进程或绕过FPGA锁。所有新增文件头注明Created by hanjunyi；本轮不commit/push。
