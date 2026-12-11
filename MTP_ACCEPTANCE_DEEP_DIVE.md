<!-- Created by hanjunyi -->
# MTP 接受率低的完整技术分析：两边 MVM 实现差异、算子源码、实验证据与可行方案

日期：2026-12-11。范围：本工程 `Qwen3.6-35B-A3B-FPGA-Demo`、`Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py`（量化服务器脚本）、`HBM_Version_20250823/`（**已知工程6**，NPU 算子/RTL 设计）。三者均只读引用，未改动任何旧工程/Quant/工程6 代码；文档保存在本工程根目录，供详细研究。

## 0. 先读懂名词（面向不熟悉硬件的读者）

- **矩阵乘**：一个 token 的 hidden 向量 `x`（2048 个数）乘权重矩阵 `W`（例如 2048×8192）得到 8192 个数。CPU/GPU 上叫 GEMM，本项目 NPU 上叫 MVM（Matrix-Vector Multiply，一次只算一个向量）。
- **FP16**：半精度浮点，1 符号位 + 5 指数位 + **10 尾数位**，约等于 3 位十进制有效数字；相对量化步长约 0.1%（2^-10）。数值范围上限 65504，低于约 6e-8 会下溢为 0。
- **INT4**：4 位整数权重，本项目是 signed `[-7,7]`（导出成 int32 存盘，见 `runtime/assets.py::source`）。它本身不能表示小数，所以每个"权重块"（group=128 个输入通道）配一个 **FP16 group scale** `s`：真实权重 ≈ `q * s`。这就是 GPTQ 量化。
- **FP20**：NPU 内部自定义格式，1 + 6 指数 + **13 尾数**，约 4 位十进制有效数字，比 FP16 多 3 位尾数和 1 位指数。`rtl/07_FP/FP20_to_FP16.v` 负责把它转回 FP16。
- **MAC / adder tree / guard bits**：MAC = 乘加单元。一次 MVM 要把 2048 个乘积累加起来，硬件用 128 lane 的加法树（`MPMAC_Tin=128`）；加法树内部多留 **5 位 guard**（`FP_MAC_ADD_R_DW=5`、`FP16INT4_MAC_ADD_R_DW=5`），防止累加过程中小数被吃掉。guard 位宽决定了归约误差量级。
- **近似算术**：工程6 大量使用 `appx_*` 模块（如 `appx_FP16addFP16_out_FP16_comb`、`appx_FP20addFP20_out_FP20_comb`、`appx_extra3bit_*`），为省 DSP/时序用近似实现的浮点加乘，比 IEEE 精确舍入有额外误差。
- **BN（batch-norm 参数平面）**：本项目所有生成图在 MVM 后接一个"BN gain/bias"平面（`runtime/layout.py::identity_bn` 生成 gain=1.0、bias=0 的单位平面），用来承载缩放/路由权重；即使是单位 BN，硬件仍会执行一次 FP16 乘加（见 `BN_calculation.v`）。
- **HBM 行**：32 个 HBM 端口，每端口一行 32 字节 = 16 个 FP16 数。所有输入/输出特征、状态、KV cache 都以 FP16 行存放（`runtime/native_io.inc::q36_upload_feature`）。
- **投机解码接受率**：每轮提出最多 `steps=2` 个草稿 token，主模型 greedy 校验；`接受率 = accepted / drafted`（不含 bonus token），`平均接受长度 = 1 + steps*接受率`（服务器脚本 `read_spec_metrics` 与 `quantize_mtp_vllm_native.py:855-857`、本工程 `runtime/speculative.py::report` 同定义）。

**一句话**：两边用的是**同一套 GPTQ INT4 权重**，但"权重怎么变回数值、用什么精度累加、每层输出存成什么格式"完全不同；MTP 的量化是按其中一种数值路径校准的，换到另一种路径后输入分布偏了，草稿就不准。

## 1. 现象与全部实测数据

| 路径 | 权重 | 主模型执行 | MTP 层执行 | 接受率 | 逐位 | 平均接受长度 | 样本 |
|---|---|---|---|---|---|---|---|
| 服务器 `quant-mtp` | GPTQ INT4 (W4/W4) | 反量化成 FP 权重 → vLLM FP/BF16 GEMM | 同左 | **72.6%** | 82.8% / 62.4% | 2.45 | 1168 drafts, 2867 tokens, 多模态图片 prompt |
| 本工程 FPGA 默认 | 同一套 INT4 资产 | NPU 硬件 INT4 MVM | NPU 硬件 INT4 MVM | **39.8%** | 52.6% / 27.0% | 1.797 | 231 drafts, 5 纯文本 prompt |
| 本工程整链路 CPU 数值路径 | 同一套 INT4 资产 | CPU FP32 反量化 GEMM | CPU FP32 反量化 GEMM | **64.7%** | 77.8% / 50.0% | 2.294 | 17 drafts, 3 纯文本 prompt |
| 只把 MTP 层换 CPU、主模型仍 FPGA | 同一套 | NPU INT4 | CPU FP32 反量化 | **61.5%**（与 FPGA MTP 的 61.5% **完全相同**） | 76.9% / 46.2% | — | 26 drafts/臂 |
| 同 17 drafts 的早期隔离 | 同一套 | NPU INT4 | CPU vs FPGA 两种 | **35.3% / 35.3%** | — | — | 17 drafts |

证据文件：`evidence/mtp_numeric_paths_v1.json`（64.7%，`draft_tokens=17, accepted_tokens=11`，3 prompt 分别 4/6、3/6、4/5，`drafts_by_rank=[9,8]`、`accepted_by_rank=[7,4]`）、`evidence/mtp_acceptance_large_v1.json`（39.8%/231 drafts）、`evidence/mtp_cpu_mvm_large_v1.json`（61.5% 两臂相同）、`evidence/mtp_numeric_isolation_v1.json`（35.3% 两臂相同）、`evidence/hidden_distribution_v1.json`、`evidence/mtp_mvm_precision_v2.json`。

**64.7% 不是估算**：它是 `tools/compare_mtp_numeric_paths.py` 的实测计数 11/17；但样本只有 17 drafts，只作方向性证据，不与 1168 drafts 的 72.6% 等同。扩到 16 token 的复跑超时终止、无产出。

接受率统计口径（服务器）:

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:831-860**

```python
def read_spec_metrics():
    """读 vLLM 的 spec decode 计数器（drafts / draft_tokens / accepted）。

    前提：LLM(...) 必须传 disable_log_stats=False。
    否则 StatLoggerManager 根本不创建，Prometheus 计数器全是 0，
    接受率会一直读到 0 —— 这是这里最容易踩的坑。
    """
    from vllm.v1.metrics.reader import get_metrics_snapshot, Counter, Vector

    out = dict(drafts=0, draft_tokens=0, accepted=0, per_pos=None)
    for m in get_metrics_snapshot():
        if isinstance(m, Counter) and m.name.startswith("vllm:spec_decode"):
            if m.name.endswith("num_drafts"):
                out["drafts"] += m.value
            elif m.name.endswith("num_draft_tokens"):
                out["draft_tokens"] += m.value
            elif m.name.endswith("num_accepted_tokens"):
                out["accepted"] += m.value
        elif (isinstance(m, Vector)
              and m.name == "vllm:spec_decode_num_accepted_tokens_per_pos"):
            v = list(m.values)
            out["per_pos"] = (v if out["per_pos"] is None
                              else [a + b for a, b in zip(out["per_pos"], v)])

    out["accept_rate"] = (out["accepted"] / out["draft_tokens"] * 100
                          if out["draft_tokens"] else float("nan"))
    out["mean_len"] = (1 + out["accepted"] / out["drafts"]
                       if out["drafts"] else float("nan"))
    return out

```

接受率统计口径（本工程 `runtime/speculative.py::report`）：`acceptance_rate=accepted_tokens/draft_tokens`，`per_rank_acceptance` 由 `accepted_by_rank/drafts_by_rank` 得到，`mean_acceptance_length=1+steps*rate`（第21轮新增）。

## 2. 服务器 `quant-mtp` 的 MVM 到底怎么算

### 2.1 量化：GPTQ 产出 INT4 值与 group scale，但返回"反量化后的浮点权重"

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:518-539**

```python
def gptq_quantize_rows(W_rows, Xs, bits=4, groupsize=128):
    """对 W_rows ([out, in] 的一段行) 做 GPTQ。

    Xs: 该 Linear 的真实输入列表，每个 [T, in]。
    返回 (反量化后的权重, 每组一个 Quantizer 的列表)。
    """
    from gptq import GPTQ
    from quant import Quantizer

    shim = _LinearShim(W_rows)
    gptq = GPTQ(shim)
    gptq.quantizer = Quantizer()
    gptq.quantizer.configure(bits)

    for x in Xs:
        gptq.add_batch(x.to(shim.weight.device), x.to(shim.weight.device))

    log(f"\n  Quantizing out={W_rows.shape[0]} in={W_rows.shape[1]} "
        f"nsamples={gptq.nsamples} ...")
    gptq.fasterquant(blocksize=128, percdamp=.01, groupsize=groupsize,
                     actorder=True, static_groups=True)
    return shim.weight.data, gptq.groups
```

注意 `return shim.weight.data, gptq.groups`：`shim.weight` 是 GPTQ **原地修改过的浮点权重**（等于 `q*s` 反量化结果），不是 INT4 整数。后续 `save_mtp_quantized_weight` 存的是这个浮点 `.pt`，`inject_quantized_mtp_weights` 用 `copy_` 灌回 vLLM 普通 `Linear`，由 **FP/BF16 GEMM** 执行。

### 2.2 校准与验证都已注入"INT4 量化主模型权重"

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:575-592**

```python
def inject_quantized_main_weights(llm, main_quant_dir, model_name, shapes):
    """把已量化的主模型权重灌回 vLLM 主模型，让 main_hidden 来自量化后的模型。

    背景
    ----
    MTP 的输入是主模型最后一层 hidden_states。主模型一旦量化，
    hidden_states 的分布就变了；如果还拿量化前的分布去校准 MTP，
    结果会偏乐观，上板后 draft 命中率低于预期。

    为什么可以直接按行切片 copy_
    ----------------------------
    vLLM 内部排布和 HF 不同（q/k/v 融成 qkv_proj、gate/up 融成 gate_up_proj），
    但量化是 perchannel + group 128，即**逐输出行完全独立**。
    所以"量化融合矩阵再按行切开"与"q/k/v 分开量化再拼"逐位相同，
    不必走 vLLM 的 weight_loader，按行切片写回即可。
    """
    cands = find_main_model(llm)
    if not cands:
```

校准阶段（`MTP_CALIB_NUM_SPEC_TOKENS=8`，验证 `num_speculative_tokens=2`）：

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:1645-1661**

```python

    shapes = hf_shapes(args.model)
    targets = build_targets(predictor, shapes)
    moe_targets = get_moe_weight_targets(predictor, shapes)

    # 主模型已量化的话，先把量化权重灌进 vLLM 主模型，
    # 这样 MTP 校准看到的 hidden_states 跟上板后一致。
    main_quant_dir = args.load_main_quant
    if main_quant_dir:
        inject_quantized_main_weights(llm, main_quant_dir,
                                      os.path.basename(
                                          args.model.rstrip("/")),
                                      shapes)

    sampling_params = SamplingParams(temperature=0.0,
                                     max_tokens=N_NEW_TOKENS)

```

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:1680-1705**

```python
        log(f"\n[{gi+1}/{len(groups)}] {type(mod).__name__}  "
            f"weight={tuple(mod.weight.shape)}  -> "
            f"{[c[0].split('.')[-2] for c in chunks]}")

        sinks = [[] for _ in chunks]
        capture_inputs(llm, mod, calib_prompts, sampling_params, sinks)

        for (key, rng), Xs in zip(chunks, sinks):
            assert Xs, f"{key} 一次前向都没抓到，MTP 没被调用"
            # 均匀抽样，控制内存
            if len(Xs) > MAX_CAPTURES:
                step = len(Xs) / MAX_CAPTURES
                Xs = [Xs[int(i * step)] for i in range(MAX_CAPTURES)]

            rows_all = mod.weight.shape[0]
            r0, r1 = (rng if rng is not None else (0, rows_all))
            W_chunk = mod.weight.data[r0:r1]

            qw, groups_q = gptq_quantize_rows(W_chunk, Xs,
                                              bits=W_BITS,
                                              groupsize=GROUP_SIZE)

            # 写回：下一次 generate 就能看到这层的量化误差
            mod.weight.data[r0:r1] = qw.to(mod.weight.dtype)

            quantizers[key] = groups_q
```

验证阶段的 mode 定义与权重注入：

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:890-901**

```python
BENCH_MODES = {
    "fp16-nomtp": dict(mtp=False, main_quant=False, mtp_quant=False,
                       desc="原精度主模型，关 MTP"),
    "fp16-mtp": dict(mtp=True, main_quant=False, mtp_quant=False,
                     desc="原精度主模型 + 原精度 MTP"),
    "quant-nomtp": dict(mtp=False, main_quant=True, mtp_quant=False,
                        desc="量化主模型，关 MTP"),
    "quant-mtp": dict(mtp=True, main_quant=True, mtp_quant=True,
                      desc="量化主模型 + 量化 MTP"),
    "quant-main-fp16-mtp": dict(mtp=True, main_quant=True, mtp_quant=False,
                                desc="量化主模型 + 原精度 MTP（隔离 MTP 的损失）"),
}
```

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:950-975**

```python

    main_ok, mtp_ok = True, True

    # ---- 灌主模型量化权重
    if cfg["main_quant"]:
        log(f"\n  注入主模型量化权重 <- {args.main_quant}")
        main_ok = inject_quantized_main_weights(
            llm, args.main_quant, model_name, shapes)

    # ---- 灌 MTP 量化权重
    if cfg["mtp_quant"]:
        predictor = find_mtp_predictor(llm)
        if predictor is None:
            log("  [WARN] 这个 engine 里没有 MTP 预测头，跳过 MTP 权重注入")
            mtp_ok = False
        else:
            log(f"  注入 MTP 量化权重 <- {args.out}")
            mtp_ok = inject_quantized_mtp_weights(
                predictor, args.out, model_name, shapes)

    if cfg["main_quant"] and not main_ok:
        raise RuntimeError(
            "主模型量化权重没有成功注入，停止该验证 mode，避免使用未量化权重。")
    if cfg["mtp_quant"] and not mtp_ok:
        raise RuntimeError(
            "MTP 量化权重没有成功注入，停止该验证 mode，避免使用未量化权重。")
```

**代码 Qwen3.6-35B-A3B-Quant/quantize_mtp_vllm_native.py:983-993**

```python
    sp = SamplingParams(temperature=0.0,      # 贪婪：可复现、可逐 token 比对
                        max_tokens=args.verify_tokens,
                        ignore_eos=False)

    # 预热一次，把 lazy 初始化挡在计时之外；同时记下计数器基线
    llm.generate(prompts[:1], sp)
    base_spec = read_spec_metrics()

    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    wall = time.perf_counter() - t0
```

**结论（重要的措辞更正）**：服务器不是"原精度/伪量化权重"，也不是"没用量化主模型 hidden"。它把 GPTQ INT4 产物反量化成 FP 权重，用 vLLM FP/BF16 GEMM 计算主模型与 MTP；MTP 的 GPTQ 校准输入 `Xs` 就是这条 FP-GEMM 路径产生的 hidden（`capture_inputs` 抓取）。所以服务器**校准与验证的数值路径自洽** → 72.6%。

## 3. 本工程 NPU 侧 MVM 怎么算

### 3.1 Host 与 native 桥接层

推理时每层调用 `FPGALinear.__call__`；输入先做二进制幂缩放以适配 FP16 范围，MVM 结果再除回去：

**代码 Qwen3.6-35B-A3B-FPGA-Demo/runtime/linear.py:229-256**

```python
    def _weight(self,name,chin,chout,row_start=0,rows=None):
        if '.experts.' in name:
            pieces=name.split('.');layer=int(pieces[0][5:]);expert=int(pieces[3])
            if layer!=self.active_layer or expert not in self.active:raise RuntimeError('Expert not pinned/loaded')
            suffix=pieces[4];offset=self.cache.offsets[['gate_proj','up_proj','down_proj'].index(suffix)]
            return self.active[expert]+offset
        address=self.resident[name]
        if row_start:
            info=self.assets.manifest['weights'][name]
            record=info['bytes_per_port']//((chout+31)//32)
            address+=(row_start//32)*record
        return address
    def _bn(self,chout):
        if chout not in self.bn:
            address=0x0d100000+chout*4
            self.board.upload(identity_bn(chout),address);self.bn[chout]=address
        return self.bn[chout]
    @staticmethod
    def _scaled(x):
        x=np.asarray(x,dtype=np.float16).astype(np.float32);maximum=float(np.max(np.abs(x)))
        shift=0 if maximum==0 else int(np.clip(np.floor(np.log2(4./maximum)),-8,12))
        factor=float(2.**shift);return x*factor,factor
    def __call__(self,name,x,chin,chout,row_start=0,rows=None):
        rows=chout-row_start if rows is None else rows
        address=self._weight(name,chin,chout,row_start,rows);data,factor=self._scaled(x)
        result=self.board.mvm(data,chin,rows,address,bn_addr=self._bn(rows),load_bn=False)/factor
        self.stats['calls']+=1;return result.astype(np.float16).astype(np.float32)
    def group(self,graph,x,projections):
```

`FPGA.mvm` 选择生成的 backend.build 图并做一次 native I/O：

**代码 Qwen3.6-35B-A3B-FPGA-Demo/runtime/fpga.py:464-490**

```python
    def mvm(self, x, chin, chout, weight_addr, input_addr=0x0e000000,
            output_addr=0x0e100000, bn_addr=0x0e200000, bn_multiplier=1., load_bn=True):
        if self.poisoned:
            raise RuntimeError('FPGA session failed; do not continue after timeout')
        x = np.asarray(x).reshape(chin)
        if self.native_io:
            if load_bn:self.upload(identity_bn(chout,bn_multiplier),bn_addr)
            index,graph=self.graphs[f'qwen36_linear_{chin}_{chout}']
            return self._native_graph(index,x,[weight_addr,bn_addr],input_addr,[output_addr],[chout])[0]
        self.upload(pack_feature(x), input_addr)
        if load_bn:
            self.upload(identity_bn(chout, bn_multiplier), bn_addr)
        # Clear output to expose omitted writes, not stale previous results.
        bytes_out = ((chout + 511) // 512) * 32
        if self.debug_clear:self.upload(np.zeros((PORTS, bytes_out), dtype=np.uint8), output_addr)
        start = time.perf_counter()
        index, graph = self.graphs[f'qwen36_linear_{chin}_{chout}']
        parameters = (C.c_uint64 * 2)(weight_addr, bn_addr)
        outputs = (C.c_uint64 * 1)(output_addr)
        rc = self.lib.q36_graph(self.handle, index, parameters, input_addr, outputs)
        self.stats['mvm_s'] += time.perf_counter() - start
        if rc:
            self.poisoned = True
            raise RuntimeError(self.lib.q36_error().decode())
        self.stats['mvms'] += 1
        result = unpack_feature(self.read_ports(output_addr, bytes_out, '<f2'), chout)[0].astype(np.float32)
        if not np.isfinite(result).all():
```

native 桥把 FP32 输入转成 FP16 行写到 HBM，图执行完再读回 FP32（**所有特征边界都是 FP16**）：

**代码 Qwen3.6-35B-A3B-FPGA-Demo/runtime/native_io.inc:127-180**

```cpp
    return sign|uint16_t(q);
}
static float q36_float(uint16_t h) {
    uint32_t sign=uint32_t(h&0x8000)<<16,exp=(h>>10)&31,m=h&1023,u;
    if(!exp){
        if(!m)u=sign;
        else {int e=-14;while(!(m&1024)){m<<=1;--e;}u=sign|(uint32_t(e+127)<<23)|((m&1023)<<13);}
    }else if(exp==31)u=sign|0x7f800000|(m<<13);
    else u=sign|((exp+112)<<23)|(m<<13);
    float x;memcpy(&x,&u,4);return x;
}
extern "C" void q36_test_half_pack(const float* x,uint16_t* out,size_t n) {
    for(size_t i=0;i<n;++i)out[i]=q36_half(x[i]);
}
extern "C" void q36_test_half_unpack(const uint16_t* x,float* out,size_t n) {
    for(size_t i=0;i<n;++i)out[i]=q36_float(x[i]);
}
static void q36_upload_feature(Q36NativeIO& io,const float* x,int channels,uint64_t local) {
    Q36IOTag tag(io,Q36NativeIO::IO_FEATURE_UP);
    const size_t groups=(channels+511)/512,n=groups*32;
    int ports=32;
    if(io.zero_narrow_enabled){
        ports=q36_active_ports(channels);
        if(ports<32)q36_ensure_zero_padding(io,local,n,ports);
        io.zero_skipped_writes+=32-ports;
    }
    io.reserve(n);
    for(int port=0;port<ports;++port) {
        uint16_t* dst=reinterpret_cast<uint16_t*>(io.buffer+(local&4095));
        for(size_t g=0;g<groups;++g)for(int lane=0;lane<16;++lane) {
            size_t ch=g*512+port*16+lane;dst[g*16+lane]=ch<size_t(channels)?q36_half(x[ch]):0;
        }
        io.transfer(true,uint64_t(port)*(1ull<<28)+local,n);
    }
}
static void q36_receive_feature(Q36NativeIO& io,float* x,int channels,uint64_t local) {
    Q36IOTag tag(io,Q36NativeIO::IO_RESULT_READ);
    const size_t groups=(channels+511)/512,n=groups*32;
    int ports=io.zero_narrow_enabled?q36_active_ports(channels):32;
    io.zero_skipped_reads+=32-ports;
    for(int port=0;port<ports;++port) {
        io.transfer(false,uint64_t(port)*(1ull<<28)+local,n);
        const uint16_t* src=reinterpret_cast<uint16_t*>(io.buffer+(local&4095));
        for(size_t g=0;g<groups;++g)for(int lane=0;lane<16;++lane) {
            size_t ch=g*512+port*16+lane;if(ch<size_t(channels))x[ch]=q36_float(src[g*16+lane]);
        }
    }
}
static void q36_clear_feature(Q36NativeIO& io,int channels,uint64_t local) {
    const size_t n=((channels+511)/512)*32;io.reserve(n);memset(io.buffer+(local&4095),0,n);
    for(int port=0;port<32;++port)io.transfer(true,uint64_t(port)*(1ull<<28)+local,n);
}
extern "C" void* q36_io_open() {
    auto* io=new Q36NativeIO;
```

**代码 Qwen3.6-35B-A3B-FPGA-Demo/runtime/native_io.inc:221-240**

```cpp
extern "C" int q36_graph_io(HANDLE h,void* opaque,int graph,const uint64_t* parameters,
    const float* input,int chin,uint64_t input_address,const uint64_t* outputs,
    const int* channels,int count,float* result,int clear_output) {
    try {
        if(!h||!opaque||!parameters||!input||!outputs||!channels||!result||chin<=0||count<=0)
            throw std::runtime_error("invalid native graph I/O bindings");
        auto& io=*static_cast<Q36NativeIO*>(opaque);
        q36_upload_feature(io,input,chin,input_address);
        if(clear_output)for(int i=0;i<count;++i)q36_clear_feature(io,channels[i],outputs[i]);
        auto started=std::chrono::steady_clock::now();
        if(q36_run_backend_graph(h,graph,parameters,input_address,outputs))throw std::runtime_error("unknown native graph");
        io.exec_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        size_t offset=0;
        for(int i=0;i<count;++i){q36_receive_feature(io,result+offset,channels[i],outputs[i]);offset+=channels[i];}
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
```

权重打包格式（INT4 整数 + FP16 group scale → 32 port 平面）与 CPU 参考的反量化：

**代码 Qwen3.6-35B-A3B-FPGA-Demo/runtime/layout.py:36-60**

```python
def pack_weight(qweight, scales):
    """Per output row: [16 scales FP16, <=2048 signed INT4 inputs] per group.

    qweight is NOT GPTQ packed int32: it is one signed integer per weight.
    Output row r lives in port r%32, record r//32. Two's-complement low nibble
    is used (no +8 zero-point). FP16-export-underflowed zero scales contribute
    zero even when the exported integer is nonzero; preserve both source arrays.
    """
    q = np.asarray(qweight)
    s = np.asarray(scales, dtype='<f2')
    if q.ndim != 2 or s.shape != (q.shape[0], (q.shape[1] + 127) // 128):
        raise ValueError('Invalid weight or scale dimensions')
    if np.any(q < -7) or np.any(q > 7) or not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError('Invalid signed INT4 values or scales')
    if not np.issubdtype(q.dtype, np.integer):
        raise ValueError('Weights must be integers')
    chout, chin = q.shape
    pin = (chin + 127) // 128 * 128
    pout = (chout + 31) // 32 * 32
    qp = np.zeros((pout, pin), dtype=np.uint8)
    qp[:chout, :chin] = np.bitwise_and(q, 15).astype(np.uint8)
    sp = np.zeros((pout, (pin + 127) // 128), dtype='<f2')
    sp[:chout, :s.shape[1]] = s
    records = []
    for start in range(0, pin, 2048):
```

**代码 Qwen3.6-35B-A3B-FPGA-Demo/runtime/assets.py:41-51**

```python
    def dequant(self,name,chin,chout,row_start=0,rows=None,cache=True):
        rows=chout-row_start if rows is None else rows;key=(name,chin,chout,row_start,rows)
        if key in self.cpu_weights:
            self.cpu_weights.move_to_end(key);return self.cpu_weights[key]
        q,s=self.source(name,chin,chout,row_start,rows);out=q.astype(np.float32)
        for group in range(s.shape[1]):out[:,group*128:(group+1)*128]*=s[:,group:group+1].astype(np.float32)
        if cache and out.nbytes<=self.cpu_limit:
            while self.cpu_weights and self.cpu_bytes+out.nbytes>self.cpu_limit:
                _,old=self.cpu_weights.popitem(last=False);self.cpu_bytes-=old.nbytes
            self.cpu_weights[key]=out;self.cpu_bytes+=out.nbytes
        return out
```

**代码 Qwen3.6-35B-A3B-FPGA-Demo/runtime/linear.py:13-18**

```python
    def __call__(self,name,x,chin,chout,row_start=0,rows=None):
        x=np.asarray(x,dtype=np.float16).astype(np.float32)
        weight=self.assets.dequant(name,chin,chout,row_start,rows)
        tick=time.perf_counter();out=weight@x
        self.stats['math_s']+=time.perf_counter()-tick;self.stats['calls']+=1
        return out.astype(np.float16).astype(np.float32)
```

生成头里的 MVM CSR 例（`generated/qwen36_linear_2048_32.h`，配置寄存器与 start/done 轮询）：

**代码 Qwen3.6-35B-A3B-FPGA-Demo/generated/qwen36_linear_2048_32.h:44-62**

```cpp
      uint64_t wt_base_addr = (hbm0 + (1056 * ch));
      uint64_t feature_out_addr = ((runtime1 + (32 * w)) + (32 * ((ch * 32) / 512)));
      uint64_t BN_base_addr = (hbm1 + (32 * ((ch * 32) / 256)));
      CSB_Write(device, 2, 2048);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 0) ? 32 : 32));
      CSB_Write(device, 8, (ch * 32));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 8448);
      CSB_Write(device, 13, ((uint32_t)feature_out_addr));
      CSB_Write(device, 14, 0);
      CSB_Write(device, 15, 0);
      CSB_Write(device, 16, (((ch ? 1 : 0) * 2) + 4));
      CSB_Write(device, 17, 1);
```

### 3.2 工程6 RTL：MAC 与输出量化链

**MAC 模块接口**（`FP16_INT4orFP16_Tin_Div4_mac_top.v`）：`FP_mode_i=1` 时是 FP16×INT4；`wt_scale_i` FP16；输出 `out_o[19:0]` = **FP20**。

**代码 HBM_Version_20250823/rtl/07_FP/FP16_INT4orFP16_Tin_Div4_mac/FP16_INT4orFP16_Tin_Div4_mac_top.v:1-45**

```verilog
`include "TOP_defines.vh"
(*use_dsp="yes" *)
module FP16_INT4orFP16_Tin_Div4_mac_top(
    input                      clk        ,
    input                      rst_n      ,
   
    input                      FP_mode_i  ,  //1 means MPMAC_Tin FP16*INT4, 0 means MPMAC_Tin/4 FP16*FP16
    input [16*`MPMAC_Tin-1 : 0]a_i        ,  //when FP_mode_i is 0, a_i is consisted of high 48bits(not used) and a FP16
    input [4*`MPMAC_Tin-1  : 0]b_i        ,  //when FP_mode_i is 0, b_i is consisted of a FP16
    input                      vld_i      ,    
    input [16-1 : 0]           wt_scale_i ,

    output                     vld_o      ,
    output                     underflow_o,
    output                     overflow_o ,
    output [(20)-1 : 0]        out_o           
);
localparam FP16_MAN_DW = 10;
localparam FP16_EXP_DW = 5;
localparam FP16_BIAS   = {(FP16_EXP_DW-1){1'b1}};
localparam BF16_EXP_DW = 8;
localparam BF16_MAN_DW = 7;
localparam BF16_BIAS   = {(BF16_EXP_DW-1){1'b1}};

localparam EXP_DW = 5, INT_DW = 4;
localparam MULT_O_DW  = (FP16_MAN_DW+1)+INT_DW;
localparam ADD_R_DW   = `FP_MAC_ADD_R_DW;    
localparam TREE_O_DW  = MULT_O_DW + 1 + ADD_R_DW + `log2_MPMAC_Tin;

`ifdef FP_MAC_DLY_MORE_CLK
    localparam PIP2_DELAY = 2*`log2_MPMAC_Tin;
    localparam SCALE_DELAY = 1+4+PIP2_DELAY+1;
`else
    localparam PIP2_DELAY = 1;
    localparam SCALE_DELAY = 1+1+PIP2_DELAY;
`endif

localparam TOTAL_DELAY = `FP_MAC_TOTAL_DLY;

wire [FP16_EXP_DW*`MPMAC_Tin-1      : 0] a_exp;
wire [`MPMAC_Tin-1                  : 0] a_sign;
wire [(FP16_MAN_DW+1)*`MPMAC_Tin-1  : 0] a_man;
//wire [(FP16_EXP_DW+2)*`MPMAC_Tin-1  : 0] ab_exp;
wire [FP16_EXP_DW*`MPMAC_Tin-1      : 0] b_exp;
wire [`MPMAC_Tin-1                  : 0] b_sign;
```

另一路 MAC（`FPCINT_mac_top_dly22clk.v`）同为 FP16×INT4、FP20 输出，内部加法树带 guard：

**代码 HBM_Version_20250823/rtl/07_FP/FPCINT_mac_dly22clk/FPCINT_mac_top_dly22clk.v:1-32**

```verilog
`include "TOP_defines.vh"
(*use_dsp="yes" *)
module FPCINT_mac_top_dly22clk#(
    parameter EXP_DW = 5,
              MAN_DW = 10,
              INT_DW = 4
)(
    input                                     clk,
    input                                     rst_n,
   
    input [(1+EXP_DW+MAN_DW)*`FPCINT_Tin-1 : 0] a_i, //FP     
    input [INT_DW*`FPCINT_Tin-1 : 0]            b_i, //INT         
    input                                     vld_i,
    input [(1+EXP_DW+MAN_DW)-1 : 0]           wt_scale_i,
   
    output                                    vld_o,
    output                                    underflow_o,
    output                                    overflow_o,
    output [(1+6+13)-1 : 0]                   out_o           //FP20
);
localparam MULT_O_DW  = (MAN_DW+1+1+INT_DW);
localparam ADD_R_DW   = `FP16INT4_MAC_ADD_R_DW;        
localparam TREE_O_DW  = MULT_O_DW + ADD_R_DW + `log2_FPCINT_Tin;
localparam ADD_TREE_DELAY = 2*`log2_FPCINT_Tin;

localparam TOTAL_DELAY = 1+4+ADD_TREE_DELAY+1+2;
localparam DELAY       = 1+4+ADD_TREE_DELAY+1;

wire [EXP_DW*`FPCINT_Tin-1       : 0] a_exp;
wire [(MAN_DW+1+1)*`FPCINT_Tin-1 : 0] a_man;
wire [INT_DW*`FPCINT_Tin-1       : 0] b_man;

```

guard 位宽与输出字宽定义：

**代码 HBM_Version_20250823/rtl/00_TOP/TOP_defines.vh:205-222**

```verilog
`define Quant_Scale_Factor          (`MIN_CH_Quant_Block*`MAX_WT_DW/`WT_quant_scale_DW)
`define TOTAL_WT_SCALE_BITS         (`TOTAL_WT_BRAM_BITS/(`MIN_CH_Quant_Block*`MAX_WT_DW/`WT_quant_scale_DW))*`HBM_factor
`define s_WT_SCALE_BUF_WIDTH        (`WT_quant_scale_DW*((`base_Tin+`MIN_CH_Quant_Block-1)/`MIN_CH_Quant_Block))
`define WT_SCALE_BUF_WIDTH          (`s_WT_SCALE_BUF_WIDTH*`HBM_factor)
`define WT_SCALE_BUF_DEPTH          (`TOTAL_WT_SCALE_BITS/`WT_SCALE_BUF_WIDTH/`HBM_Port)
`define log2_WT_SCALE_BUF_DEPTH     ($clog2(`WT_SCALE_BUF_DEPTH))

///////////////////   Conv and Matmul delay  ////////////////////
`define MPMAC_Tin                   128
`define log2_MPMAC_Tin              ($clog2(`MPMAC_Tin))
`define FP_MAC_ADD_R_DW             5

`define denomal_input
`ifdef  FP_MAC_DLY_MORE_CLK
    `define FP_MAC_TOTAL_DLY        (1+4+2*`log2_MPMAC_Tin+1+2)
    `define FP_MAC_BUF_ADD_OUT      "1111111"
`else
    `define FP_MAC_TOTAL_DLY        (1+1+1+2)
```

**代码 HBM_Version_20250823/rtl/00_TOP/TOP_defines.vh:266-271**

```verilog
`endif

`define FP16INT4_MAC_BUF_ADD_OUT    "1111110"
`define FP16INT4_MAC_ADD_R_DW       5
`define CONV_OUT_DW                 20    //(`MAX_DAT_DW+`MAX_WT_DW) // for example: multiply=datawidth*2, 

```

**每层必经的 FP20→FP16 输出量化**（近似 FP20 加 + 转换 + 饱和）：

**代码 HBM_Version_20250823/rtl/02_Compute/CONV/MAC/Accumulation_Delay3clk.v:55-70**

```verilog

        always@(*)
            adder_in_0[j]=load_new_data?0:tp_memory[addr][(`CONV_OUT_DW)*j+:(`CONV_OUT_DW)];


        appx_FP20addFP20_out_FP20_comb u_add(.A(adder_in_0[j]),.B(adder_in_1[j]),.out(adder_out[j]));
        FP20_to_FP16_dly2clk u_FP20_to_FP16(clk,rst_n,adder_out[j],tp_out[j],overflow[j],underflow[j]);

        always @(posedge clk)
            if(dat_vld_i) tp_memory[addr][(`CONV_OUT_DW)*j+:(`CONV_OUT_DW)]<=adder_out[j];

        always @(posedge clk)
            Conv_out_dat[`MAX_BN_DW*j+:`MAX_BN_DW]<=(Conv_relu&(tp_out[j][`MAX_BN_DW-1]))?0:$signed(tp_out[j]);

    end
endgenerate
```

FP20→FP16 转换的饱和/下溢逻辑：

**代码 HBM_Version_20250823/rtl/07_FP/FP20_to_FP16.v:1-45**

```verilog
module FP20_to_FP16_comb (
    input clk,
    input rst_n,
    input [20-1:0] FP20_i,
    output reg[16-1:0] FP16_o,
    output reg overflow,
    output reg underflow
);
    
    parameter i_e_width = 6;
    parameter i_m_width = 13;
    parameter o_e_width = 5;
    parameter o_m_width = 10;

    reg [20-1:0] FP20_i_tmp;

    always @(*)
         FP20_i_tmp = FP20_i;
    
    wire            FP20_i_s = FP20_i_tmp[19];
    wire [i_e_width-1:0]    FP20_i_e = FP20_i_tmp[18-:6];
    wire [i_m_width-1:0]   FP20_i_f = FP20_i_tmp[12:0];

    reg FP16_o_s;
    reg [o_e_width-1:0] FP16_o_e;
    reg [o_m_width-1:0] FP16_o_m; 
    reg overflow_tmp;
    reg underflow_tmp;
    reg [3:0] r_cnt;
    reg C_tmp;
    reg [i_m_width:0] i_m_tmp0;//Used to store shifted data
    reg [i_m_width:0] i_m_tmp1;//Used to store shifted data
    
    always@(*) begin
        if(FP20_i_e<=16) begin//fp20<2^(-15)
            FP16_o_s = 0;
            FP16_o_e = 0;
            FP16_o_m = 0;
            overflow_tmp = 0;
            underflow_tmp = 1;            
        end
        else if(FP20_i_e>=47) begin//fp20>=2^16
            FP16_o_s = FP20_i_s;
            FP16_o_e = 5'b11110;
            FP16_o_m = 10'b1111_1111_11;
```

**BN 平面的近似 FP16 乘加**（即使 identity BN 也执行）：

**代码 HBM_Version_20250823/rtl/02_Compute/CONV/Activation/BN/BN_calculation.v:38-66**

```verilog
        always@(*)
        begin
            BN_wt_and_bias[i]=BN_parameters            [`MAX_BN_DW*2*i+:`MAX_BN_DW*2];
            BN_wt[i]         =BN_mode?BN_wt_and_bias[i][`MAX_BN_DW*2 -1:`MAX_BN_DW*1]:16'h3c00;
        end

        appx_FP16multFP16_out_FP16_comb u_mul
        (
            .A  (feature_d1[i]),
            .B  (BN_wt     [i]),
            .out(tp_feature_mul_BNwt[i])
        );
            
        always@(posedge clk)
        begin
            BN_bias         [i]<=BN_mode?BN_wt_and_bias[i][`MAX_BN_DW-1:`MAX_BN_DW*0]:0;
            feature_mul_BNwt[i]<=tp_feature_mul_BNwt[i];
        end
        
        appx_FP16addFP16_out_FP16_comb u_add
        (
            .A  (feature_mul_BNwt[i]),
            .B  (BN_bias  [i]),
            .out(tp_BN_out[i])
        );
                
        always@(posedge clk)
        begin
            dat_out[`MAX_BN_DW*i+:`MAX_BN_DW]<=(BN_relu&(tp_BN_out[i][`MAX_BN_DW-1]))?0:$signed(tp_BN_out[i]);
```

**LN 归约**同样有 FP20→FP16 与近似 FP20 加：

**代码 HBM_Version_20250823/rtl/03_Matrix/LN/S1/LN_mean_acc.v:63-108**

```verilog
genvar i;
generate
    for(i=0;i<NUM;i=i+1)
    begin:in
        FP20_to_FP16_comb u00_trans
        (
            .FP20_i(dat_i[IN_DW*i+:IN_DW]),
            .FP16_o(FP16_adder_in_0[i]   )
        );
        FP20_to_FP16_comb u01_trans
        (
            .FP20_i(add_out_d1[i]),
            .FP16_o(FP16_add_out_d1[i]   )
        );
        FP20_to_FP16_comb u02_trans
        (
            .FP20_i(tp_mean_out[i]),
            .FP16_o(FP16_mean_out[i]   )
        );        
        
        always@(*)
            adder_in_1[i]=dat_i[IN_DW*i+:IN_DW];
                
        always@(*)
            adder_in_0[i]=load_new_data?0:tp_memory[addr][IN_DW*i+:IN_DW];

        appx_FP20addFP20_out_FP20_comb u_add(.A(adder_in_0[i]),.B(adder_in_1[i]),.out(adder_out[i]));
        always @(posedge clk) add_out_d1[i]<=adder_out[i];

        always @(posedge clk)
            if(dat_vld_i) tp_memory[addr][IN_DW*i+:IN_DW]<=adder_out[i];

        appx_FP20multFP20_out_FP20_dly2clk u0_mul
        (
            .clk(clk                ),
            .A  (add_out_d1[i]      ),
            .B  (recip_CH_FP20[19:0]),
            .out(tp_mean_out[i]     )
        );
        
        FP20_to_FP16_dly2clk u1_trans
        (
            .clk   (clk                                    ),
            .rst_n (rst_n                                  ),
            .FP20_i(tp_mean_out[i]                         ),
            .FP16_o(dat_out[(`MAX_DAT_DW)*i+:(`MAX_DAT_DW)])
```

**Softmax 用 FP20 累加器**（说明 FP20 归约模块本身存在，可复用到 LN/MVM 输出链）：

**代码 HBM_Version_20250823/rtl/03_Matrix/Softmax/S2/Softmax_S2_TOP.v:48-70**

```verilog

//wire [`Softmax_DW-1:0] tp_sum_of_exp; 
//wire tp_sum_of_exp_vld;
//FP16_Tout_Acc u_FP16_Tout_Acc
//(
//    .clk   (clk                ),
//    .rst_n (rst_n              ),
//    .vld_i (exp_dat_in_vld     ),
//    .fp16_i(tp_exp_dat_in      ),
//    .fp20_o(tp_sum_of_exp      ),
//    .vld_o (tp_sum_of_exp_vld  )
//);

wire [`Softmax_DW-1:0] tp_sum_of_exp; 
wire tp_sum_of_exp_vld;
FP20_Tout_Acc#
(
    .EXP_DW(6 ),
    .MAN_DW(13)
)u_FP20_Tout_Acc
(
    .clk   (clk                ),
    .rst_n (rst_n              ),
```

工程6 还提供 `appx_FP32addFP32_out_FP32_dly2clk.v`、`appx_FP32multFP32_out_FP32_dly2clk.v`、`appx_extra3bit_*`（`rtl/07_FP/`），即"更精确/近似三档"的加乘实现可替换；ACT 用 16 段表（`rtl/03_Matrix/ACT/S1/ACT_cal.v`），本工程 `runtime/c_activations.py::table` 有 secant/chebyshev/optimal 三种诊断表。

### 3.3 数值链一句话总结

`FP32 hidden → 二进制幂缩放 → FP16 HBM 行 → FP16×INT4 MAC（5bit guard 加法树）→ FP20 输出 → 近似 FP20 累加 → FP20→FP16 饱和/舍入 → 近似 FP16 BN 乘加 → FP16 HBM 行 → 近似 FP16/FP20 的 LN/ACT/EW/残差 → 下一层`。每层都要过一次 FP16 边界，40 层叠加。

## 4. 两边 MVM 逐项差异（含代码位置）

| 环节 | 服务器 quant-mtp | 本工程 NPU | 后果 |
|---|---|---|---|
| 权重表示 | GPTQ INT4 `q`+FP16 `s`，**反量化成 FP 权重**灌 vLLM `Linear` | 同一 `q`/`s` 打包成 32-port 平面（`runtime/layout.py::pack_weight`） | 数值来源相同，载体不同 |
| 乘法 | FP16/BF16 GEMM（BLAS/CUDA 内核，FP32 或 FP16 累加由 vLLM 决定） | `FP16_INT4orFP16_Tin_Div4_mac_top.v` / `FPCINT_mac_top_dly22clk.v` 的 FP16×INT4 定点尾数乘 | 单层差异约 0.8~1.2% |
| 累加 | GEMM 内核 FP32/FP16 累加，无显式 guard 概念 | 128-lane 加法树 + **5 bit guard** → FP20 输出 | MAC 内部并不"低精度" |
| group scale | 已乘进反量化权重（浮点），GEMM 前完成 | `wt_scale_i` FP16 在 MAC 流水线里乘（有 SCALE_DELAY 延迟链） | 引入额外 FP16 乘近似 |
| 输出 | 浮点 tensor（FP16/BF16），后续算子同精度 | `FP20_to_FP16_dly2clk` → **FP16 HBM 行**，每层必经 | 每层一次舍入 + 饱和 |
| BN/scale 应用 | 无独立 BN 平面 | `BN_calculation.v` 近似 FP16 乘加（identity 也执行） | 每层再加一次近似算术 |
| 中间算子 | vLLM FP/BF16 内核（LN/ACT/EW/Softmax 精确得多） | `appx_*` 近似 FP16/FP20 加乘、16 段 ACT 表、FP16/FP20 归约 | 非线性算子也有偏差 |
| 状态/残差/KV | FP16/BF16 tensor | FP16 HBM 行（GDN state、KV cache、残差全 FP16） | 误差随层累积、影响路由 |
| MTP 校准输入 | 这条 FP-GEMM 路径的 hidden（`capture_inputs` → `Xs`） | 板端 hidden 与之 rel L2 **0.860** | MTP 权重适配的分布 ≠ 实际输入分布 |

## 5. 为什么"单层误差小"却让接受率腰斩

1. **单层 MVM 其实不差**：`tools/compare_mvm_precision.py`（真实 provider 路径 vs CPU FP32 反量化，同权重同输入）实测 `in_proj_qkv` rel L2 0.00774、`q_proj` 0.01185、`mlp.gate` 0.01056，cosine 均 >0.99993。与 5-bit guard + FP20 内部精度的设计相符。
2. **但每层有多次 FP16 舍入与近似加乘**：MVM 输出、BN、LN、ACT、EW、残差各一次；40 层 × 每层数十个 MVM/算子 → 误差不是简单相加，而是被后续的非线性（LN、ACT、softmax、MoE router top8）**放大并改变离散决策**（选到不同专家、不同 token）。历史 CPU-vs-FPGA 四层第二 token layer3 约 13% relative L2、且出现一个 route expert 不同（`MOE_OPTIMIZATIONS.md` 的 Still unresolved）；第十一波归因 "INT4/FP16 状态/NPU 归约"，ACT 表换成 chebyshev 降 RMS 41~52% 仍不能过 0.1% 门槛，证明 ACT 不是主因。
3. **整网分布偏移实测**：`tools/compare_hidden_distribution.py`（`evidence/hidden_distribution_v1.json`）同一 19-token prompt，板端 NPU hidden vs CPU FP32 反量化 GEMM hidden：`relative_l2=0.860, cosine=0.634`；最优全局 scale 0.628 后仍 0.774；per-channel 仿射 in-sample 0.590、cross-fit **0.697**（cosine 0.731）。说明这不是"整体放大/缩小"或"逐通道线性偏差"，而是结构性非线性差异。
4. **hidden 偏差如何变成接受率**：MTP 的 `mtp.fc` 输入是 `pre_fc_norm_hidden(target_hidden)` 与 `pre_fc_norm_embedding(embedding(next_token))` 的 concat（`runtime/mtp.py::_step`），权重按 FP-GEMM hidden 分布做 GPTQ 校准（actorder/group128）。输入分布偏了，MTP 输出的 normalized hidden 经共享 LM head 取 argmax 时，Top1 很容易落到另一个 token；第 1 位草稿接受率就从 82.8% 掉到 52.6%，第 2 位再受第 1 位递归影响掉到 27.0%。
5. **隔离实验自洽**：只把 MTP 层换成 CPU FP32 反量化（主模型仍 NPU）接受率不变（61.5%/61.5%，35.3%/35.3%），说明 MTP 层自身算术不是瓶颈；把**主模型一起**换成 FP-GEMM 数值路径才恢复到 64.7%，锁定了主模型数值通路是根因。

## 6. 已证伪/已排除清单（避免重复投入）

| 尝试 | 结果 | 证据/工具 |
|---|---|---|
| MTP 层 MVM 换 CPU | 接受率完全相同 61.5%，草稿慢 3 倍 | `tools/compare_mtp_cpu_mvm_large.py`、`evidence/mtp_cpu_mvm_large_v1.json` |
| 自适应草稿步数 | 接受率 54.5%→64.7% 仅因少提第2位草稿；decode 1.818→1.761 无提速 | `--mtp-adaptive-steps`，默认关闭 |
| `--mtp-verify batch` | checkpoint 修复后 IDs/text 一致，但 decode 0.930 TPS | `runtime/state_checkpoint.py` 的 `fa_device` 分支 |
| NPU vs CPU attention | device 54.5% / cpu 42.9%（单 prompt 小样本），切换不改善 | `runs/mtp_att_*` |
| 缓存策略/horizon、per-layer 槽池 | miss 3445~3449 不变、3440 槽为 HBM 预算上限 | `tools/compare_cache_policy.py`、`tools/compare_expert_pool.py` |
| 小 DMA 合批 | 生成图对 hbm 输入有隐含 stride 假设，三次同板 A/B 失败后撤回 | `WAVE19_EXPERT_IO.md` |
| ACT 表优化 | 第十一波：ACT RMS 降 41~52% 但 state 误差仍 0.0162 vs 0.001 门槛 | `GDN_REMAINING_ALIGNMENT_EVALUATION.md` 第十一波 |
| 本工程内加 hidden 补偿层 | 全局 scale/per-channel 仿射 cross-fit 仍 rel L2 0.697 | `tools/compare_hidden_distribution.py` |
| 改接受率公式/阈值 | 两边定义本来一致（accepted/drafted），改动属于造假 | 第1节与 `runtime/speculative.py::report` |

## 7. 解决方案与可行性分析

### 7A 工程6 RTL 侧：让 NPU 数值路径更接近 FP-GEMM（需硬件团队/重烧 bitstream）

| 改动点 | 具体位置 | 预期作用 | 代价/风险 | 可行性 |
|---|---|---|---|---|
| 放宽 MVM 输出 FP16 边界 | `Accumulation_Delay3clk.v:61` 的 `FP20_to_FP16_dly2clk`，让 FP20 输出直进下游 LN/EW/残差链 | 去掉每层一次 FP16 舍入+饱和，直接针对偏移主因，收益最大 | HBM 特征格式、全部 native bridge、BN/LN 接口按 FP16 设计（32B 行×16 lane），改动面最大；需重烧 bitstream 与全链路回归 | 中低（依赖硬件团队） |
| 近似加乘换 FP32 版本 | `appx_FP20addFP20_out_FP20_comb`、`appx_FP16multFP16_out_FP16_comb`、`appx_FP16addFP16_out_FP16_comb`（BN/ACT/EW/LN），工程6 已有 `appx_FP32*FP32_out_FP32_dly2clk.v` | 减少每层近似算术误差 | DSP 资源、22clk MAC 时序需评估；可能需降频或增加流水级 | 中 |
| 提高 guard 位数 | `TOP_defines.vh` `FP16INT4_MAC_ADD_R_DW=5`、`FP_MAC_ADD_R_DW=5` | 减小 128-lane 归约误差 | 加法树位宽增大，资源/时序线性增加；单层 MVM 只占约 1% 误差，单项收益有限 | 中（收益小） |
| BN identity 旁路 | `BN_calculation.v:38-66`，gain=0x3c00/bias=0 时直接透传 | 每层省两次近似 FP16 乘加 | 小改、低风险，适合首个试点 | 高（但单项收益有限） |
| LN 归约用 FP20 | `LN_mean_acc.v` 的 `FP16_Tout_Acc` → `FP20_Tout_Acc`（Softmax 已用） | 降低 LN 均值/方差归约误差 | 需重新综合并验证 LN 图 CSR | 中 |

**收益上限**：整链路 FP-GEMM 数值路径 64.7%（17 drafts）vs FPGA 39.8%（231 drafts），约 20+ 个百分点空间；但**没有 RTL/VCS 级逐层归因证明单项贡献**，不能直接承诺某个改动能提升多少。板级三段式回归可用：单层 `tools/compare_mvm_precision.py` → 整链路分布 `tools/compare_hidden_distribution.py` → 接受率 `tools/measure_mtp_acceptance.py`，不需要 VCS。

### 7B 量化侧：把 GPTQ 校准输入换成板端 hidden（不改 bitstream，**最现实**）

原理：不动 NPU 精度，让 MTP 权重**适配现有 NPU 数值路径**。GPTQ 校准的目标就是"给定输入 `Xs`，量化误差最小"；`Xs` 换成板端 hidden，产出的 `q`/`scales` 就会适配偏移后的分布。

本工程侧使能工具已完成：`tools/export_fpga_calib_hidden.py` 导出 `q36-board-calib-hidden-v1`（对齐 prompt/position 的 final-norm target hidden，FP16 `.npy` + JSON），实测 20×2048 FP16 全有限：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/export_fpga_calib_hidden.py \
  --tokens 8 --output evidence/my_board_hidden
```

量化侧需要的**最小改动**（Quant 工程，未授权）：让 `capture_inputs` 接受外部 hidden 文件替代 vLLM 抓取的 `Xs`（以及 MTP MoE 的 `capture_moe_expert_inputs`），保持 `gptq_quantize_rows(W_chunk, Xs, bits=4, groupsize=128, actorder=True)` 不变；产出新 `.qweight.bin`/`.scales.bin` 后本工程用 `tools/prepare_mtp_assets.py` 导入 `assets/mtp/` 即可，**不需要改 Demo 推理代码**。

难点与风险：
- **样本对齐**：服务器校准用多模态图片 prompt（`load_calib_prompts`），本工程 vision 未实现、是纯文本 chat；两边需使用相同 token ids，或让量化脚本接受"外部 hidden + 对应 token ids"的样本包。若分布覆盖不够，校准会过拟合到少数 prompt。
- **hidden 层级**：MTP 的 `mtp.fc` 输入是 `pre_fc_norm_hidden` 之后的 2048 向量；导出的是 `model.normalized_hidden`（主模型 final norm 后）的原始 hidden，喂给 `pre_fc_norm_hidden` 即与真实链路一致；MTP 内部各层/各专家的 capture inputs 也需相应替换，否则只修了 FC 一层。
- **可行性评级：高**（无需改 bitstream、无需改 Demo 推理代码，工作量集中在量化脚本输入接口与样本准备）；预期能显著缩小 39.8%→72.6% 的差距，但**没有实测前不承诺具体数值**。

### 7C 本工程内补偿层：已由数据排除

`evidence/hidden_distribution_v1.json` 显示偏移 rel L2 0.860/cosine 0.634，全局 scale 后 0.774、per-channel 仿射 cross-fit 0.697 —— 线性/仿射补偿不足以把板端 hidden 拉回 FP-GEMM 分布；且 40 层误差含路由/状态反馈的离散变化，不是连续可拟合映射。**不可行**。

### 7D 其它结构性方向（非 MTP 专项）

- 改 Compiler 生成图 stride 后重新评估小 DMA 合批（第19次失败根因是 host 地址重排与图 stride 假设冲突），属独立大改；
- 专家记录资产压缩/只缓存部分投影（需重新打包 `assets/experts_packed/`），影响 decode 主瓶颈 8.001s/42.1% DMA，但不直接改变 MTP 接受率。

## 8. 优先级结论与执行 checklist

1. **首选 7B**：量化侧开放外部 `Xs` 输入 → 本工程批量导出多 prompt 板端 hidden → 重新量化 MTP → `tools/prepare_mtp_assets.py` 导入 → `tools/measure_mtp_acceptance.py` 与 `--mtp-steps 2`/`--no-mtp` 同条件 A/B。
2. **并行/后备 7A**：若硬件团队可改工程6，先做 BN identity 旁路 + LN FP20 归约两个低风险试点，用三段式板级回归量化收益，再决定是否动 FP20→FP16 输出边界。
3. 不做 7C，不重复第6节已证伪项，不放宽任何接受率/精度阈值。

## 9. 复现命令（本工程根目录）

```bash
# 大样本接受率（FPGA 路径）
python3 -I tools/measure_mtp_acceptance.py --output evidence/my_acceptance.json
# 整链路 CPU FP-GEMM 数值路径（服务器数值路径）
python3 -I tools/compare_mtp_numeric_paths.py --tokens 8 --output evidence/my_numeric_paths.json
# 只换 MTP 层 MVM 的大样本隔离
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_mtp_cpu_mvm_large.py --output evidence/my_cpu_mvm.json
# 单层 MVM 精度（板级）
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/compare_mvm_precision.py --output evidence/my_mvm_precision.json
# 整链路 hidden 分布偏移（板级 + CPU）
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python3 -I tools/compare_hidden_distribution.py --output evidence/my_hidden_dist.json
# 导出板端校准 hidden
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/export_fpga_calib_hidden.py --tokens 8 --output evidence/my_board_hidden
# MTP 开启、2 草稿、85 槽（打印接受率）
QWEN3_LN_CPU_LAYERS=30 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --mtp-steps 2 --backend fpga --moe-backend batch --moe-prefill-groups \
  --expert-slots 85 --fpga-wait-seconds 120 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 64 --output runs/my_mtp
```

## 10. 约束声明

旧四工程、`Qwen3.6-35B-A3B-Quant`、`HBM_Version_20250823`（工程6）、`qwen3-8b.py`、远端服务器代码均**只读引用**，未修改；不导入冻结 AUX/ELF/PDI，不改 bitstream/驱动/系统配置；共享锁有限等待、不 kill 他人进程；文档头与新增文件注明 Created by hanjunyi；本分析不 commit/push。

## 11. 追加专题：30b「输出留在 HBM、下一算子直接读」与本工程「每图读回 CPU」的差异是否导致接受率低

用户观察：`MoE_Flow_Release/rw_cmd/qwen3-30b/` 生成头里大量 `mvm_f16xi4_step_*` 函数全是寄存器配置，输出地址写在 HBM/runtime，后续 `activate_step_*`、`elementwise_step_*` 直接从该地址读，没有 CPU 内存拷贝；而本工程看起来大量 Python 代码、每个 MVM 后把结果读回 host。需要判定两件事：**(a) 这个数据流差异是否造成数值精度损失**；**(b) 照搬 30b 方式能否解决 MTP 接受率低**。

### 11.1 两边真实数据流（含代码）

**30b 设备内连续链**（`qwen3_block_ohbm_test_1008_1529_old_1029.h`）：MVM 输出 → ACT → EW，全程 runtime 地址，无 host 拷贝。

**代码 MoE_Flow_Release/rw_cmd/qwen3-30b/qwen3_block_ohbm_test_1008_1529_old_1029.h:8144-8175**

```verilog
void mvm_f16xi4_step_20(HANDLE& device, int token_index, int expert_index) {
  for (int w = 0; w < 1; w += 1) {
    for (int ch = 0; ch < 1; ch += 1) {
      uint64_t feature_in_addr = ((runtime1 + ((((token_index * 2048) * 16) / 8) / 32)) + (32 * w));
      uint64_t wt_base_addr = ((hbm0 + (expert_index * 25344)) + (25344 * ch));
      uint64_t feature_out_addr = (((runtime9 + 64.0) + (32 * w)) + (32 * ((ch * 768) / 512)));
      CSB_Write(device, 2, 2048);
      CSB_Write(device, 3, ((w < 0) ? 1 : 1));
      CSB_Write(device, 4, 1);
      CSB_Write(device, 5, ((w < 0) ? 1 : 1));
      CSB_Write(device, 6, 1);
      CSB_Write(device, 7, ((ch < 0) ? 768 : 768));
      CSB_Write(device, 8, (ch * 768));
      CSB_Write(device, 9, 0);
      CSB_Write(device, 10, ((uint32_t)feature_in_addr));
      CSB_Write(device, 11, ((uint32_t)wt_base_addr));
      CSB_Write(device, 12, 8448);
      CSB_Write(device, 13, ((uint32_t)feature_out_addr));
      CSB_Write(device, 14, 0);
      CSB_Write(device, 15, 0);
      CSB_Write(device, 16, ((ch ? 1 : 0) * 2));
      CSB_Write(device, 17, 1);
      CSB_Write(device, 18, 0);
      CSB_Write(device, 19, 65792);
      CSB_Write(device, 20, 65792);
      CSB_Write(device, 21, 0);
      CSB_Write(device, 22, 11536384);
      CSB_Write(device, 23, 7340160);
      CSB_Write(device, 24, 2048);
```

`activate_step_27` 的 `feature_in_addr = runtime9`，`feature_out_addr = runtime10`；`elementwise_step_36` 的 `feature_in_addr = runtime10`、`wt_base_addr = runtime9`、`feature_out_addr = runtime11`（`reg130=2` 为设备 mul）。即 **MVM 输出原址被 ACT/EW 直接消费**；`hbm39` 是 16 段 ACT 表，`elementwise_step_36` 是设备近似加乘。

**代码 MoE_Flow_Release/rw_cmd/qwen3-30b/qwen3_block_ohbm_test_1008_1529_old_1029.h:8473-8500**

```verilog
void activate_step_27(HANDLE& device) {
  for (int w = 0; w < 1; w += 1) {
    uint64_t feature_in_addr = (runtime9 + ((w * 8) * 32));
    uint64_t wt_base_addr = hbm39;
    uint64_t feature_out_addr = (runtime10 + ((w * 8) * 32));
    CSB_Write(device, 130, ((uint32_t)wt_base_addr));
    CSB_Write(device, 131, ((uint32_t)feature_in_addr));
    CSB_Write(device, 132, 256);
    CSB_Write(device, 133, 256);
    CSB_Write(device, 134, ((uint32_t)feature_out_addr));
    CSB_Write(device, 135, 256);
    CSB_Write(device, 136, 256);
    CSB_Write(device, 137, 768);
    CSB_Write(device, 138, 1);
    CSB_Write(device, 139, ((w < 0) ? 8 : 8));
    CSB_Write(device, 140, (w ? 2 : 1));
    CSB_Write(device, 141, ((((feature_in_addr & 1095216660480) >> 32) + ((feature_out_addr & 1095216660480) >> 24)) + ((wt_base_addr & 1095216660480) >> 16)));
    CSB_Write(device, 142, 0);
    CSB_Write(device, 143, 0);
    CSB_Write(device, 144, 0);
    CSB_Write(device, 145, 16);
```

**本工程每图读回 host**（`runtime/native_io.inc:221-240` 的 `q36_graph_io`）：上传一次 → `q36_run_backend_graph` → 逐个输出 `q36_receive_feature` 到 Python `result`；随后 Python 层做 norm/激活/残差，再上传下一图。`FPGALinear.__call__` 里还有 `/factor` 与一次 `astype(np.float16)`。

### 11.2 关键判定：读回 CPU 是否损失精度

- `q36_receive_feature` 用 `q36_float(uint16_t)` 把 FP16 位**精确展开成 FP32**（`runtime/native_io.inc:129-136`），`q36_upload_feature` 用 `q36_half(float)` 转回 FP16（同文件 108-127）。若无 host 算术，这个往返对**所有有限 FP16 位模式位级恒等**。
- 实测 `tools/test_fp16_roundtrip.py`（`evidence/fp16_roundtrip_v1.json`）：遍历全部 65536 个 FP16 位模式，`FP16 → FP32(q36_float) → FP16(q36_half)`，**63488 个有限值 mismatch = 0**；2044 个 mismatch 全是 Inf/NaN payload 的规范化（`q36_half` 把非有限统一成 `0x7c00`/quiet NaN），而推理路径有 `require_fp16_range`/非有限检查，不会出现这些值。
- 因此 **"把 MVM 输出读到 CPU 内存再传给下个算子"这个搬运动作本身不产生数值误差**。
- host 侧在两图之间确实**做了算术**：`FPGALinear.__call__` 的 `/factor`（二进制幂还原）、`astype(np.float16)`，以及 `runtime/model.py` 的 norm/残差、`runtime/linear.py::_expert_products` 的 CPU FP32 SiLU/mul。这些都是 **FP32 精确算术 + 一次 FP16 舍入**；30b 对应位置是设备 `activate_step_27`（16 段 ACT 表）与 `elementwise_step_36`（近似 FP16/FP20 加乘）。**host 路径在这里反而更精确**，不是更差。

### 11.3 判定性反证与既有实验

1. **全 CPU 数值路径反证**：`tools/compare_mtp_numeric_paths.py` 把主模型与 MTP 的**每一个算子都放到 host CPU FP32**（比当前工程更多次 host 内存往返、更慢），接受率却从 39.8% 回到 **64.7%**。若"读到 CPU 内存"会造成精度损失，这条路径应该最低而不是最高。
2. **只换 MTP 层 MVM 无效**：`evidence/mtp_cpu_mvm_large_v1.json`（26 drafts/臂）两臂 61.5% 完全相同。
3. **设备近似中间算子的已有对照**：`tools/compare_moe_act.py` 显示 NPU ACT/MUL 图相对 CPU FP32 SiLU 有最差 0.005165（约 0.5%）误差；`--moe-npu-merge` 早期用 16 段 ACT 近似 sigmoid 时出现末 token 漂移，改为 host 精确 sigmoid 广播后才收敛（第17/21次）。`--fused-experts`/`--moe-backend device` 的设备累加路径微测误差 0.106%~0.278%，从未提升接受率。
4. **两边 MVM 本体同构**：30b `mvm_f16xi4_step_*` 与本工程 `generated/qwen36_linear_*.h` 都出自同一 `backend.build` 主线，寄存器 `2..34`（`reg19/20=65792`）、BN 平面、`rsqrt`/缩放语义一致；工程6 RTL 的 MAC 精度链（第3节）对两者相同。差别不在 MVM 本身，而在"谁执行中间算子"。

### 11.4 结论

- **用户观察正确**：本工程每图后读回 host，30b 是设备内连续链；这是真实的数据流差异。
- **但 MTP 精度损失与此无关**：FP16 往返位级无损、host 中间算术更精确、全 CPU 路径接受率反而最高。根因仍是第4/5节的 **INT4 硬件 MVM 数值通路（逐层 FP16 边界 + 近似算术累积）与 FP-GEMM 校准分布不一致**。
- **30b 方式不能解决接受率低**：它把中间算子换成设备近似 ACT/EW，理论上只会让 hidden 更偏离 FP-GEMM 分布；工程内等价实验（NPU ACT 图、fused/device 累加）均无接受率收益。若严谨地要实测这个组合，当前 CLI 会拒绝 MTP 与 `--fused-experts`/`--moe-backend device` 同时开启（`tools/generate.py` 的 "MTP with approximate fused/device MoE is not validated"），需要新增校验放宽与同板 A/B 才能给结论，不能直接宣称可行。
- **30b 方式的真正价值是速度**：去掉 host 往返可省掉大量小 DMA 调用 —— 第19次分类计时显示 `feature_upload` 235136 次 / 3.674s、`result_read` 252312 次 / 3.648s，合计约 9.4s（约 50% DMA 时间），`q36_graph_io` 每图约 32 次小传输。第19次曾尝试"同一 native 入口内合批"三次同板 A/B 失败并撤回，根因是生成图对 `hbm` 输入地址有隐含 stride 假设；要真正做 30b 式连续链需要改 Compiler 侧的图 stride/静态 per-slot 地址计划（属独立大改，与 AUX-like 限制重叠）。
- **一句话**：数据流差异解释的是"为什么慢"，不是"为什么接受率低"；解决接受率仍需第7节的 7B（量化侧用板端 hidden 重做 GPTQ 校准）或 7A（工程6 RTL 数值精度），30b 式连续链是**提速**路线而非精度路线。
