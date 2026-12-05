<!-- Created by hanjunyi -->
# Implementation progress — backend.build rebuild

Updated: 2026-12-05

## Current architecture (replaces archived LayerGraph prototype)

- Compiler uses ONLY local dlavm adr graphs -> transform.infer_type -> backend.build -> get_source.
- 13 real NPU subgraphs: GDN QKV/Z/a/b tuple outputs, full-attention Q/K/V outputs, expert gate/up outputs, ten linear shapes for out/router/down/LM-head/diagnostics.
- Generated heads include hbm/runtime addresses, load_params, CSR steps and model_run. No LayerGraph, JSON node interpreter or whole-model callback provider in active runtime.
- CPU GDN state/conv/norm/gates, full attention core, route/activation/merge remain explicit host boundaries for scheme A.
- Compiler output copied once to Demo/generated; Demo build and inference use local files, never call/read Compiler.
- Demo/assets now contains all 31,141 compact text matrices (18,139,238,400 packed bytes), BF16 embedding (~970MiB), FP16 norms, FP32 GDN params and tokenizer. Quantization/original model paths are only explicit arguments to one-time prepare_assets, not runtime dependencies.
- Prior new-project source/headers safely archived under archive/layergraph_prototype_20261204 and archive/retired_layergraph_files. Old evidence/runs/packed prototype cache remain preserved but are not needed for deployment.

## Verification completed

- Clean-copy Compiler build without output/build or old compiler/model/Demo access: PASS.
- Independent relocated Demo build without Compiler and CPU layer run from local copied asset entries: PASS. No deployment symlinks.
- Backend header checksum and GDN output non-overlap tests: PASS.
- CPU GDN/attention independent Torch tests: PASS.
- Three synthetic FPGA MVMs through new backend.build headers: PASS (`backend_build_synthetic_v1.json`).
- New grouped GDN+MoE two-token layer0: PASS (`backend_group_layer0_v1.json`).
- New 40-layer, 19-token chat + eight real feedback tokens: COMPLETED, `你好！我是通义千问，`, matching prior quantized CPU reference. Current bundled-asset CPU reference also completed; all eight IDs match (`evidence/backend_build_acceptance_v1.json`). Local asset audit passed all31,141 file-size and sampled-block checks.
- New four-layer precision retest: FAIL at second token layer3, cosine ~0.99129, relative-L2 ~0.13170, one route expert differs (`backend_four_layers_v1.json`). Threshold unchanged. This is not accepted as full numerical validation.

## MoE optimization verification

- Policy tests6, runtime tests5, performance formatting3 pass; source readback/coalescing, failedDMA tags, sharedresident partition/budget and groupedprefill checked.
- Same-FPGA grouped/serial two-token fourlayer prefill hidden/state and nextdecode hidden exact: `evidence/moe_prefill_fpga_exact_v1.json`.
- Optimized short chat8IDs match previous quantizedCPU reference: `runs/moe_cache_chat_v2`. Prefill50.347s/0.377tokens/s;7feedbackdecode22.331s/0.313tokens/s,3.190s/token. CLI and PERFORMANCE.txt use3decimal places; setup andTTFT separate.
- Expert cache4834hits/3486misses/2135evictions/391bypasses; includes logicalpolicyreplay duringprefill. Physical groupedprefill union2277experts. SSDlogicalreads5.10GB/2848calls,181mergedreadspans; Linuxpagecache effects not separated.
- FourlayerCPU-vs-FPGA precision remains FAIL (~13.17% secondtokenlayer3), unchanged by optimization; not accepted as fullaccuracy.
- Assets/experts_packed adds~15.9GiB indexedroutedcopy; include it when deploying. Prior assets/weights retained forCPUreference/residents.
- User validated MoE, tested B, then requested revertB and optimizeA. B source/patch preserved under archive/scheme_b_20261205. No new optimization changes committed/pushed. Full MoE details in MOE_OPTIMIZATIONS.md.

## Explicit limitations / next work

- Scheme A execution works for tested short chat; broad quality, raw-token discrepancies and long-context accuracy unresolved.
- MoE runtime upgraded: non-routed/router/LM head/shared experts resident; per-layer24 routed slots +8 staging; transactional decay-LFU/LRU/LFU/window-LFU, pinnedTop8, bypass, indexed SSD preadv/coalesced DMA and reusable buffers. Layer-major expert-grouped prefill preserves GDN/KV chronology and rank accumulation; NPU primitives stillT1. No controlled performance promise.
- B prototype archived and reverted; active codeAonly. New nativeDMA/outputclear switch/hardwareargmax implemented; expertfusedNPUchain optional due SiLUapproximation. Safe24cache0.547decodeTPS, safe86cache0.637TPS, optionalfused86cache0.867TPS with conservative100usguard. Shortchat8IDs match. Details in A_OPTIMIZATION_LOG.md and SCHEME_B_PERFORMANCE_ANALYSIS.md. Await userverification, no commit.
- Linux/XDMA/matching bitstream still required on deployment host. CPU affinity defaults14 if available, otherwise first allowed CPU; QWEN36_CPU can override.
- No actual other-server FPGA run has been performed. Clean relocation tests verify file independence, not arbitrary board compatibility.
- 2026-12-06: user confirmed other people are running Qwen3 on the shared FPGA. Never terminate their processes, remove the lock or bypass mutual exclusion. The cache86/max64token reproduction waited120s and remained blocked; inference NOT_RUN. No further automatic retries; user will coordinate availability and test manually. Live PID diagnostics and --fpga-wait-seconds are implemented; changes remain uncommitted.

## Immutable sources

Qwen3.6 Quant, MoE_Flow_Release, old dlavm_simtool and Qwen3.5 Native16 remain read-only. No old source, weight or model files modified; no bitstream or system settings changed.

Current usage: Compiler/README.md and Demo/README.md or run.txt. Archived docs describe superseded prototypes.
