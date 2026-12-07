<!-- Created by hanjunyi -->
# MoE runtime optimizations and validation

## Scope

MoE math remains unchanged: all routed/shared expert MVMs on FPGA, exact CPU SiLU and FP32rank-weight accumulation. GDN backend is independently selectable (defaultA, optionalC). Old four projects unchanged. No compiler/other-project runtime dependency. Latest exact coalesced feature DMA optimization is documented in MOE_SPEEDUP_LOG.md; opt in with --moe-backend batch.

## Implemented

1. Non-routed weights are resident: all GDN/attention projections, router, every layer's shared expert gate/up/down matrices and full LM head. CPU-only conv and scalar shared gate stay CPU assets. Shared expert is always executed, never part of Top8 or eviction.
2. Routed expert is one complete `[gate|up|down]` record, stored in indexed per-layer SSD packs. Forty file descriptors opened lazily/reused. preadv reads into 4096-aligned reusable buffers; consecutive expert IDs coalesced, compute/routing rank order unchanged.
3. Per-layer fixed HBM cache, default24 slots,256 possible experts; global8 staging slots. LRU/LFU/window-LFU/decay-LFU supported; defaultdecay-LFU interval16 requests. ActualTop8 all pinned during request; low-frequency misses bypass cache through staging. Tags commit only after all DMA succeeds; failure poisons cache/session.
4. Contiguous destination slots uploaded as one block per port. DMA upload/receive buffers reused; expert reads can directly DMA from aligned store buffer with no intermediate memcpy.
5. Layer-major grouped prefill: CPU GDN/KV updates remain chronological; route policies replay originaltoken order; each union expert loaded once per chunk/layer, residents computed before replacement. Contributions are summed in original Top8 rank order. Shared scalar gate preserves per-token GEMV rounding.
6. Expert-level stats/events: hit/miss/eviction/bypass, policy-replay vs physical transfers, read/upload bytes, grouped DMA. Linux page cache may satisfy preadv; bytes are logical read bytes, NOT measured physicalSSD bytes.
7. Phase speed reporting to CLI and PERFORMANCE.txt with three decimal places. run.json stores full-precision numeric values and metric definitions.

## Current layout (default24 slots)

Per-port local offsets from measured run:

- Resident weights: `0x00100000 .. 0x01f96a00` (about30MiB/port; wholeboard resident data~1.0GB).
- Routed expert cache begins33124352;40*24 slots.
- Each expert useful record52224bytes/port; DMA slot53248bytes/port (13*4096).
- Global staging8slots begins84242432;cache end84668416, below `0x0d000000` reserved limit.
- BN tables in `0x0d100000` region; scratch starts `0x0e000000`.

Exact runtime layout in run.json hbm_layout. Configured excessive slotcounts fail HBM budget validation rather than overlap.

## Run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I tools/generate.py \
  --backend fpga --expert-slots 24 --cache-policy decay_lfu --cache-horizon 16 \
  --prefill-chunk 32 --prompt '你好，请用一句话介绍自己。' \
  --max-new-tokens 8 --output runs/my_moe_test
```

Default group size32 actual prompttokens. `--serial-prefill` keeps token-serial reference with the SAME new cache policy. No asynchronous predicted-expert prefetch, O_DIRECT or new bitstream is claimed.

Rebuild expert SSD store after changing local asset files:

```bash
python3 -I tools/pack_expert_store.py
```

Current pack already exists; tool refuses overwrite. Preserve/move old packed store before rebuilding. Deployment includes BOTH `assets/weights/` (CPU reference and residents) and `assets/experts_packed/` (~15.9GiB extra routed copy). Neither points to old project. Disk footprint increases deliberately for validation; deduplicating old routed matrixfiles is deferred.

## Throughput definition

- Setup: resident load, cache/buffer preparation and model initialization; printed separately.
- Prefill: promptdecoder tokens / prompt decoder walltime; excludes residentsetup and firstLM head.
- First token head and requestTTFT printed separately.
- Decode: each feedback token decoder + LM head + argmax; excludes firsttoken head and output/report I/O. For8 generated tokens there are7 feedbackdecode steps. One generated token yields N/A decode, not0misleading rate.
- `PERFORMANCE.txt` all values 3decimals; JSON preserves precision.

## Verified results

- Six policy unit tests pass: hits/per-layer isolation,abort,Top8pinning,LFUbypass/decay,window,ID256rejection.
- Five MoE runtime tests pass: preadv sourcebytes equality/coalescing, failedDMA no tagpublish, groupeduniqueness/policy replay, sharedresident/budget, CPU grouped/serial fourlayerprefill+decode exact.
- FPGA grouped/serial two-token fourlayer hidden/state and one decode continuation are bit-identical: evidence/moe_prefill_fpga_exact_v1.json.
- Optimized19prompttokens+8generatedtoken chat completed; IDs match prior quantizedCPU reference. After sharedgate roundingfix: runs/moe_cache_chat_v2.
  - Setup1.730s
  - Prefill50.347s,0.377tokens/s
  - Feedbackdecode22.331s/7tokens,0.313tokens/s,3.190s/token
  - Text `你好！我是通义千问，`
- New run expert hits4834,misses3486,evictions2135,bypasses391; includes original-orderprefill policyreplay, not just physicalprefill loads. Unionprefill expertcount2277.
- Indexed logical reads5,100,404,736bytes in2848readcalls,181coalescedreads,0shortreads. Resident/shared upload1,001,533,440bytes.
- No controlled speedupclaim vs old run: cache/page state and testload differ. Recorded timings are this run only.

## Still unresolved

Original CPU-vs-FPGA fourlayer precision threshold remains failed (~13% relativeL2 secondtokenlayer3 and one routeexpertdifference). Optimizations preserve same-FPGA semantics; they do not fix hardwarequantized arithmetic error. Longcontext/modelquality not fully accepted. Await user validation before any B/C decision.
