<!-- Created by hanjunyi -->
# Implementation progress — backend.build rebuild

Updated: 2026-12-07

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

## Complete C arithmetic implementation (experimental; not accuracy/performance promotion)

- User validated/committedA: Demo b3af1bf2, Compiler e94715b, decode~0.662TPS. All new C sources/headers/docs remain uncommitted.
- c-full now executes GDN conv4/SiLU/L2/gates/recurrentstate/gatednorm using actual dlavm NPU graphs. CPU only lays out/scales/dispatches; intermediate graph boundaries still cross host. It is not a single all-device fused kernel.
- State/history live in HBMdoublebanks/ring; native C++ batches32headcontrols and reads allheadoutputs once/port. No CPU state arithmetic fallback. Inputrange/sessionowner/headerfingerprint/reset guards added.
- Finalminimax16segmentACTtable hostcontracts pass; synthetic32stepsequence maxoutputrelativeL2~2.804%,maxstate~2.040%, fixed3%gatePASS.
- Real16tokenGDN+MoElayer maxhidden~4.961%,maxstate~2.721%, routeIDschange: strictstate0.1%gateFAIL, notrelaxed. OriginalA-vs-CPUfourlayer~13%errorunresolved.
- Same-FPGAgrouped/serialfourlayerprefill/state/followdecode exact; resetPASS. StandaloneCcompiler/localDemodeploymentPASS.
- Final guarded max64generation completes31tokensatEOS; differsfromA27tokenresponse. Cdecode~0.312TPS, prefill~0.302TPS; Adecode~0.655TPS, prefill~0.606TPS. No speedupgrade. DefaultAunchanged. C1/CPP/hybridretainedasdiagnostics.
- C1historyfailednorm/layoutandtablecandidateevidencepreserved; newguardsdo not guaranteealllongcontextinternalMACsnooverflow. Fixedstate1024scalehasnoadaptiverescale.
- CompletefunctionalGDNpathavailableforuserone-shotvalidation; accuracy/performancepromotionnotaccepted. Finalreportevidence/c_full_final_report_v1.json, fullresultsC_DEVELOPMENT_LOG.md, one-shottooltools/verify_full_c.py. Hostregression/cleanCcompilerPASS, same-devicegrouped/serial/resetPASS, inputrange/ownershipguardsPASS. Nocommit/push.

## MoE feature-DMA speedup (new uncommitted work)

- User submitted C: Demo3fb19dee / Compiler6cb100b. This phase modifies Demo only, preserving generated graph/compiler/old projects.
- Optional --moe-backend batch coalesces gate/up and down transfers and shares decode input acrossTop8+shared. Exact CPU activation/scaling/FP16 boundaries/rank order preserved; serial remains default. Excludes approximate --fused-experts.
- Native9expert microtest same/different binary scales exact; DMA1440→128, 27MVM unchanged. Fourlayergrouped/serial hidden/state/routes/followdecode exact.
- Sameprompt19prefill+27generated final: serialprefill0.599/decode0.659TPS, batchprefill0.956/decode1.364TPS (~2.07x decode), generatedIDs exact. Secondprompt32IDs exact: decode0.650→1.323TPS (~2.03x). Not a general quality guarantee or claim of old3TPS parity. Evidence/moe_batch_acceptance_v1.json.
- Packing/rounding/cache/groupedCPU/cleanDemo relocation regressionPASS; defaultserialunchanged. Full logMOE_SPEEDUP_LOG.md. No commit/push.

## Remaining legacy MoE alignment (new uncommitted work)

- User submitted batch baseline Demoa33d558d, Compiler6cb100b. Remaining changes only in two new projects; old sources immutable.
- Recommended optional --moe-backend batch --moe-prefill-groups: coalesces simultaneously pinned experts across initial/finalresident and each staging group; synchronous consumers before replacements, policy/rank/FP16boundaries exact.
- Fourlayerprefill/state/routes/followdecode exact; intro27IDs and secondprompt32IDs exact. Prefill~1.341/1.270TPS, decode~1.393/1.362TPS. Mainimprovementprefill; decodealgorithmunchanged.
- Optional --moe-backend device alignsresidentFP16routingBNlookup and7rankordereddeviceadds, sharedresidentseparate. FirsttinyinputtestFAIL7–19%; commonbinaryscale correctedmicro0.106–0.278%,16realtokenhiddenmax0.208%, no routeID changes. Thisisapproximate, notdefault orspeedpromotion.
- NewlocalCompileraddgraph/generated_moe exported, cleancompiler/DemorelocationPASS. Device steady micro slower thanexactbatch; finalintrodecode~1.390TPS, notclearlybetterthanbatchgroups. No claimsold3TPSparity.
- Details MOE_REMAINING_ALIGNMENT.md, failed/successful evidence preserved; allnewchangesremainuncommitted. No FPGAsharingbypass.

## GDN staged scheduling (2026-12-08, new uncommitted work)

- SubmittedbaselineDemo78947336/Compiler2d3abbe. Addedoptionalc-full-stage/c-hybrid-stage; originalC/Aremain, noautomaticcommit/push.
- ComparedNative16reference: valid16head64dim vs current32head128dim, simulator/ports/schedulingdifferent; >5TPS FPGAentrynotlocated. No modeldimtruncation orfakeportmapping.
- Merge32headEWbyphase, retain safeperheadF2W/MVM. Fuseconv/SiLUconsumer, cachezero-paddingcontrolportsandtransferactive8ports. FullGDN339→215START; no100usguardreduction.
- 32syntheticstepoutputs/stateexactoriginalC;16realteacherforcedlayerhidden/state/routesexact; fourlayergrouped/serial/resetPASS;host/standalonecompiler/DemorelocationPASS.
- Matched31generatedEOS: originalCprefill0.413/decode0.422TPS, stageprefill0.575/decode0.592TPS (~40%decodegain), allIDsidentical. Still slowerthanA; notold5TPSparity.
- CPUreferencegateFAILunchangedhiddenmax4.961%,statemax2.721%, threshold0.1%notrelaxed. Stageequivalencenotaccuracyacceptance.
- DetailsGDN_SPEEDUP_LOG.md, deployrequiresgenerated_gdn_fastandlocalnewruntime.

## MTP integration (2026-12-08, new uncommitted work)

- User provided Quant/all_weights/mtp and two untracked Compilerreferencefiles, preserved unchanged. Imported778quantizedmatrices+7checkpointnorms into localassets/mtp, independent deploy, sourceimmutable.
- Actual singleMTP fullattention/MoE predictor, shiftedtoken/targetnormalizedhidden pairs, recursive normalizeddraft hidden, sharedembedding/LMhead. Defaulton2drafts, --mtp-steps1..8, --no-mtp preservesordinarygreedy.
- IndependentroutedMTPcache8slots+8staging; newHBMreservation decreasesmainmax86→85whenenabled, no silentdownsize. OffdoesnotloadMTPassetsorreserveHBM.
- CompilerallrowsLN/head1..9, no gather; nativeperrowstreamargmax, notsingleR40. Host/nodepipelineunchanged. MultirowdeviceLN/headtestsPASS, batchverificationexperimental, serialdefaultexactmaindecisions.
- Forcedrejectionnumpy/cpp/stagedHBMGDNsnapshotrollback andnextdecodehiddenexact; EOS/partialacceptance/budgettestsPASS, cleanMTPcompiler/DemobuildPASS.
- Intro27tokensEOSon/offIDsexact; MTP2serialdecode1.286TPS vsOff1.437TPS, acceptance12/28. Sky1/3step16tokenprefixIDsexact. FunctionimplementedbutNOTspeedupgrade. Cexistingaccuracyfailuresunchanged.
- DetailsMTP_DEVELOPMENT_LOG.md; migrationrequiresassets/mtpandgenerated_mtp. Nocommit/push. HistoricalMoE/GDNbenchcommandsnowneed--no-mtp.

## Engineering5 GDN alignment (2026-12-08, new uncommitted work)

- User supplied engineering5 /home/metachip/junyi/vhk158_text24_release_20261208, produced on another VHK158 machine and copied here; plus local decode copy vhk158_decode_last_hot_zero_20261208. Read-only audits showed no portable C++/RTL in release; K-narrow is R139 32->1 patches on frozen 4-port AUX descriptors bound to fixed PDI/QDMA/valid18/T64/24layer/16head model. No remote writes, scripts or credentials stored.
- User authorized read-only copy from the other machine. Copied 9 missing C++ headers, 28 K-narrow source/evidence files and selected small source directories into separate local directories under remote_readonly_20261208; no GB-scale runs copied, no remote code modified.
- Implemented optional `--gdn-backend c-k-narrow`: six q36_kn_* real backend.build graphs, generated_gdn_kn export, native cold/warm control transport (8 active ports -> 1 K-carrying port), positive-zero padding witness, generation/reset/rollback state, CLI guards and KN_REPORT ledger. Default numpy/MTP/C-stage paths unchanged; 100us guard unchanged; no AUX/ELF/PDI import.
- Host regression, clean Compiler relocation and independent Demo deployment PASS. Same-FPGA 8-step hidden/state exact, launch parity and zero witness failures PASS; 16-token teacher-forced layer and grouped/serial/reset exact PASS. Warm DMA bytes lower, but witness reads can increase DMA call count so no whole-model speedup claim. CPU strict accuracy remains expected FAIL with unchanged threshold; forced MTP rollback exposed and fixed a cold_required/warm phase lifecycle bug; final rerun PASS with exact emitted ID, state and next hidden (generation epoch excluded as session metadata). Final session-level cold padding + contiguous nonK control: one cold call per board session, warm witness optional, one H2C per active warm port; same-prompt long 31-token IDs/EOS match c-full-stage, decode0.611vs0.596TPS (+2.55%) and prefill0.590vs0.577TPS (+2.29%), witness_failures=0, single-prompt measurement not broad acceptance.
- Details GDN_KN_ALIGNMENT.md; deployment requires generated_gdn_kn and new runtime sources. Research-only, not engineering5 13.733TPS or zero-model-DMA parity, no production promotion.

## Multi-head GDN experiment (2026-12-08, failed, not promoted)

- Tried one32-head F2W graph for prediction/query to reduce recurrent START. Compiler clean rebuild and host regression PASS; generated graph would use one F2W +32 MVM starts per read.
- Same-FPGA 8-step test reduced full-layer launches268->206 and did not deadlock, but hidden/state were not exact: `evidence/gdn_km_board_witness_v1.json` FAIL.
- F2W-only byte probe `evidence/gdn_km_f2w_v1.json` FAIL: unsplit32-head conversion differs from safe32x single-head conversion by1,010,500 bytes, first difference at offset1024(=WT_HEAD_STRIDE). Current hardware/dynamic-weight layout is incompatible with this one-shot F2W path.
- `--gdn-backend c-k-multihead` remains an explicitly failed diagnostic entry, requires --no-mtp, never default, never acceptance path. Details GDN_KM_FAILURE_LOG.md. c-k-narrow remains the correct best experimental path; A remains default. No commit/push.

## K-narrow CSR burst / control template (2026-12-09, new uncommitted work)

- Compiler `csb_burst=True` on the two F2W graphs emits `CSB_Write_Burst_16(130,...)` for registers130..145; Demo HAL coalesces those 16 volatile MMIO stores into one native entry with the same launch accounting and 100us guard, avoiding the rejected 64-byte `pwrite` ("CSB burst short write" in earlier evidence). Start count, generated arithmetic and control layout unchanged.
- Diagnostic A/B path: `q36_set_csb_burst`/`FPGA.set_csb_burst`, `--gdn-kn-expand-burst`, `tools/compare_gdn_kn_burst.py` and `verify_gdn_kn.py` `board_burst_ab` step. `q36_csr_stats`/`KN_REPORT.json` record coalesced vs expanded burst calls; both arms use identical headers and backend.
- Host control repacking now builds one alpha broadcast template per recurrent call (32 `q36_half(alpha)` conversions instead of ~524k per port group) and writes only bytes that are transferred: full control on cold/K-carrying port, contiguous nonK prefix on warm ports. `q36_kn_pack_control_reference` preserves the old loop as a diagnostic only; `tests/test_gdn_kn_pack.py` checks all 8 ports cold/warm byte-for-byte, templates, burst bridge and ABI contracts. Host pack micro timing fluctuated ~1.07–2.16x on this machine; memory-bandwidth bound, NOT a model speed claim.
- Host regression `evidence/gdn_align_host_v2/SUMMARY.json` and `evidence/gdn_align_kn_host_v2/SUMMARY.json` PASS; Compiler `test_gdn_kn_standalone.py`/`test_gdn_km_standalone.py` PASS; CLI rejects `--gdn-kn-expand-burst` outside K-narrow before device open.
- On 2026-12-09 this host has no `/dev/xdma0_*` and no xdma module, so **no board A/B or performance result this round**. No driver/bitstream/system changes were attempted; shared lock rules, 100us guard, default numpy, MTP and C paths unchanged. Research-only, no commit/push.

## Remaining GDN alignment evaluation + wave 4 (2026-12-09, new uncommitted work)

- User asked to implement the remaining engineering5 alignment points but to evaluate first because engineering5 is dense Qwen3.5-2B while this model is MoE; AUX is explicitly optional. Evaluation in **GDN_REMAINING_ALIGNMENT_EVALUATION.md**: engineering5 uses QDMA/`port_stride=1<<30` (32GiB window), frozen PDI/ELF/AUX and ~7.21GB sealed assets; this project uses XDMA/`PORT_STRIDE=1<<28` (8GiB window, 256MiB/port) and has 16.89GiB quantized weights (15.94GiB routed experts), i.e. 2.1x the entire window. A resident embedding table needs 30.3MiB/port at local `0x1d000000`, beyond the 256MiB local limit with only ~5.7MiB/port free. Zero-model-DMA / joint cold load / R139 descriptor patch / R40 resident embedding / fixed T64 AUX prefill are therefore **not portable and not implemented**; MoE expert streaming stays.
- Implemented portable analogue of engineering5 cold-position padding + A/B N32 first-consumer narrow read: session `ZeroWindow` registry in `runtime/native_io.inc`, `q36_active_ports` rule, cold positive-zero init with mandatory once-per-generation witness, automatic invalidation on overlapping write DMA, narrow upload/receive loops, dedicated 32-channel gate inputs `0x0e450000`/`0x0e460000`, `q36_zero_stats`/`FPGA.zero_padding_stats()` ledger in `run.json`/`KN_REPORT.json`, `--gdn-zero-narrow-off` switch, `tests/test_gdn_zero_padding.py` and `tools/compare_gdn_zero_padding.py` same-board A/B.
- Diagnosed the largest remaining gap (fixed 100us per-start guard): `--start-guard-us`, `--start-guard-mode fixed|adaptive`, `q36_set_start_guard_us`/`q36_set_start_guard_mode`, `tools/compare_start_guard.py`. Adaptive done-bit fence FAILED with "start guard done bit did not clear" in both timings, retained as a failed diagnostic; default fixed100us unchanged. Guard50/20/0 8-step A/B PASS; long generation guard100/50/0 produced identical31 IDs/EOS with decode0.647/0.899/1.359TPS and identical launches/DMA calls/bytes, only `mvm_s` dropped46.3/25.2/7.1s. Guard reduction is diagnostic only, NOT promoted (historical stale R1=1 failure, single board/prompt, no long-context or multi-backend validation).
- Board evidence: `gdn_zero_padding_ab_v2.json` PASS (cold_inits=2, skipped_writes=480, skipped_reads=1088, witness_failures=0, ~120-204 fewer DMA calls/step), `gdn_zero_exact_v1.json`, `gdn_burst_ab_v1.json`, `gdn_zero_layer_v1.json`, `gdn_zero_execution_v1.json`, `gdn_zero_rollback_v1.json` PASS; `gdn_zero_cpu_accuracy_v1.json` FAIL as expected with unchanged strict gate. Third-wave `compare_gdn_kn_burst.py` board A/B finally completed and `verify_gdn_kn.py` gained `board_burst_ab`/`board_zero_padding_ab` steps.
- All board tools use the shared flock with finite waits; no kills, no lock removal, no driver/bitstream/system changes. Default numpy, MTP, `--no-mtp`, 100us guard, research-only status and CPU accuracy gate unchanged. No commit/push.

## GDN alignment wave 5 (2026-12-09, new uncommitted work)

- Narrow-read finish: three host boundaries (`q36_c_numeric` kind1/3, `q36_c_recurrent` y, `q36_c_read_state`) previously read 32 ports but consumed only 8; now `result_ports=zero_narrow_enabled?8:32`, reusing the wave-4 switch, with `narrow_read_skips` in `q36_zero_stats`/`run.json`/`KN_REPORT.json`. Portable analogue of engineering5 first-consumer narrow read; no graph/arithmetic change, `--gdn-zero-narrow-off` gives same-board A/B.
- Added `tools/compare_gdn_dialogs.py`: real `generate.py` dialogs (not hidden/state A/B), multi-prompt AB/BA/ABBA, exact `generated_ids`/text/EOS, prefill/decode TPS ratios, `board_stats`/`zero_padding`/`control_device` ledger, shared lock + finite wait, stops on busy/unavailable hardware with no retries or kills; added as `dialog_alignment` step in `verify_gdn_kn.py`. Host contracts in `tests/test_gdn_zero_padding.py`; `evidence/gdn_align_host_v8/SUMMARY.json` PASS.
- Environment change (not a code defect): driver reload removed `/dev/xdma0_user` and exposed `/dev/xdma0_control`/`xdma0_bypass*`. A trial substitution of `xdma0_control` gave `FPGA completion timeout at R1`; the candidate was withdrawn and `runtime/fpga.py` now fails clearly when the validated user node is absent, with no system-node/driver/bitstream changes. Evidence `gdn_dialogs_device_missing_v2/SUMMARY.json`, `gdn_align_board_unavailable_v1/SUMMARY.json`.
- Consequence: wave-5 narrow reads and dialog tool have host-level validation only; board A/B and speed numbers are pending until `/dev/xdma0_user` returns. Default numpy/MTP/100us guard/`c-k-narrow` research-only status unchanged; no commit/push.

## GDN alignment wave 6 (2026-12-09, new uncommitted work)

- `/dev/xdma0_user` returned; all wave-5 board validation debt cleared: `gdn_narrow_read_ab_v3.json` PASS (narrow_read_skips=576, ~200-268 fewer DMA calls/step), `gdn_align_exact_v2.json` PASS, `gdn_dialogs_ab_v1/SUMMARY.json` PASS (2 prompts x AB, IDs/text/EOS exact, decode A 0.633/0.615 -> B 0.649/0.640 TPS), `gdn_align_full_board_v1/SUMMARY.json` PASS (full verify_gdn_kn.py incl. dialog_alignment), `gdn_dialogs_abba_v1/SUMMARY.json` PASS (ABBA paired, 4 dialogs identical, decode ~0.632-0.650 TPS).
- Verified engineering5 A/B N32 is natively aligned: generated `qwen36_gdn_projection.h` a/b steps and `qwen36_linear_2048_32.h` carry `CSB_Write(device, 7, 32)` (CHout=32), because dlavm lowering derives CHout from chout=32; no R7 descriptor patch applies. The other half (cold p2-31 positive zero, warm p0/p1 full 32B beat) is already covered by wave-4/5 ZeroWindow + `q36_active_ports(32)=2`. Fixed as regression contract in `tests/test_gdn_zero_padding.py::test_engineering5_ab_n32_channel_width_is_native`.
- Remaining genuinely unimplemented non-AUX items narrowed to: resident Embedding + R40 row binding, fully no-host-repack resident GDN chain (both blocked by 8GiB window vs 16.89GiB weights), and VCS-grade bit-exact/long-context quality acceptance. ABBA paired dialog tooling is now available. Default numpy/MTP/100us guard/`c-k-narrow` research-only unchanged; no commit/push.

## GDN alignment wave 7 (2026-12-09, new uncommitted work)

- Extended `tools/compare_gdn_dialogs.py` with `--same-backend`, `--guard-a/--guard-b`, `--context-ids`; report now marks `diagnostic_only`/`production_promoted=false` and records `applied_guard_us`. `verify_gdn_kn.py` gained optional `--include-guard-diagnostics`; host contracts updated.
- Dialog-level independent validation of guard 100 -> 50 us (default NEVER changed): `gdn_guard50_dialogs_abba_v2/SUMMARY.json` (c-k-narrow, 2 prompts x ABBA, IDs/text/EOS exact, decode ~0.64-0.65 -> ~0.89-0.90 TPS, +39%), `gdn_guard50_long_context_v1/SUMMARY.json` (64-token context, exact, prefill 0.698 -> 1.012, decode 0.683 -> 0.983), `gdn_guard50_stage_abba_v1/SUMMARY.json` (c-full-stage ABBA, exact, decode 0.632 -> 0.874). Paired within-arm variation is negligible vs the gain.
- guard reduction remains diagnostic only: historical stale R1=1 failure, no VCS/RTL completion-handshake proof, no multi-board or >64-token systematic validation. Portable non-AUX alignment items are now closed; remaining hard-limited items are resident Embedding/R40, no-host-repack resident GDN chain, and VCS-grade long-context acceptance. No commit/push.

## GDN alignment wave 8 (2026-12-09, new uncommitted work)

- Added `--start-guard-mode flush` (mode2): posted-write MMIO readback fence instead of fixed 100us host wait, generated graphs still poll done to1. Wired through `q36_posted_write_flush` in both CSB start paths, `FPGA.set_start_guard_mode`, `generate.py`, `compare_start_guard.py --mode flush`, `compare_gdn_dialogs.py --mode-a/--mode-b`, `verify_gdn_kn.py --include-flush-diagnostics`, plus host contracts. Default fixed/100us unchanged.
- Board evidence: `gdn_guard_flush_ab_v1.json` PASS (8-step exactness, mvm_s 0.0291->0.0045), `gdn_flush_dialogs_abba_v1/SUMMARY.json` PASS (c-k-narrow, 2 prompts x ABBA, exact IDs/text/EOS, decode ~0.64-0.65 -> ~1.33-1.38 TPS), `gdn_flush_long_context128_v1/SUMMARY.json` PASS (128-token context, exact, prefill 0.722->1.691, decode 0.698->1.606), `gdn_flush_stage_ab_v1/SUMMARY.json` PASS (c-full-stage, decode 0.632->1.300). flush matches guard=0 magnitude with an explicit readback fence; paired within-arm variation negligible.
- Long-context acceptance extended from 64 to 128 tokens. flush/guard50 remain diagnostic_only, not production promoted: no VCS/RTL handshake proof, historical stale R1=1 failure, single board, <=128-token contexts. Remaining hard-limited items unchanged (resident Embedding/R40, no-host-repack resident GDN chain, VCS-grade long-context acceptance). No commit/push.

## GDN alignment wave 9 (2026-12-09, new uncommitted work)

- Recurrence 196 START is the current lowering/hardware floor (multi-head F2W layout mismatch proven; MVM still launches per head), so remaining speed comes from the start handshake. Added explicit `--gdn-fast-start` to `generate.py` (sets flush posted-write fence; default fixed/100us unchanged, explicit mode conflict rejected before device open), plus `verify_generate_speed.py --fast-start` and host contracts.
- `evidence/generate_speed_fast_start_v1/SUMMARY.json`: long generation 64 tokens, default vs fast, 31 IDs/EOS and text exact, decode 0.657 -> 1.401 TPS (2.133x), prefill 0.633 -> 1.269, wall 77.84 -> 38.52s, mvm_s 46.30 -> 7.18s, launches/DMA/zero_padding/csr_burst identical.
- Long-context acceptance extended 128 -> 192 tokens: `gdn_flush_long_context192_v1/SUMMARY.json` PASS (exact IDs/text/EOS, prefill 0.731 -> 1.734, decode 0.694 -> 1.597).
- `--gdn-fast-start` remains diagnostic_only, not production promoted (no VCS/RTL handshake proof, historical stale R1=1 failure, single board, <=192-token contexts). Hard-limited unimplemented items unchanged. Host regression `gdn_align_host_v15/SUMMARY.json` PASS; no commit/push.

## GDN alignment wave 10 (2026-12-09, new uncommitted work)

- Completed the non-AUX analogue of engineering5 R65-R67 combined CSR writes: Compiler copy gets `csb_burst` on `mvm_f16xf16` (OHBM0323 atom emits `ir.ExternCall("CSB_Write_Burst_33", [2]+values)` for reg2..34); `qwen36_gdn_kn_stage.py` enables it for `q36_kn_read`/`q36_kn_outer`, headers regenerated/exported. HAL `CSB_Write_Burst_33` keeps identical MMIO stores, start accounting and guard modes; `--gdn-kn-expand-mvm-burst` expands to exact 33x CSB_Write for A/B; `q36_csr_stats` and `run.json` record the mode.
- Evidence PASS: `gdn_mvm_burst_ab_v1.json` (8-step exactness, launch parity), `gdn_mvm_burst_exact_v1.json`, `gdn_mvm_burst_layer_v1.json`, and fast-start long generation `gdn_mvm_burst_fast_v1` vs `gdn_mvm_expand_fast_v1` (31 IDs/EOS/text identical, decode 1.401 vs 1.401 TPS, mvm_s 7.178s both). **No measurable speed gain** -- after guard removal ~51us/MVM is device execution/done polling, not host MMIO writes. Coalescing stays default-on for fewer host calls/fences, not promoted as speedup.
- `tools/compare_gdn_mvm_burst.py` added, `verify_gdn_kn.py` gained `board_mvm_burst_ab`, Compiler standalone C++ stub and `test_gdn_kn_pack.py` cover burst33 contracts. Host regression `gdn_align_host_v18/SUMMARY.json` PASS; no commit/push.

## GDN alignment wave 11 (2026-12-09, new uncommitted work)

- Attacked the remaining real gap (CPU strict accuracy gate FAIL): `runtime/c_activations.py` now supports `QWEN36_ACT_TABLE=secant|chebyshev|optimal` with a three-point Chebyshev segment fit and equal-error boundary allocation; hardware table format (16 slope/intercept + 15 boundaries, 128B) and default secant unchanged. `tests/test_act_table.py` added to both harnesses; host RMS drops 41-52% for sigmoid/softplus/exp.
- Board strict gate: baseline hidden/state rel_l2 mean 0.02823/0.02039, chebyshev 0.02334/0.01623 (state max_abs 0.9063->0.4361), optimal worse; all three FAIL (state<0.001). Chebyshev kept as optional diagnostic table, NOT default (hidden max and route agreement slightly worse).
- Side-effect check with chebyshev: same-board 8-step exactness PASS; fast-start long generation 31 IDs/EOS/text identical to baseline, decode 1.396 vs 1.396 TPS.
- Attribution: ACT approximation is not the dominant error; INT4 weights, FP16 state path (fixed1024 scale), NPU norm reductions and the 13% scheme-A-vs-CPU gap bound accuracy. The 0.1% CPU FP32 state gate is not reachable on this bitstream without host state arithmetic (=scheme A) or hardware precision changes. No threshold relaxation, no production promotion; no commit/push.

## Full-attention NPU integration (2026-12-09/10, new uncommitted work)

- Compiler generates `q36_fa_full` (one symbolic-position graph, 487 lines/242 CSR writes: rope_qwen, kcache/vcache2hbm, GQA mvm_f16xf16, causal softmax, sigmoid gate, mul); `bindings_fa.h` lets native rebind storage, `export_demo.py` ships `generated_fa/`, standalone clean rebuild PASS.
- Demo gained `runtime/fa_io.inc` (q36_fa_io + per-step q36_fa_probe), `runtime/fa.py` (DeviceFullAttention mixer, analytic partial-RoPE64 pew table, sigmoid LUT), `--attention-backend cpu|device` (default cpu, explicit experimental warning), host contracts and regression entries. o_proj reuses qwen36_linear_4096_2048.
- Board: `fa_device_first_v2` dialog runs without deadlock (first tokens 109266/6115, prefill 0.635/decode 0.605 TPS with default MoE serial/24 slots); `fa_device_exact_v1.json` FAIL vs numpy FullAttention (hidden relative_l2~1.0, routes differ). Per-step probe localized the first mismatches: position0 RoPE should be identity but changes 3840/4096 values (pew packing), and gate/output only a few channels active (128-dim subhead layout).
- Not promoted: default cpu unchanged, exactness NOT achieved, no acceptance or speed claim. Next: align pew table with 30b cos_sin/EMBQ_pos format and subhead stride with pack_feature/norm_ports, then re-run compare_fa_device.py. No commit/push.

## Full-attention NPU default (new uncommitted work)

- Followed 30b QWEN3_LN_CPU_LAYERS-style precision path: host owns Q/K RMSNorm, analytic partial-RoPE64, sigmoid output gate and context concat; NPU q36_fa_full owns 4 KV cache steps, GQA QK (two 128-subhead MVMs + add), causal softmax and AV (two MVMs); QK rsqrt_data=256, AV rsqrt_data=1, cache strides match 30b generated header.
- --attention-backend default switched to device (A and C both use NPU attention); cpu kept as rollback, CLI prints experimental warning. Host contracts and regressions updated.
- Synthetic same-board pair: step0 cosine~1.0/rel_l2~0.0024; step1+ rel_l2~0.64 -> cumulative KV cache exactness still blocked by 30b per-slot/AUX address-plan semantics not expressible in a CSR-only single graph.
- Dialog: 8-token IDs/text exact (decode 1.387 device vs 1.475 cpu TPS); 64-token generation diverges (24 vs 27 tokens, decode 1.415 vs 1.523 TPS). Short dialogs usable, long-context acceptance pending. No commit/push.

## Cumulative KV-cache diagnostic gate (new uncommitted work)

- Added tools/diagnose_fa_kv.py reproducing the NPU attention cumulative cache gap: step0 rel_l2~0.0025 (FP16), step1~0.642, step2~0.723, step3~0.769; status DIAGNOSTIC, added as kv_gap_diagnostic board step in verify_gdn_kn.py. Removed failed diagnostic switches (cache_stride/cache_high/slot_comp) from production fa_io.inc, kept q36_fa_probe for step-level debug; host contract test guards no switch reintroduction.
- Sweeps of cache token stride, high address bits and 30b-style per-slot port compensation did not change step1; documented in FULL_ATTENTION_NPU_ALIGNMENT.md. CSR-only single graph cannot express 30b per-slot address plans; next stage needs per-position address plans or host-managed cumulative cache with generated-step scheduling. No default change, no speed claim, no commit/push.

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

## Section-3 CPU arithmetic NPU offload for full attention (new uncommitted work)

- User asked to finish all of section 3 (GDN_NPU_OFFLOAD_AUDIT.md) once and hand over acceptance commands. Delivered the three portable CPU->NPU arithmetic items of 3C: Q/K per-head RMSNorm, analytic partial-RoPE64, sigmoid output gate. MoE-side host arithmetic (3B) remains as documented; AUX-bound items and the no-host-repack resident GDN chain are still not done.
- Compiler script/only_hbm/qwen36_fa_offload.py generates five real backend.build graphs in output_fa_offload/ (q36_fa_qnorm/knorm with logical_channels=256 on 512-wide padded rows, q36_fa_rope_q/rope_k with last_token pew lookup, q36_fa_gate_mul with 8192-channel ACT + mul), bindings_fa_offload.h and manifest_fa_offload.json; export_demo.py copies to Demo/generated_fa_offload/. Compiler tests/test_fa_offload_standalone.py clean-rebuild + C++17 stub PASS.
- Demo runtime/fa_offload_io.inc adds one q36_fa_offload native entry (kind0..4), runtime/fa_offload.py owns pew/LUT/norm-plane packing and one shared FAOffload instance (20 layer norm weight planes, 512KiB pew uploaded once), runtime/fa.py routes the three operators to it when --fa-npu-offload is set. Default off; --attention-backend device required; run.json gains fa_offload with call counts, rope sign and RESEARCH_ONLY/production_promoted=false.
- Board evidence: tools/probe_fa_rope.py (evidence/fa_rope_format_v2.json PASS) proves pew plane/port/position layout and CPU rotate_half convention; tools/probe_fa_offload.py (evidence/fa_offload_probe_v3.json) qnorm0.005884/knorm0.005509/rope0.000209-0.000595/gate_mul0.003900 relative L2; tools/compare_fa_offload.py (evidence/fa_offload_ab_v1.json PASS) offload-vs-host relative L2~0.00389 for 4 steps, step0 vs CPU0.005. Known cumulative KV gap unchanged in both arms.
- Dialog A/B with QWEN3_LN_CPU_LAYERS=30: 8 IDs/text exact (decode 1.128 vs 1.278 TPS, prefill 1.027 vs 1.119 TPS); 64-token run 24 IDs/EOS/text exact in both arms (decode 1.193 vs 1.322 TPS, prefill 1.157 vs 1.209 TPS) on this high-CPU host. No speedup claim; purpose is moving host arithmetic to NPU for low-CPU boards. No default/guard/bitstream change; shared lock with finite wait; no commit/push.
- Host tests/test_fa_offload.py (8 contracts) PASS; verify_gdn_kn.py adds fa_offload_ab and fa_rope_format board steps. Details and commands in GDN_NPU_OFFLOAD_AUDIT.md section 3D and run.txt.

## Wave 13: flush start fence default, audit items 3/4/5 (new uncommitted work)

- Read-only check of engineering5 local copies: QDMA + AUX descriptor start (R65-67 config, R73 start, R64 done fence), only 20us sleep inside completion polling; no 100us per-start host wait and no switch named flush. Our `--start-guard-mode flush` is an architecture-alignment candidate (MMIO readback as posted-write fence), not a ported switch. Changed HAL default to mode2 and CLI default to flush; `--start-guard-mode fixed` keeps the 100us fallback; `--gdn-fast-start` now a compatibility notice. New `tools/probe_start_fence.py` preflight (evidence/start_fence_flush_v1.json PASS). Same-condition 64-token run: fixed/100us decode1.322/prefill1.209 -> flush decode1.754/prefill1.457 TPS, 24 IDs/EOS/text exact.
- Item 3 audit: `c-full-stage`/`c-k-narrow` already fuse conv4+SiLU into one generated graph (no 8192-channel C2H/H2C). A further chain experiment (`c-resident`) failed 8-step board A/B (evidence/gdn_resident_ab_v1.json FAIL) and was removed. Remaining boundaries need HBM reshape/split/stride-broadcast ops which fail in transform.infer_type; vendored dlavm stays unchanged. Item 3 is at the compiler/hardware limit, not claimed complete.
- Item 4: two real candidates, both blocked. (a) `q36_fa_cache_preload` diagnostic + `tools/probe_fa_cache_layout.py` with 5 layouts (one derived from OHBM mvm lowering) -> step1 best 0.8417, not proven. (b) Compiler `qwen36_fa_cumulative.py` generating a 6-step graph with host-managed cumulative cache weights and symbolic cache_len, Demo `runtime/fa_cumulative.py`/`fa_cumulative_io.inc` and `tools/compare_fa_cumulative.py` -> step0 0.94..1.03 for all 5 layouts, proven=false. No CLI switch, RESEARCH_ONLY, known step1 gap ~0.642 unchanged; needs 30b-style per-slot port address-plan evidence.
- Item 5: generated `q36_moe_merge` graph (4 steps: add/activate(sigmoid)/mul/add) exported to `generated_moe_merge/`; `runtime/moe_merge.py`/`moe_merge_io.inc`, `--moe-npu-merge` switch (default off). `tools/compare_moe_merge.py` board A/B PASS (evidence/moe_merge_ab_v2.json, worst rel_l2 0.004595, routes equal). Long run with merge decode1.498/prefill1.440 vs baseline1.754/1.457 TPS; last token differs (。 vs ！) due to 16-segment ACT sigmoid, so not promoted to default.
- `/tmp/vkn_wave13/SUMMARY.json` full board harness PASS for requested scope (new `tests/test_alignment_wave13.py`, moe_merge_ab, fa_cumulative_diagnostic included). No default change to guard docs, no bitstream/driver/system edits, no old-project/remote writes, no commit/push. Details in WAVE13_ALIGNMENT.md.

## Wave 14: 30b per-slot address plans and cache layout measurement (new uncommitted work)

- User authorized copying code from other projects. Read-only evidence gathered from 30b `QGM_BIND_g_*[48]` / `g_s_*[slot]` / `kvcache2hbm_step_8` CSR, engineering5 AUX descriptors, and vendored dlavm `Kvcache2hbmRel` strides; no legacy project was modified.
- Board-measured cache engine layout with new diagnostics: `ch=g*512+p*16+lane`, `g=(h*4+d//32)*128+((d//16)&1)+2*(t//32)`, `p=t%32`, `lane=d%16` (bijective over 2x2048x128); consistent with dlavm head stride16384/line stride4096 and 30b slot strides.
- Item 4 attempted via five paths: old-graph cache preload (step1 best0.6685), new `q36_fa_cumulative` graph with measured layout (step0 FP16 exact but step1 0.737), 30b-style 10 per-slot generated graphs (`script/only_hbm/qwen36_fa_slots.py`, step1 0.700/0.742), batch generated-step scheduling (step1 1.028), step-level localization (`diagnose_fa_steps.py`, divergence from QK step2). All `proven=false`; production bridge restored to `q36_fa_full_bind`, slot graphs diagnostic only via `q36_fa_slot_io`.
- Item 3 remains blocked by dlavm HBM layout ops (`adr.reshape`/`split` fail in infer_type; strides only override CSR strides); no portable layout op in 30b/engineering5.
- Added Compiler `output_fa_slots/` and Demo `runtime/fa_batch.py`, five diagnostic native entries, `tools/compare_fa_slots.py`, `compare_fa_batch.py`, `probe_fa_cache_mapping*.py`, `diagnose_fa_steps.py`; `verify_gdn_kn.py` adds `fa_slots_diagnostic`. Full board harness `/tmp/vkn_wave14/SUMMARY.json` PASS; 8-ID short dialog baseline unchanged. All new paths RESEARCH_ONLY, no default change, no commit/push. Details in WAVE14_ALIGNMENT.md.

## Wave 15: remaining portable GDN alignment items (new uncommitted work)

- Item 2A-4 per-window K padding audit: `kn_zero_witness` now counts 32 B HBM row windows and failed windows; `Q36NativeIO`/`q36_kn_stats`/`FPGA.kn_stats` expose `witness_windows`/`witness_failed_windows`. Board evidence `evidence/kn_window_audit_v1.json` (11264 windows, 0 failed, 8-step bit-exact) and `runs/wave15_kn_witness` (801792 windows, 0 failed; decode1.259 / prefill1.155 TPS with witness explicitly enabled).
- Item 2A-3 non-AUX chunk-prefill accounting: `Decoder` generation tickets + `runtime/ticket_audit.py` per-layer chronology audit + `tools/verify_gdn_tickets.py` (host-only PASS); `run.json`/`KN_REPORT.json` carry `gdn_tickets` (320 tickets, 40 layers, chronology_ok=True). No arithmetic/DMA/scheduling change.
- Item 2A-5 already delivered by wave13 flush default + preflight; `adaptive` remains a failed diagnostic, fixed/100us fallback kept. `verify_gdn_kn.py` adds `ticket_chronology`; `tests/test_gdn_alignment_wave15.py` 4 contracts.
- Full harness `/tmp/vkn_wave15/SUMMARY.json` PASS. Remaining items (2A-1 resident chain, 2A-2 cumulative KV gap, all 2B AUX-bound items, VCS-level acceptance) are hardware/compiler limited per WAVE14_ALIGNMENT.md; no default/guard/bitstream/driver change, no commit/push.

## Wave 16: remove the 100us start guard and simplify the fence (new uncommitted work)

- User asked to delete the 100us logic. Removed `q36_start_guard_us`/`q36_start_guard_mode`, `q36_set_start_guard_*`, `q36_wait_done_clear`, all fixed/adaptive/flush mode branches from `fpga_hal.cpp`; `q36_posted_write_flush` (3 call sites) is now the only start handshake. Removed `FPGA.set_start_guard_*`, CLI `--start-guard-us`/`--start-guard-mode`/`--gdn-fast-start`, and the `optimization` guard fields (replaced by fixed `start_fence=posted_write_readback`).
- Deleted guard-only tools `compare_start_guard.py`, `verify_generate_speed.py`; trimmed guard options from `compare_gdn_dialogs.py` and `verify_gdn_kn.py`; simplified `probe_start_fence.py` to a single-fence preflight. Host contracts now assert the readback fence still exists and no 100us wait/mode switches remain.
- Evidence: `evidence/fence_cleanup_v1.json` (200 launches, worst rel_l2 0.006582), `runs/guard_cleanup_check` (8 IDs/text exact, decode 1.838 / prefill 1.679 TPS), `/tmp/vkn_cleanup/SUMMARY.json` full board harness PASS and `/tmp/vfc_cleanup/SUMMARY.json` host harness PASS.
- Trade-off recorded in WAVE16_GUARD_CLEANUP.md: no software `--start-guard-mode fixed` fallback remains; preflight is the deployment check. Historical wave docs are retained as records but their guard commands are now invalid. No commit/push, no old-project/remote/bitstream changes.

## Wave 17: MoE alignment in the recommended order (new uncommitted work)

- Item 1 per-slot cache verify: `ExpertCache.verify` reads HBM slots back and compares with indexed SSD records byte-for-byte; `--expert-cache-verify-limit N`, `tools/verify_expert_cache.py`. Board evidence `evidence/expert_cache_verify_v1.json`: 32 slots / 53MB / 0 mismatch PASS.
- Item 2 NPU ACT/MUL: Compiler `qwen36_moe_act.py` generates `q36_moe_act_mul.h` (activate(silu)+mul+mul, 8192 channels), exported to `generated_moe_act/`; Demo `moe_act_io.inc`/`moe_act.py`, `--moe-npu-act` (default off), `_expert_products` uses generated graph when enabled. `evidence/moe_act_ab_v1.json` four-layer A/B PASS worst 0.005165 (<1% gate); `runs/moe_act_long_v1` 23 IDs/EOS/text exact vs current baseline, decode1.705/prefill1.561 TPS vs default1.909/1.665. 16-segment ACT is an approximation like 30b `ops->act`, not bit-exact; not default.
- Item 3 exact merge + prefill coverage: `qwen36_moe_merge.py` now `add(add(hidden,routed),mul(shared,scalar))` with host FP32 sigmoid broadcast; `model.py::prefill` uses `merge.apply` per token. `evidence/moe_merge_exact_v1.json` worst 0.000713 (was 0.004595); `runs/moe_merge_exact_long_v1` IDs/EOS/text exact (wave13 last-token 。/！ drift converged), decode1.602/prefill1.424 TPS. Experimental, default unchanged.
- Item 4 routing check: 30b `g_routing_fn[slot]` is a router MVM generated step but `routing_index` is computed on the host from `router_dma().transfer(c2h,...)` logits; `HBM_softmax_MoEGate_test` is a testbench. 30b top8 selection is host-side too, so no top8 device graph needed.
- Item 5 cross-block residency/FAST_MoE check: depends on 48-slot static address plans and old-layout writeback; conflicts with our single-graph runtime bindings and the 8GiB window / AUX-like limits. Not done, deferred to a separate evaluation.
- `/tmp/vkn_wave17/SUMMARY.json` full board harness PASS (new `tests/test_moe_alignment_wave17.py`, `expert_cache_verify`, `moe_act_ab`; existing `moe_merge_ab` and all prior steps). All new switches default off, RESEARCH_ONLY, production_promoted=false; no default/guard/bitstream/driver changes, no commit/push. Details in WAVE17_MOE_ALIGNMENT.md.

## Wave 19: expert I/O breakdown and failed DMA coalescing (new uncommitted work)

- Added per-category DMA timing: `Q36NativeIO` io_tag counters + `q36_io_breakdown`, Python `upload_aligned` expert-upload timing, `FPGA.io_breakdown()`, `run.json` `io_breakdown`, `tools/profile_expert_io.py`, `tests/test_expert_io_wave19.py`. No default-path change.
- Baseline breakdown (`runs/wave19_profile_v2`, wall24.663s, dma_s19.004s): expert_upload 8.001s/42.1% (5.872GB), feature_upload 3.674s, result_read 3.648s, other 2.106s; SSD `read_s` only 0.549s. Corrects the earlier "streaming load" claim: the bottleneck is expert H2C DMA + many small DMA calls, not SSD reads; O_DIRECT/readahead excluded.
- Tried `--expert-dma-coalesce` with batched feature/result helpers on FA native entries; three same-board A/Bs all FAILED (IDs/text diverged, bytes inflated, no valid speedup) because generated graphs assume strided `hbm` input addresses and `q36_graph_io`'s 32-port structure is a hardware constraint. Fully reverted, with anti-reintroduction contracts; evidence in WAVE19_EXPERT_IO.md.
- Full harness `/tmp/vkn_wave19/SUMMARY.json` PASS; default decode 1.901/1.908 TPS unchanged. Next feasible directions: reduce `expert_misses` (cache policy A/B, then global slot pool), or change compiler graph strides before revisiting coalescing. No commit/push.

## Wave 20: cache policy A/B and per-layer slot pool (new uncommitted work)

- `tools/compare_cache_policy.py` six-arm same-board A/B: IDs/text identical, misses 3445-3449 (flat), decode 1.902-2.003 (noise). Policy/horizon tuning is not a speed lever at 86 slots/layer. Per-layer miss distribution 59-172 (3x) motivated the pool.
- Implemented `--expert-cache-pool <plan.json>` (default None): `ExpertPolicy` accepts per-layer slot plan, `ExpertCache` uses cumulative prefixes and a unified staging slot base, `FPGALinear`/`generate.py` pass and record the plan. `tools/build_expert_pool_plan.py` emits `q36-expert-pool-v1` from recorded miss stats (43-128 slots/layer, total 3440 = same HBM budget); `tools/compare_expert_pool.py` A/B; `tests/test_expert_pool_wave20.py` contracts (uniform default unchanged, disjoint addresses).
- Pool A/B PASS with identical IDs/text but misses 3449->3447, upload bytes -0.03%, evictions 285->351, decode 1.924->1.999 (noise). No real gain; kept as RESEARCH_ONLY optional switch, not default.
- `/tmp/vkn_wave20/SUMMARY.json` full harness PASS (one contract initially failed on a wrong example-plan sum, fixed). Conclusion: reducing misses is at the HBM budget limit; remaining directions are compiler-graph stride changes before revisiting DMA coalescing, or expert pack format compression. No commit/push; details in WAVE20_CACHE_POOL.md.

## Wave 21: MTP acceptance diagnosis and fixable items (new uncommitted work)

- Added the requested HBM layout/formula comment above `max_slots` in `runtime/linear.py`.
- Large-sample measurement (`tools/measure_mtp_acceptance.py`, 5 prompts, 231 drafts): acceptance 39.8%, per-rank 52.6%/27.0%, mean length 1.797, vs quantization server 72.6%, 82.8%/62.4%, 2.45 (1168 drafts). First-rank draft already halves, so the issue is MTP single-step hidden quality.
- Exclusions: CPU-dequant MTP vs FPGA INT4 MTP both 35.3% acceptance (MTP arithmetic not the cause); attention device vs cpu 54.5%/42.9% (not an attention-backend fix); FC concat order and zero-centered norm packing match vLLM. Root cause is structural: real INT4 main-model MVM (~13% CPU-vs-FPGA four-layer relative L2) shifts hidden away from the MTP calibration (pseudo-quantized FP) distribution; reaching 72.6% needs recalibrating MTP weights on the quant server with FPGA hidden, not changing Demo thresholds.
- Code changes: `runtime/speculative.py` per-rank stats + `per_rank_acceptance`/`mean_acceptance_length`/`adaptive_steps`; `--mtp-adaptive-steps` (default off; A/B acceptance 54.5->64.7% but decode 1.818->1.761, no speedup, so not default); `runtime/state_checkpoint.py` `DeviceFullAttention` KV snapshot/restore fixes `--mtp-verify batch` crash (IDs/text now match serial but decode only 0.930 TPS, not promoted).
- `/tmp/vkn_wave21/SUMMARY.json` full harness PASS; `tests/test_mtp_optimization_wave21.py` 3 contracts. MTP-on decode 1.818 / prefill 1.711 TPS vs --no-mtp 1.908-2.024, still no speedup. Details in WAVE21_MTP_ACCEPTANCE.md; no commit/push.

## MTP CPU-MVM proposal check (new uncommitted work)

- `tools/compare_mtp_cpu_mvm_large.py` large-sample isolation with fixed FPGA INT4 main model, switching only the MTP layer's projections (CPU FP32 dequant vs FPGA INT4 MVM): acceptance identical 61.5% (per-rank 76.9%/46.2%) on 26 drafts/arm, CPU draft generation 3x slower (2.533s vs 0.820s). Confirms MTP-layer arithmetic is not the acceptance bottleneck; only switching the main model to the server's FP-GEMM numeric path restores 64.7%.
- No `--mtp-cpu-mvm` production switch (no gain, slower). Documented in WAVE21_MTP_ACCEPTANCE.md; full host/board regression unchanged; no commit/push.

## MTP acceptance print and CPU-chain threading (new uncommitted work)

- `generate.py` prints `MTP ACCEPTANCE: rate% (accepted/drafts), mean acceptance length, per-rank` at the end of MTP runs and writes it to PERFORMANCE.txt; verified on the FPGA path (8-token short run printed 100.000% (4/4)).
- `--mtp-cpu-chain` skips `bind_cpu()` single-core affinity; with `OPENBLAS_NUM_THREADS=8` CPU-chain prefill 0.429->0.516 TPS, decode 0.059->0.066 TPS (dequant LRU/single-thread bit expansion dominates, so limited gain). Still a diagnostic path, not a practical inference mode.
- Feasible next steps documented: 用板端 FPGA 硬件 INT4 执行路径产生的 hidden 替换量化脚本里的 FP-GEMM 校准 hidden (only evidence-backed way toward 72.6% acceptance, no Demo inference-code change), or independent large changes (compiler graph strides, expert pack compression). Full harness `/tmp/vkn_mtp_print/SUMMARY.json` PASS; no commit/push.

## MTP B-plan wording correction (new uncommitted work)

User pointed out the quant script already calibrates MTP with a quantized INT4 main model. Verified read-only in `quantize_mtp_vllm_native.py`: calibration `--load-main-quant` -> `inject_quantized_main_weights` (`:1645-1656`, comment says hidden should match on-board), and `quant-mtp` validation injects the same quantized main weights (`:954-957`, raises on failure). So calibration/validation are self-consistent FP-GEMM-executed INT4 weights, explaining 72.6%. The gap is the numeric *execution* path: FP GEMM on dequantized weights vs FPGA hardware INT4 MVM/FP16 reduction (~13% CPU-vs-FPGA four-layer relative L2). The correct B-plan is to replace GPTQ calibration inputs `Xs` with hidden actually produced by the FPGA hardware INT4 path (new export tool + quant-side cooperation), or improve RTL accumulation; not to redo "quantized main model calibration". Docs corrected; no commit/push.

## MTP deep-dive document (new uncommitted work)

- Added `MTP_ACCEPTANCE_DEEP_DIVE.md` (931 lines, 49KB, 25 verbatim code excerpts): hardware primer, server quant-mtp vs NPU MVM implementation with source from the quant script, Demo host/native bridges and engineering6 RTL (MAC/FP20_to_FP16/BN/LN/Softmax), all acceptance/hidden-shift measurements, error accumulation mechanism, disproved attempts, three solution routes with feasibility ratings, reproduction commands and checklist. Written for readers without hardware background; no production code changed, no commit/push.

## Wave 22: 30b-style resident MoE expert chain (new uncommitted work)

- User asked to replace the "one graph -> q36_receive_feature -> Python activation/residual -> upload next graph" pattern with the 30b header style (CSR steps inside .h, intermediates in HBM, fewer HBM<->host transfers); granted Compiler changes.
- Compiler `script/only_hbm/qwen36_moe_resident.py`: generated `output_moe_resident/` with a single 7-step `model_run` (gate/up MVM, SiLU ACT, elementwise mul, binary-scale EW, down MVM), bindings and manifest `q36-moe-resident-v1`, exported to `generated_moe_resident/` via `export_demo.py`. Mainline unchanged (adr -> infer_type -> backend.build -> get_source).
- Demo `runtime/moe_resident_io.inc`: one native entry uploads input, runs count fused chains with intermediates in `MOE_RES_SCRATCH`, reads back only final results. `runtime/moe_resident.py`: exact power-of-two FP16 BN gain/scale planes reproduce `FPGALinear._scaled` semantics; ACT uses `table('silu','optimal')` (secant table made one prompt diverge). `FPGALinear.expert_batch` switches only decode calls (count<=9, common_input); prefill unchanged. CLI `--moe-resident-chain` default ON with `--no-moe-resident-chain` fallback.
- Board A/B: single-chain rel L2 0.6-1.2%, launches 36->72; intro prompt decode 1.928->2.041 TPS, prefill 1.697->1.729, dma_calls 660024->631833, dma_s 18.659->17.912, IDs/text exact. Second prompt exact with optimal ACT (2.045 TPS); MTP enabled exact (1.745->1.755). Full harness `/tmp/vkn_wave22/SUMMARY.json` PASS, `tests/test_moe_resident_wave22.py` 5 contracts.
- Limits: decode expert chain only, fixed SCALE_EXP=8, manifest RESEARCH_ONLY, no >128-token/multi-board acceptance, deployment needs `generated_moe_resident/`. Details WAVE22_RESIDENT_CHAIN.md; no commit/push.

## Wave 25: two speedup attempts rejected, code reverted (documentation only)

- 7->6 step expert chain (merge scale EW into exact power-of-two up_bn gain): launches 72->63, single-chain error unchanged, IDs/text exact, but three paired rounds showed mean decode equal (off 1.983 vs on 1.982) and slightly higher dma_bytes. Reverted.
- Small-prefill (count<=9) resident chain: three paired rounds, DMA -64 calls, decode/prefill means flat, but IDs/text diverged in all three rounds. Reverted; `--moe-resident-prefill` semantics restored to HEAD.
- Code now byte-identical to the user's committed HEAD; only `WAVE25_SCALE_MERGE_FAILURE.md` added. Conclusion: with the current bitstream/8GiB window/16.89GiB weights and backend.build mainline, host-side movement/start count optimization is exhausted; further gains need RTL multi-step starts / FP20 passthrough, expert pack format compression, or (low value) LN->projection fusion. No commit/push.

## Wave 26: C++ FP32 GDN default and kernel scratch reuse (new uncommitted work)

- Only Compiler/Demo editable; all other projects read-only. Focused on the remaining in-project CPU hotspot: scheme-A GDN (`cpu_math_s` ~2.4s/24.6s wall). `--gdn-backend cpp` (same FP32 math, `runtime/cpu_kernels.cpp`) was historically unproven end-to-end; three same-board paired rounds vs numpy: decode mean 1.984->2.065 TPS (+4.1%), prefill 1.701->1.772, `cpu_math_s` 2.417->1.608 (-33%), IDs/text exact in all rounds. Set CLI default to `cpp`, keep numpy fallback; moved three per-step heap scratch vectors into `GDNState` for reuse (no numeric change). MTP-default smoke PASS. Contract `tests/test_gdn_cpp_default_wave26.py`; details WAVE26_CPP_GDN.md. GDN stays CPU FP32 (not device C-family), no threshold relaxation, no commit/push.

## Wave 27: C++ GDN micro-optimization (new uncommitted work)

- Kept the verified cpp default. Tried OpenMP over independent GDN heads (no FP32 rounding change): 1 vs 4 threads made decode 2.046->1.613, cpu_math_s 1.629->2.363 (thread-team overhead + wider affinity hurting MMIO/DMA); fully reverted to HEAD.
- Kept `-march=native` on `cpu_kernels.so` only (`-ffp-contract=off` retained; target machine rebuilds locally). Three paired build-alternating rounds: IDs/text exact, cpu_math_s mean 1.614->1.588 (-1.6%), decode mean 2.045->2.051 (+0.3%, within noise). Free same-precision micro-opt, no claimed end-to-end speedup.
- Contracts `tests/test_march_native_wave27.py` registered in the harness; details WAVE27_MICRO_OPT.md. Host arithmetic tuning exhausted; next topic is pure-NPU GDN per user. No commit/push.

## Wave 29: Compiler-derived router feature reuse in the expert chain (new uncommitted work)

- B-tier joint work: found that router MVM (`qwen36_linear_2048_256`) stages the scaled 2048-lane hidden at `runtime0`, then `MoeResident.apply` uploads the identical rows again to `MOE_RES_INPUT`. Compiler `script/only_hbm/qwen36_feature_reuse.py` derives the address from the standard backend.build manifest and emits `generated_feature_reuse/`; Demo HAL binds the 7-step chain to that device-resident feature and skips the duplicate upload (address checks in compiler manifest, HAL and Python).
- No arithmetic change: BN/scale planes, LUT, 7 steps, readback identical. CLI `--moe-resident-reuse` default ON with `--no-` fallback.
- Three paired rounds: decode mean 2.069->2.164 TPS (+4.6%), IDs/text exact, dma_calls -28160 every round (=880 chains x 32 ports), dma_s -0.465s in the probe round; prefill flat. MTP/second-prompt smoke IDs/text/acceptance identical (37.5%). Contracts `tests/test_feature_reuse_wave29.py`; details WAVE29_FEATURE_REUSE.md. No commit/push.

## Wave 32: native resident-MoE plane construction (new uncommitted work)

- After reverting wave30/31, re-measured the pure-NPU arm on HEAD: `c-k-narrow --no-mtp` decode 1.325 vs wave28 1.285, i.e. wave29's router-feature reuse already benefits the NPU arm (D2 done).
- Biggest software-removable host cost: `experts.resident_chain@decode` self ~1.18 s (1160 calls) building 32-port BN/scale planes and 72 graph bindings in Python. Added `q36_moe_resident_fast_io` in `runtime/moe_resident_io.inc` (shared `q36_moe_resident_run` helper), C++ builds bit-identical planes from 3 weight addresses/expert + factors; opt-in `--moe-resident-fast` default OFF, python reference kept for exactness A/B.
- Found and fixed a heap overflow in the first implementation (reserved one port's plane but wrote 32 -> `double free or corruption`); all pre-fix A/B data discarded, per-port fill+transfer now matches reserve.
- Three paired NPU rounds: decode 1.337->1.362 (+1.9%), resident self -1.0 s/run, IDs/text exact; cpp path 2.167->2.162 (flat), IDs/text exact; cache policy sweep no gain. Kept as opt-in (below 2% server threshold, but reduces host CPU work that matters on low-end boards). Contracts `tests/test_moe_fast_wave32.py`; details WAVE32_NATIVE_MOE_PLANES.md. No commit/push; Compiler and hardware untouched.
