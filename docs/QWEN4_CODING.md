# Qwen4 IQ4 coding experiments on SM89

This branch includes [Seppia main `df833db`](https://github.com/sfumato-ai/seppia/commit/df833db2a4e416a7a6d2bf4391ae23c2732a1a23). All experimental switches default to off. They require no GGUF conversion or API changes. The measured [SM89 build](https://github.com/harryzhou2000/seppia/commit/cc7301875669f8c4f7e547fe7c2b65e4b10bf5ec) reached 154/164 on greedy HumanEval with the three arithmetic settings below and plain DFlash2. Upstream and the disabled fork both reached 151/164.

[RTX 4080 results](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-4080.md) · [Numerical checks](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-4080-numerics.md) · [Kernel profiles](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-coding-kernels.md) · [Reproduction](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-4080-reproduction.md)

For cached Django on the modified 32 GiB RTX 4080, use plain DFlash2 and keep experts resident if they fit. Under the 16 GiB software ceiling, prefer growing KV unless you need a full reservation at startup. The [previous comparison](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-coding.md) covers the original branch base and 512K runs. Guarded [FullTree](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce) remains a separate 157/164 option.

| Matched Django continuation | Main → Fast, 32K | Main → Fast, 64K | Paired decode gain, 32K / 64K |
|---|---:|---:|---:|
| Resident experts | 374.8 → 380.7 tok/s | 387.6 → 394.1 tok/s | +1.6% / +1.6% |
| Growing KV, 16 GiB software limit | 313.0 → 346.6 tok/s | 322.3 → 349.2 tok/s | +10.7% / +8.2% |

Each prompt adds 8,205 tokens to its cached prefix. Each cell summarizes three processes per build with the same 4,096 continuation IDs. The capped runs saved 1.27 / 0.95 seconds including time to first token. Live replies vary in length, repetition and work per token. In particular, the resident 64K greedy reply needed more verification rounds and decoded 10.4% slower than main.

With growing KV and the 16 GiB software limit, Fast reached 286.1 / 290.5 tok/s on temperature-one replies, a paired gain of 4.7% / 7.7% over main on three seeds. All these replies used their full output allowance on reasoning. The fork reproduced the resident fork's text and acceptance counts for the common seeds. Peak board use was 15,062 MiB during the capped single-request coding tests.

## What to run

Use the Qwen4-35B-A3B Unsloth UD-IQ4_XS GGUF and both shards. Gate and up experts must be IQ4_XS and down experts Q4_K for the staging experiment. The GPU reads the IQ4_NL Engram table from pinned host RAM. The ordinary token embedding also uses GPU-accessible host memory. A separate CPU expert worker is unnecessary. Offloading every expert layer needs another 16.70 GiB of pinned host memory in this configuration.

Start a fresh PowerShell session for each comparison, with the [benchmark repository](https://github.com/harryzhou2000/Qwen4-cpp) as the working directory. Set `$server` to the ordinary Release SM89 executable from this branch. The relative paths assume the benchmark repository's model layout and the five-layer DFlash2 directory. HumanEval uses one nearly deterministic greedy pass with thinking off. The live coding benchmark also tests high thinking effort with temperature 1, top-k 20, top-p 0.95 and no penalties. Seven proposed nodes and the anchor occupy eight target rows.

The [download script](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/scripts/download_model.py) accepts separate `iq4`, `dflash2` and `tokenizer` packs. Pass `--verify` to compare local files with the pinned revisions. Here `draft=int8` selects the loader policy. These dimensions also use group-32 INT4 for the draft attention output and MLP projections, plus a compact Q4 draft head. The target head remains Q6_K.

~~~powershell
$server = 'C:/bench/seppia/build/sm89/seppia.exe'
$model = 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$common = @('serve', $model, '--embed-host', '--quant', 'dense=bf16,kv=fp8,draft=int8',
            '--drafter', 'dflash2', '--draft-tokens', '7', '--drafter-path', 'models/dflash2')
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:SEPPIA_PLE_PREFAULT = '1'
$env:SEPPIA_KV_HOST_BUDGET = 'off'
~~~

### Arithmetic settings for the accuracy and repeatability tests

For the tested arithmetic, set these before either placement below. To compare with unmodified main, start with the common setup alone. Each variable is independent.

~~~powershell
$env:SEPPIA_QWEN4_GDN_SINGLE_STAGE = '1'
$env:SEPPIA_QWEN4_ORDERED_SPARSE = 'grouped'
$env:SEPPIA_QWEN4_HC_FOUR_WARPS = '1'
~~~

* `GDN_SINGLE_STAGE` requests zero WY workspace and selects the existing one-stage Gated DeltaNet prefill. With ordered grouping and the upstream eight-warp reduction below, the score was 153/164. Changing only the reduction to four warps gained tasks 81 and 108 and lost 129. With hybrid drafting the optimized configuration scored 151. Each score describes one nearly deterministic run.
* `ORDERED_SPARSE=grouped` keeps four neighboring queries together for FP8 sparse attention. A lower block ID wins a hash collision. Equal IDs merge their query masks atomically. Each warp gets a fixed output range for the shared blocks and for each query's private blocks. These operations happen inside the existing prefill launch. The indexer, KV precision, dense attention and decode are unchanged. Other KV formats and unsupported group geometries are rejected.
* `ORDERED_SPARSE=1` selects the earlier per-query implementation. It loads common KV blocks separately for each query. Both ordered schedules aim for repeatability on a given build. They use different reduction orders, so their BF16 outputs can differ. Leaving the variable unset selects the upstream schedule.
* `HC_FOUR_WARPS` selects four warps per tile for multi-row Q8_0 hyper-connection SiLU projections, including the head. It requires SM89 and the prepared Q8_0 S8TC layouts. The one-row dispatch and split heuristic are unchanged. It changes how partial sums are grouped, which can change BF16 rounding. Four warps with stock prefill alone scored 151. The [paired results](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-4080-hc-accuracy.csv) compare both widths on the same executable.
* Each combination of GDN, sparse and HC arithmetic settings has a separate parked-cache fingerprint. Expect a cold start after changing any of them. The three speed switches below reuse the checkpoint for the same arithmetic policy.

### Resident experts

Set these three switches after the common setup and arithmetic settings. Run the last command only if the experts fit. For a 16 GiB budget, skip that command and continue to [host-backed experts](#host-backed-experts). The 536,576 token limit leaves room for 8,205 new tokens and 4,053 generated tokens after the benchmark's 524,310-token prime, with eight spare positions.

~~~powershell
$env:SEPPIA_QWEN4_FIXED_EIGHT = '1'
$env:SEPPIA_QWEN4_HC_EIGHT = '1'
$env:SEPPIA_QWEN4_TREE_IO = 'direct'
& $server @common --ctx 536576 --vram-budget auto
~~~

* `FIXED_EIGHT` uses fixed dimensions in the prepared Q5_K and Q8_0 S8TC kernels. `HC_EIGHT` specializes the eight-row hyper-connection SiLU and gated mixing kernels. The eight in both names refers to verification rows. The launch can use either four or eight warps per tile. Within each width the fixed shape preserves the reduction order.
* `TREE_IO=direct` lets greedy and sampled top-k tree verification write the decision and emitted tokens into mapped pinned host memory. Both skip two small downloads. The GPU keeps the commit path in device memory. The CPU still waits for completion, checks the stop condition and manages the next round. The `packed` control additionally combines two uploads for greedy verification and needs GPU-accessible n-gram history. Sampling keeps the original RNG counter, proposal ranking and input transfers.

### Parking independent conversations in host RAM

With eight similar 64K prompts, a larger prompt snapshot can displace another client even when all eight would fit by total bytes. To leave growth room within a fixed pinned host allocation, replace the common parking setting with the following before starting the server.

~~~powershell
$env:SEPPIA_KV_HOST_BUDGET = '7168mb'
$env:SEPPIA_KV_HOST_MIN_SLOT_MIB = '832'
~~~

The [eight-client experiment](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-4080-parking.md) grew from 734.24 to 816.87 MiB per prefix. Eight 832 MiB slots occupy 6.5 GiB of the 7 GiB allocation. The minimum is a whole number of MiB, must fit the actual pinned budget, and defaults to zero. The store reserves the larger of the payload and the minimum for each nonempty entry. Copies and disk spills use the actual payload. Disabled host parking and disk-only parking ignore the option.

This is a workload-specific memory tradeoff. Many short sessions can fill a cache sooner with the minimum enabled. A longer continuation may outgrow its slot. The setting does not change checkpoint locations, model fingerprints or numerical results on a hit. Extra RAM for parked conversations is independent of host-resident model weights.

### Host-backed experts

Keep the three resident switches above and add the following. The offsets are a fixed example calibrated on the first 256 verification rounds of a 32K Django continuation. Leave `SEPPIA_QWEN4_MOE_BIAS` unset for uniform layers. Setting only part of the vector is invalid.

~~~powershell
$env:SEPPIA_QWEN4_MOE_FREQUENCY = '1'
$env:SEPPIA_QWEN4_MOE_OVERLAP = 'stage'
$env:SEPPIA_QWEN4_MOE_BIAS = '64,16,32,0,16,0,-16,-16,0,0,-16,-16,0,0,48,-16,-16,0,48,-16,-16,0,0,0,-16,-16,16,-16,0,-16,0,-16,-16,-16,0,0,-16,-16,16,16'
$env:SEPPIA_PREFILL_CHUNK = '4096'
$env:SEPPIA_QWEN4_PREFILL_PIPELINE = '1'
~~~

Choose one memory policy per process. For the capped upstream baseline, keep the common setup and `SEPPIA_PREFILL_CHUNK=4096`, omit the experimental switches and use the same server arguments.

* **Fixed capacity.** Preallocate the KV cache. Use `81920` if an 80K total context is enough. Reserving the full context leaves fewer expert slots from the beginning.

~~~powershell
& $server @common --ctx 536576 --vram-budget 14848mb --no-kv-grow
~~~

* **Growing capacity.** With CUDA VMM, let context claim pages from the expert cache as needed. Keep KV growth enabled.

~~~powershell
$env:SEPPIA_QWEN4_MOE_ELASTIC = '1'
& $server @common --ctx 536576 --vram-budget 14848mb
~~~

The budget is a placement input. On the test board we also sampled total board memory and rejected runs exceeding 16,384 MiB. Neither the planner nor the elastic policy limits other processes, context overhead or driver allocations. Use an explicit budget that leaves headroom on your system.

### Prefill with host-backed experts

The last two settings in the host-backed example apply to SM89 Qwen4-35B with FP8 KV and GPU access to the pinned n-gram table. The measured SM89 profile picked 2,048 rows without an override. A larger cap reduces the number of times an offloaded expert may have to cross PCIe during a long prefill.

* Main now supports `SEPPIA_PREFILL_CHUNK` directly. The capped comparison uses 4,096 rows on both builds. Check for a clamp in the startup log. The fork reports the extra workspace as `qwen4: wide prefill chunk=… scratch=…`. The earlier `SEPPIA_QWEN4_WIDE_PREFILL=1` experiment requires a specific larger chunk, rejects a clamp and adds a separate fingerprint. It is unnecessary for native chunk selection. Larger batches may change numerical results even with greedy sampling. In this study 4,096 and 8,192 preserved the two plain DFlash2 streams. Unusual multiples of 128 such as 2,176, 4,224 and 8,320 changed the answers.
* `PREFILL_PIPELINE` works separately on cached IQ4_XS gate/up and Q4_K down weights. For at least 512 rows it alternates two buffers of up to 32 experts. The auxiliary stream stages a missing group while the main stream runs the cached group or the previous batch. Each direction uses a stream event. There is no new host wait inside the loop. The scratch allocator accounts for both buffers. Smaller batches retain the serial path.
* A chat request may contain a checkpoint before the generation prompt. For the benchmark's 8,205 new tokens the server first processes 8,201 tokens and saves the checkpoint. A four-token prompt follows. Even a cap of 8,320 cannot combine those two segments.

### How the cache works

* **Eviction.** The GPU protects all experts needed by the current batch. A decaying 32-bit frequency counter and the age of the last request rank the remaining slots. An expert appearing in multiple rows receives one increment. New counters occupy 40 KiB across the 40 layers. The router's selections and weight data stay intact.
* **Overlap.** `1` overlaps the two transfer planes with shared and routed computation. `split` partitions hit and miss routes on the device so cached gate and up projections can run before missing weights arrive. `stage` also computes cached down terms for eight-row batches. It uses 512 KiB of measured FP32 scratch and merges the terms in the original compact expert and warp order. Branch-local ordering is incompatible with staging.
* **Layer offsets.** `BIAS` needs one signed integer per layer, equal expert sizes and a zero sum. This model requires 64 to 255 slots per cached layer. Load fails if the new layout would map more expert pages. Use either fixed KV or bounded growth.
* **Growth.** `ELASTIC` needs VMM, an explicit VRAM budget, every expert layer cached and no manual MoE host override. It records the initial total of mapped KV, sparse index and expert pages. Before growing KV it reclaims the same number of slots from each layer until the new pages fit. It also respects physical free-memory headroom. When requests reset to a shorter prefix the engine can restore slots within the same limit. Look for `qwen4: elastic ctx=… slots=… kv=… mapped=… limit=…` in the log. Sizes are bytes and `slots` is the layer mean. A configuration that cannot grow at the slot floor fails explicitly.

## Other experiments

* `SEPPIA_QWEN4_TREE_RANK=1.25,0.95,4` sets the greedy proposal temperature, depth decay and maximum width. These are the default values. The target sampler remains greedy. Changing the tree can change numerical results when verification batches differ.
* [Hybrid controls](QWEN4_HYBRID.md) cover suffix drafting and branch-local arithmetic. `SEPPIA_DFLASH2_COPY=narrow` and `probe` are additional hybrid controls. Both fell below the 154/164 gate. Leave the copy policy unset for the main measurements.

For clients that explicitly send a positive temperature with top-k 1, `SEPPIA_QWEN4_GREEDY_TOP1=1` is an independent workaround. It sends those requests through greedy selection in both ordinary and speculative decode. In the short Q6_K head test this restored the greedy answer. Leave it unset for the recorded performance and HumanEval configurations.

## Verification

Use the build and test setup in [DEVELOPMENT.md](DEVELOPMENT.md). After building the test targets, run the following from the source root.

~~~powershell
python scripts/perf_lint.py --strict
ctest --test-dir build/sm89 -L cpu --output-on-failure
ctest --test-dir build/sm89 --output-on-failure -R '^(tier_disk_pinned|models_logprob_capture_gpu|dflash2_kernels|kernels_head_sample|kernels_pruned_unembed|kernels_dense_gemv|kernels_moe_cache|kernels_moe_experts|nn_moe_prefill|kernels_pdl_graph|nn_primitives|kernels_gqa_qsa|kernels_gdn|kernels_qwen4_vision)$'
foreach ($tool in 'memcheck', 'synccheck') {
    compute-sanitizer --error-exitcode 9 --tool $tool --kernel-name kns=gqa_prefill_sparse_tc_kernel build/sm89/test_kernels_gqa_qsa.exe
    if ($LASTEXITCODE) { throw "Failed $tool" }
}
$attention = 'build/sm89/CMakeFiles/seppia_kernels_attn.dir/src/kernels/attn/gqa_prefill.cu.obj'
$symbols = cuobjdump --dump-resource-usage -arch sm_89 $attention
$ordered = [regex]::Matches(($symbols -join "`n"), 'gqa_prefill_sparse_grouped_tc_kernel\S*GqaKvKindE1\S+ELb0ELb1EEE')
if ($ordered.Count -ne 1) { throw 'Identify the FP8 ordered instantiation for this build' }
$filter = 'kns=' + $ordered[0].Value
foreach ($tool in 'memcheck', 'synccheck', 'racecheck') {
    $limit = @()
    if ($tool -eq 'racecheck') { $limit = @('--launch-count', '1') }
    compute-sanitizer --error-exitcode 9 --tool $tool --kernel-name $filter @limit build/sm89/test_kernels_gqa_qsa.exe --collisions
    if ($LASTEXITCODE) { throw "Failed grouped $tool" }
}
$objects = Get-ChildItem 'build/sm89/CMakeFiles/seppia_kernels_*.dir/src/kernels/*/*.cu.obj' |
    Where-Object { $_.Name -in 'gqa_prefill.cu.obj','gemv.cu.obj','s8tc.cu.obj','cache.cu.obj','down.cu.obj' } |
    Select-Object -ExpandProperty FullName
$objects += (Get-Item 'build/sm89/CMakeFiles/seppia_kernels_gdn.dir/src/kernels/gdn/prefill.cu.obj').FullName
if ($objects.Count -ne 6) { throw 'Check the build directory and object names' }
python scripts/check_spills.py --strict-hot --jobs 1 @objects
~~~

The tests cover parameter validation, budget arithmetic, slot growth and shrinkage, duplicate routes, hit and miss partitioning and numerical parity. The staged tests poison inactive activations and check the output for all hits, no hits and mixed routes. The prefill test compares resident, serial and overlapped IQ4_XS/Q4_K output bits, including partial and empty groups. Serve with the controls unset to check default behavior. Use the benchmark's isolated forced-token executable only to measure matched continuations.

The sparse collision fixture exercises wraparound probes, overlapping query masks, out-of-order IDs and short final groups. It checks eager and captured launches against a separate decode calculation. The sanitizer commands select the ordered FP8 instantiation in the measured CUDA 13.5 SM89 build. They limit racecheck to its first collision launch. Check the tool's kernel-match and error summaries on other compilers.

On native Windows with the CUDA 13.5 toolkit, `cc73018` passed strict performance lint, 38 CPU tests and all 14 GPU tests above. The unmodified `df833db` build passed 38 CPU and 12 selected GPU tests. The fork's dense test checks the captured kernel, grid and block dimensions, poisoned outputs, 256- and 260-output projections and both reduction widths. The strict style scanner still reports the same 37 findings in 22 files as upstream. The six SM89 objects above contained 5,723 kernel entries on the fork and 5,699 on main, with zero reported stack bytes, local bytes or local load/store instructions.

The earlier [`17d4bc3` comparison](https://github.com/harryzhou2000/seppia/commit/17d4bc39260bbb04cb35a129b06c0e489593073b) matched all 73,616 SM89 instructions across the 31 existing attention prefill functions. The extra FP8 grouped kernel compiled to 2,816 instructions using 164 registers per thread. Compute Sanitizer reported zero errors under memcheck and synccheck in the per-query and ordered grouped checks. The one-launch racecheck reported no hazards.

With all experiments disabled, the fork reproduced all 164 resident HumanEval responses from main. With both prefill controls enabled, the three speed switches reproduced all 164 responses from the same binary without the speed switches at each reduction width. Long greedy outputs can vary on main itself. Compare the logged proposal rounds as well as the stream hashes. The 16 GiB limit is software-enforced on a larger physical board. Other architectures, toolkit versions and model families need their own verification.
