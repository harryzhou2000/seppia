# Qwen4 IQ4 coding experiments on SM89

This branch starts from [Seppia main 80587d0](https://github.com/sfumato-ai/seppia/commit/80587d00cd27459cfc9cb71cd83437133e5ad1a9). The experimental switches default to off. They do not change GGUFs, the OpenAI request format or the normal DFlash2 proposal distribution. Settings that change proposals or prompt numerics are listed separately.

[Measurements and limits](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-coding.md) · [Kernel profiles](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-coding-kernels.md) · [Reproduction](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-coding-reproduction.md)

For one cached Django request, use plain DFlash2 with resident experts if they fit. On the modified 32 GiB RTX 4080, the first three switches below raised live decode from 352.8 to 358.5 tok/s at 32K and 384.4 to 391.0 tok/s at 64K. The 32K timing ranges overlap. With a software 16 GiB ceiling and growing KV, the combined settings reached 329.1 and 353.3 tok/s. These are medians at [`5667d3a`](https://github.com/harryzhou2000/seppia/commit/5667d3a80ce695b3bda644287503c928add8a24b) with 8,205 new input tokens, 4,096 generated tokens and the standard 2,048-row prefill cap. They reproduce upstream plain's replies and 154/164 greedy HumanEval. The [separate guarded FullTree path](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce) remains available at 157/164.

## What to run

Use the Qwen4-35B-A3B Unsloth UD-IQ4_XS GGUF and both shards. Gate and up experts must be IQ4_XS and down experts Q4_K for the staging experiment. The GPU reads the IQ4_NL Engram table from pinned host RAM. The ordinary token embedding also uses GPU-accessible host memory. A separate CPU expert worker is unnecessary. Offloading every expert layer needs another 16.70 GiB of pinned host memory in this configuration.

Start a fresh PowerShell session for each comparison, with the [benchmark repository](https://github.com/harryzhou2000/Qwen4-cpp) as the working directory. Set `$server` to the ordinary Release SM89 executable from this branch. The relative paths assume the benchmark repository's model layout and the five-layer DFlash2 directory. Sampling in the benchmark is greedy with no penalties. Seven proposed nodes and the anchor occupy eight target rows.

~~~powershell
$server = 'C:/bench/seppia/build/sm89/seppia.exe'
$model = 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$common = @('serve', $model, '--embed-host', '--quant', 'dense=bf16,kv=fp8,draft=int8',
            '--drafter', 'dflash2', '--draft-tokens', '7', '--drafter-path', 'models/dflash2')
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:SEPPIA_PLE_PREFAULT = '1'
$env:SEPPIA_KV_HOST_BUDGET = 'off'
~~~

### Resident experts

Set these three switches after the common setup. Run the last command only if the experts fit. For host-backed experts, skip that command and continue to the next section. The 536,576 token limit leaves room for 8,205 new tokens and 4,053 generated tokens after the benchmark's 524,310-token prime, with eight spare positions.

~~~powershell
$env:SEPPIA_QWEN4_FIXED_EIGHT = '1'
$env:SEPPIA_QWEN4_HC_EIGHT = '1'
$env:SEPPIA_QWEN4_TREE_IO = 'direct'
& $server @common --ctx 536576 --vram-budget auto
~~~

* `FIXED_EIGHT` uses fixed dimensions in the prepared Q5_K and Q8_0 S8TC kernels. `HC_EIGHT` specializes the hyper-connection SiLU and gated mixing kernels. The integer tensor-core and reduction paths retain their original summation order.
* `TREE_IO=direct` lets greedy and sampled top-k tree verification write the decision and emitted tokens into mapped pinned host memory. Both skip two small downloads. The GPU keeps the commit path in device memory. The CPU still waits for completion, checks the stop condition and manages the next round. The `packed` control additionally combines two uploads for greedy verification and needs GPU-accessible n-gram history. Sampling keeps the original RNG counter, proposal ranking and input transfers.

### Host-backed experts

Keep the three resident switches above and add the following. The offsets are a fixed example calibrated on the first 256 verification rounds of a 32K Django continuation. Leave `SEPPIA_QWEN4_MOE_BIAS` unset for uniform layers. Setting only part of the vector is invalid.

~~~powershell
$env:SEPPIA_QWEN4_MOE_FREQUENCY = '1'
$env:SEPPIA_QWEN4_MOE_OVERLAP = 'stage'
$env:SEPPIA_QWEN4_MOE_BIAS = '64,16,32,0,16,0,-16,-16,0,0,-16,-16,0,0,48,-16,-16,0,48,-16,-16,0,0,0,-16,-16,16,-16,0,-16,0,-16,-16,-16,0,0,-16,-16,16,16'
~~~

Choose one memory policy per process.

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

For SM89 Qwen4-35B with FP8 KV and GPU access to the pinned n-gram table, add these variables **before starting the server**. The default Qwen4 batch cap is 2,048. A larger cap reduces the number of times an offloaded expert may have to cross PCIe during a long prefill.

~~~powershell
$env:SEPPIA_QWEN4_WIDE_PREFILL = '1'
$env:SEPPIA_PREFILL_CHUNK = '8192'
$env:SEPPIA_QWEN4_PREFILL_PIPELINE = '1'
~~~

* The first two controls work together. Use 4,096 if memory is tight. The wider batches increase the measured scratch requirement, printed as `qwen4: wide prefill chunk=… scratch=…`. Changing the limit changes the checkpoint fingerprint. Larger batches may change numerical results even with greedy sampling. In this study 4,096 and 8,192 preserved the two plain DFlash2 streams. Unusual multiples of 128 such as 2,176, 4,224 and 8,320 changed the answers.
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

## Verification

Use the build and test setup in [DEVELOPMENT.md](DEVELOPMENT.md). After building the test targets, run the following from the source root.

~~~powershell
python scripts/perf_lint.py --strict
ctest --test-dir build/sm89 -L cpu --output-on-failure
ctest --test-dir build/sm89 --output-on-failure -R '^(kernels_dense_gemv|kernels_moe_cache|kernels_moe_experts|kernels_head_sample|kernels_pruned_unembed|dflash2_kernels|nn_moe_prefill)$'
~~~

The tests cover parameter validation, budget arithmetic, slot growth and shrinkage, duplicate routes, hit and miss partitioning and numerical parity. The staged tests poison inactive activations and check the output for all hits, no hits and mixed routes. The prefill test compares resident, serial and overlapped IQ4_XS/Q4_K output bits, including partial and empty groups. Serve with the controls unset to check default behavior. Use the benchmark's isolated forced-token executable only to measure matched continuations.

On the Windows SM89 build of [`207135d`](https://github.com/harryzhou2000/seppia/commit/207135ddba83101967d364be9e6698c5b7a94ea4), strict performance lint, 37 CPU tests and the seven focused GPU tests above passed. Compute Sanitizer reported zero errors with `memcheck` and `synccheck` on `test_nn_moe_prefill`. With the experimental controls unset, both `5667d3a` and `207135d` reproduced the corresponding upstream plain and hybrid HumanEval digests and the two live Django replies with resident experts and fixed 536,576-position KV under the 16 GiB ceiling. Other models, multiple users, non-greedy sampling and unaffected GPU architectures were outside this performance study.
