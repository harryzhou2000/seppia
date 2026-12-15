# Qwen4 packed expert experiments on SM89

This branch integrates selected [coding experiments](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-hybrid) on [Seppia b144227](https://github.com/sfumato-ai/seppia/commit/b1442270268de1f419895c15f7dd8edd03e02ba9). The switches below are opt-in. Upstream still repacks compatible experts into S8TC at load time. Keep the original GGUF shards. [Guarded FullTree](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce) stays on its own branch.

## Baseline

Build for SM89 following [DEVELOPMENT.md](DEVELOPMENT.md). Start with an environment free of other Seppia overrides. Run from the directory containing the model files.

~~~powershell
$server = 'C:/bench/seppia/build/sm89/seppia.exe'
$model = 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$common = @('serve', $model, '--embed-host', '--quant', 'dense=bf16,kv=fp8,draft=int8',
            '--drafter', 'dflash2', '--draft-tokens', '7', '--drafter-path', 'models/dflash2')
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:SEPPIA_PLE_PREFAULT = '1'
$env:SEPPIA_KV_HOST_BUDGET = 'off'
& $server @common --ctx 536576 --vram-budget auto
~~~

This is the resident reference on a modified 32 GiB RTX 4080. The n-gram table remains in pinned host memory. Host parking is disabled. The context limit leaves room for a 524,310-token prefix, 8,205 fresh tokens and 4,053 generated tokens with eight positions left over. The measured extensions use shorter prefixes and a 4,096-token allowance.

## Measured settings

The [RTX 4080 comparison](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-4080-packed.md) uses the [measured implementation](https://github.com/harryzhou2000/seppia/commit/d717334e7f50fa70a7faf5e9e254408e2bec55d8). Both the resident and growing-KV selections reproduced all 164 upstream greedy HumanEval responses, with 153 passes. This is a single run per setting with speculation enabled. The [benchmark instructions](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-4080-reproduction.md#packed-expert-comparison) cover replay and live sampling.

Start in a fresh PowerShell session with the baseline variables above. For resident experts, set these three switches before starting the server. This is the `speed` row.

~~~powershell
$env:SEPPIA_QWEN4_FIXED_EIGHT = '1'
$env:SEPPIA_QWEN4_HC_EIGHT = '1'
$env:SEPPIA_QWEN4_TREE_IO = 'direct'
& $server @common --ctx 536576 --vram-budget auto
~~~

For the constrained growing-KV `spipe` row, keep the three switches and add the following. The 40 offsets come from [the original route cost table](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-coding-costs.csv). They are specific to this model and were measured on coding input. They can be omitted to test uniform slots on a different workload.

~~~powershell
$env:SEPPIA_PREFILL_CHUNK = '4096'
$env:SEPPIA_QWEN4_MOE_ELASTIC = '1'
$env:SEPPIA_QWEN4_MOE_FREQUENCY = '1'
$env:SEPPIA_QWEN4_MOE_BIAS = '64,16,32,0,16,0,-16,-16,0,0,-16,-16,0,0,48,-16,-16,0,48,-16,-16,0,0,0,-16,-16,16,-16,0,-16,0,-16,-16,-16,0,0,-16,-16,16,16'
$env:SEPPIA_QWEN4_MOE_OVERLAP = 'split'
$env:SEPPIA_QWEN4_PREFILL_PIPELINE = '1'
& $server @common --ctx 536576 --vram-budget 14848mb
~~~

For fixed KV, unset `SEPPIA_QWEN4_MOE_ELASTIC` and add `--no-kv-grow`. Check host memory and Windows commit headroom as well as VRAM. These constrained runs pin 16.70 GiB of packed experts plus 10.73 GiB for n-grams in host memory. The 16 GiB ceiling was checked by sampling total board use on a 32 GiB card. Check the observed peak on your own system.

## Controls

Prefix each name in the table with `SEPPIA_QWEN4_`. Restart the server between configurations.

| Setting | Effect |
|---|---|
| `GDN_SINGLE_STAGE=1` | Select single-stage Gated DeltaNet prefill by omitting WY scratch. |
| `ORDERED_SPARSE=grouped` | Use ordered FP8 sparse prefill in groups of four queries. The value `1` selects the per-query implementation. |
| `HC_FOUR_WARPS=1` | Change Q8_0 hyper-connection down reductions to four warps. |
| `TREE_RANK=1.25,0.95,4` | Override the greedy proposal temperature, depth decay and width. Shown values are the defaults. Sampled proposal ranking stays upstream. |
| `FIXED_EIGHT=1` | Specialize the eight-row prepared Q5_K and Q8_0 S8TC projections. |
| `HC_EIGHT=1` | Specialize eight-row hyper-connection SiLU and gated mixing, preserving the chosen reduction width. |
| `TREE_IO=direct` | Write verifier decisions and emitted IDs to mapped pinned host memory. The host still waits for completion. The `packed` variant also packs greedy position and history uploads. |
| `MOE_ELASTIC=1` | Enforce the initial mapped expert plus KV and index page budget as the prefix grows. Requires VMM, growing KV, an explicit budget and cached experts in every layer. |
| `MOE_FREQUENCY=1` | Use decaying frequency and recency for eviction. Count a routed expert once per batch. |
| `MOE_BIAS` | Redistribute cached slots with 40 comma-separated signed offsets summing to zero. Requires fixed KV or bounded growth. The loader checks layer limits and mapped bytes. |
| `MOE_OVERLAP=1` | Transfer the down plane while evaluating the gate and up projections. |
| `MOE_OVERLAP=split` | Also compute cached gate and up routes while the missing gate and up weights arrive. |
| `MOE_OVERLAP=stage` | Also compute cached down terms early on eight-row batches. |
| `PREFILL_PIPELINE=1` | For at least 512 rows, alternate two scratch buffers of up to 32 experts with event-ordered transfers and compute. |

The first four controls can change numerical results or proposals. Recheck accuracy whenever the upstream revision, weights, verification or prefill settings change. The older row-major branch-order experiment is incompatible with this packed path and fails explicitly. The previous hybrid copy policies and parking experiments remain on their original branch.

### Software-limited VRAM

For the constrained reference, substitute these lines for the resident launch. Add `--no-kv-grow` for a full fixed reservation. Leave elastic mode unset for a fixed reservation.

~~~powershell
$env:SEPPIA_PREFILL_CHUNK = '4096'
& $server @common --ctx 536576 --vram-budget 14848mb
~~~

The planner budget is separate from total board use. Sample total VRAM and reject any run exceeding 16,384 MiB. With bounded growth, the layer-mean slot count and page totals appear in `qwen4: elastic` records. A decrease can change the number of prefill miss batches even if every layer still uses a cache. The runtime invalidates captured graphs before replaying a changed plan.

### Packed down projection

For Qwen4-35B-A3B IQ4_XS gate/up and Q4_K down, splitting requires separate cached planes. Staging quantizes only active rows to Q8 in each pass and stores weighted, BF16-rounded hit terms in 512 KiB of FP32 scratch. The merge uses the complete slot order, including repeated routes across positions 31 and 32. It reuses upstream's SplitU selection and epilogue. A one-row step always uses the unsplit route list. The startup marker `packed expert transfers s8tc_16x256` identifies the checked packed path.

## Verification

Build the test targets and use `ctest --test-dir build/sm89 -L cpu --output-on-failure`. The focused GPU checks are reproducible with the following commands.

~~~powershell
ctest --test-dir build/sm89 --output-on-failure -R '^(nn_moe_prefill|kernels_moe_experts|kernels_moe_lora|kernels_moe_cache|kernels_dense_gemv|kernels_gqa_qsa|kernels_head_sample|kernels_gdn)$'
foreach ($tool in 'memcheck','synccheck') {
    compute-sanitizer --tool $tool --error-exitcode 9 build/sm89/test_nn_moe_prefill.exe
    if ($LASTEXITCODE) { throw "Failed $tool" }
}
~~~

The packed fixture uses mapped host planes, the production router cache and SM89 kernels. It compares eager and graph execution to a resident serial oracle, changes the hit pattern under the same graph and poisons inactive data. It checks partial and empty prefill batches, shrink across a 32-expert boundary and regrowth.
