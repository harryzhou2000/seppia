# Qwen4 tree verification on GeForce

This branch maintains local experiments against [sfumato-ai/seppia v0.6.4](https://github.com/sfumato-ai/seppia/tree/a0e33c296326dffbea5f23d7e76ab29b635fe69f). The upstream [Business Source License 1.1](../LICENSE) applies to the fork. Review the additional use grant before production use. This revision lists 7 December 2030 as the change date.

Build the standard CUDA CLI following [Development](DEVELOPMENT.md). No benchmark checkout is required. The tested configuration uses a modified 32 GiB RTX 4080, SM89, MSVC, CUDA 13.5, Unsloth UD-IQ4_XS with Q4_K expert down projections, host token embeddings and host Engram. Start a fresh process for each configuration.

~~~powershell
$env:SEPPIA_QWEN4_TREE = 'fulltree'
$env:SEPPIA_PLE_PREFAULT = '1'
./build/seppia.exe serve $model --drafter dflash2 --drafter-path $draft --draft-tokens 7 --quant dense=bf16,kv=fp8,draft=int8 --embed-host --ctx 536576 --host 127.0.0.1 --port 8080
~~~

Set the two paths to the first GGUF shard and the DFlash2 directory. Use greedy text generation without grammar or logit modifiers. Check the startup tree mode and the per-request graph counters on stderr. Unset the variables to return to the default options.

| Variable | Meaning |
|---|---|
| SEPPIA_QWEN4_TREE | Unset or off keeps the upstream speculative policy. treeconv uses an adaptive proposal width. fulltree prefers seven proposals plus the anchor. Both use ancestor-aware target verification and the same suffix lookup. |
| SEPPIA_TREE_GUARD_HISTORY | Set to 1 to pause wide verification after two successive wide passes retain less than half their rows. Four complete, consecutive eight-row copies restore eligibility. Default off. |
| SEPPIA_TREE_PACK_FP8 | Set to 0 to skip the extra packed projection rows, about 1,509 MiB on the tested model. |
| SEPPIA_TREE_PACK_GDN | Set to 0 to skip the 495 MiB GDN panels. |
| SEPPIA_TREE_PACK_HC | Set to 0 to skip the 181 MiB hyperconnection panels. |
| SEPPIA_TREE_DECISION | Default `host`. Use `shadow` to compare all eligible eight-row GPU decisions with the host or `device` to enqueue recurrent and KV repair before the host reads the result. |
| SEPPIA_TREE_PACK_PATHS | Set to 1 to pack FullTree proposal tokens and ancestor metadata in the DFlash2 selector. The server still reads the packet for host work. |
| SEPPIA_TREE_COMMIT | Default `host`. With FullTree and device decisions, `switch` selects the emitted width using a CUDA graph conditional. `masked` projects all eight rows and limits ring writes. The latter changed a long live continuation. |
| SEPPIA_TREE_PLE | Default `host`. Use `mapped` for GPU access to read-only host-backed Engram, `cached` to add a bounded 4,980,800-byte GPU cache, or `shadow` to compare gathered bytes with the CPU. |
| SEPPIA_TREE_HEAD_ARGMAX | Set to 1 for FullTree's eight-row Q6_K verification head. Computes local maxima after BF16 rounding and preserves lower-ID ties. The first logit row remains available for checkpoints. |
| SEPPIA_TREE_MEMORY_STATS | Set to 1 for synchronous phase-boundary diagnostics. Reports cumulative cache hits, misses, logical payload, mapping time and arena capacities. This adds host work and may perturb timing. |
| SEPPIA_TREE_OVERLAP_STAGE | Set to 1 to stage the first batch of missing gate/up or down weights on the auxiliary stream while processing resident prefill tiles. Requires an active GPU expert cache backed by host weights. |

The packs default on in tree modes. Budget them separately from KV and expert residency. They do not change the checkpoint on disk. For a constrained GPU, disable all three first. The engine checks the Qwen4 dimensions and FP8 KV format. Requests outside the supported greedy path use plain generation with a tree_bypass diagnostic. Other model families retain their existing decode paths.

The eight-row FullTree schedule borrows the [projection overlap from upstream](https://github.com/sfumato-ai/seppia/commit/c1b65fb). It overlaps the small GDN beta/alpha projection with QKVZ and convolution when the merged Q5_K and Q8_0 paths share a prepared activation. It also overlaps separate BF16 index GEMVs with the merged QSA projection and query preparation. The two paths reuse existing streams and events and join before the first consumer. The other tree widths, prefill and the off policy keep their original ordering.

One target graph covers the layer loop and head at each narrow width and attention mode. A history match can invoke a separate wide pass. The host supervises cancellation, history lookup and token delivery. Graph hits alone cannot measure whole-round GPU coverage.

The GPU Engram path keeps the table on the host. It tries all 16 heads, two heads and one head in decreasing order within the available physical memory, commit and registration budget, reserving headroom for KV growth. Unregistered heads retain the CPU gather. Check `[tree-ple]` for actual coverage and `tree_ple_host` or `tree_ple_partial` for fallback. The ordinary prompt prefill path stays unchanged.

### Interpreting telemetry

- `[tree-graph]` separates width, snapshot and sparse mode. Hits cover the target, including its head. The draft, delivery, rollback and suffix lookup have separate lifetimes.
- `[tree-decision]`, `[tree-packet]`, `[tree-commit]` and `[tree-head]` count actual uses. Direct suffix and wide history rounds can reduce eligibility. The host retains stop, sampling, vocabulary tier, history and cancellation responsibilities. A missing conditional-graph capability reports `tree_commit_host`.
- `[tree-stage]` counts first-batch submissions, including an empty batch when a route set has no misses. The original combine order is preserved. Cache hits and misses in `[tree-memory]` count deduplicated experts. Difference the snapshots across phases to isolate traffic. The planner's `host` value estimates the offloaded portion. Pinned allocations can include copies of the entire cache backing and other buffers.
- `[tree-history]` reports how often the guard replaced a wide proposal with a direct copy and how often sustained copying restored eligibility. Normal draft and direct copy rounds remain available throughout. The guard resets per request. A successful wide pass clears the miss streak. A partial or interrupted copy streak cannot re-enable wide verification. Different target batch widths can change a greedy continuation.
- The packs default on only for a tree policy. All other experiments in the table default off or to host control. The measured 16 GiB screen used `--no-kv-grow --vram-budget 14848mb` with all three packs disabled. The loader allocates the extra packs after choosing cache residency. Measure board peak independently.

### Validation

Build with `-DSEPPIA_BUILD_TESTS=ON`. Run the CPU suite and GPU tests for Qwen4, DFlash2, attention, GDN and experts. The optional two-argument `test_qwen4_tree` mode takes the first GGUF shard and a whitespace-separated ID tape. This standalone diagnostic can pin the full host Engram and requires adequate headroom.

`test_qwen4_rounds` uses the same device path walk in a test-only fixed graph and a CUDA WHILE graph, with caps of one, two and four. It checks cancellation, preflight, delivery, stop and resume, using generated cases or a recorded narrow trace. It performs no neural network forward pass. The normal serving path always yields to the host each round. No distributed worker or new scheduler is active.

See the [matched decode measurements](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-decode.md) for both memory budgets, the 164-task HumanEval gate and limitations. Both ordinary and guarded FullTree matched all 164 baseline response hashes and passed 157 tasks on the resident RTX 4080. The guard deferred no proposals on HumanEval. Its long-context output differences remain ungraded. An intermediate test disabled all wide verification and fell below the gate. Its `SEPPIA_TREE_WIDE` switch was removed.

The [independent benchmark project](https://github.com/harryzhou2000/Qwen4-cpp) owns the datasets, grading, raw-output digests and test-only tape adapter. An ordinary build contains no forced token source. SEPPIA_TREE_REPLAY_HEADER is an optional absolute include path restricted to test builds. Never serve or grade a replay executable.
