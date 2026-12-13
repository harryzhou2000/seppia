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
| SEPPIA_TREE_PACK_FP8 | Set to 0 to skip the extra packed projection rows, about 1,509 MiB on the tested model. |
| SEPPIA_TREE_PACK_GDN | Set to 0 to skip the 495 MiB GDN panels. |
| SEPPIA_TREE_PACK_HC | Set to 0 to skip the 181 MiB hyperconnection panels. |

The packs default on in tree modes. Budget them separately from KV and expert residency. They do not change the checkpoint on disk. For a constrained GPU, disable all three first. The engine checks the Qwen4 dimensions and FP8 KV format. Requests outside the supported greedy path use plain generation with a tree_bypass diagnostic. Other model families retain their existing decode paths.

One target graph covers the layer loop and head at each narrow width and attention mode. A history match can invoke a separate wide pass. The host supervises cancellation, history lookup and token delivery. Graph hits alone cannot measure whole-round GPU coverage.

The [independent benchmark project](https://github.com/harryzhou2000/Qwen4-cpp) owns the datasets, grading, raw-output digests and test-only tape adapter. An ordinary build contains no forced token source. SEPPIA_TREE_REPLAY_HEADER is an optional absolute include path restricted to test builds. Never serve or grade a replay executable.
