# Qwen4 DFlash2 hybrid experiments

For the later SM89 work on plain DFlash2, see [coding decode and host-backed experts](QWEN4_CODING.md). It uses a 154/164 HumanEval floor. The results below describe the earlier hybrid study, which required 157.

This branch starts at [Seppia main 80587d0](https://github.com/sfumato-ai/seppia/commit/80587d00cd27459cfc9cb71cd83437133e5ad1a9). All switches below are optional. With them unset, the original copy policy, draft packing and expert reduction remain active. No checkpoint conversion is needed. See the [RTX 4080 measurements and reproducible run manifest](https://github.com/harryzhou2000/Qwen4-cpp/blob/main/docs/benchmarks/coding/fork-hybrid.md) before choosing a configuration.

**Keep the switches unset for ordinary use.** All three builds reproduced the 164 upstream hybrid responses with the switches off. Backoff alone preserved the upstream score of 154/164 and improved matched 64K decode by 1–2% in single trials. It repeated a 2,254-character passage in both live 64K trials. No configuration on this branch reached the 157/164 gate achieved by [guarded FullTree](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce).

## Running a comparison

Use the Qwen4-35B-A3B Unsloth UD-IQ4_XS GGUF with Q4_K expert down weights and its five-layer DFlash2 checkpoint. Start a fresh process per setting. The benchmark uses greedy decoding and the following common arguments.

~~~text
--embed-host --drafter hybrid --drafter-path <DFlash2-directory> --quant dense=bf16,kv=fp8,draft=int8
~~~

Leave out `--draft-tokens` to keep the checkpoint's seven neural proposals and allow wider history matches. An explicit seven caps both. The two proposal sources have different limits. A verification batch includes the anchor.

| Environment setting | Change from the default |
|---|---|
| `SEPPIA_DFLASH2_COPY=fit` | With at least 12 matching tokens, copy 7, 15, 31 or 63 available tokens without padding. Otherwise keep the upstream neural tree and its suffix hints. |
| `SEPPIA_DFLASH2_COPY=guard` | Use fitted windows and temporarily stop wide passes after two consecutive wide passes that keep less than half the rows. |
| `SEPPIA_DFLASH2_COPY=backoff` | Use upstream's adaptive widths and padding until the same two misses trigger the guard. |
| `SEPPIA_DFLASH2_Q4_HEAD=0` | Keep the original Q6_K draft shortlist instead of packing its prefix to Q4. |
| `SEPPIA_DFLASH2_Q4_HEAVY=0` | With `draft=int8`, keep INT8 draft attention output and MLP projections. Other draft formats keep their normal behavior. |
| `SEPPIA_QWEN4_BRANCH_ORDER=1` | Compute branch-local expert sums in the Qwen4 eight-row Q4_K verification kernel. Requires SM89+ and Q4_K down weights in every layer. |

The copy policies apply to greedy tree proposals with seven neural slots and a wide limit of at least 15. Both guard variants fall back to short direct copies on strong matches. Four consecutive complete seven-token copies restore wide eligibility. An incomplete copy or a neural round interrupts this recovery streak. Mode changes affect cache fingerprints. The switches leave Engram placement, dense loading policy and KV precision alone.

## Numerical experiment

The stock down kernel compacts all routed experts in order of first occurrence across the batch. This determines which of eight warps accumulates each term. A sibling's route can change the FP32 sum of a row even when all eight of its own expert contributions are the same.

The optional specialization uses the existing device attention mask including each row itself. For every visible expert it finds the first visible routing slot. Ranking these slots reproduces the compacted order for this path alone. The kernel stores the weighted terms in shared memory, adds them in virtual warp order and applies the usual BF16 rounding. Routing, dequantization and BF16 matrix instructions are unchanged. The operation needs no extra kernel or host transfer. Prefill, wide history verification and non-tree decode keep the existing kernel.

## Validation

From a Release SM89 build with tests enabled, build the test targets before invoking CTest.

~~~powershell
python scripts/perf_lint.py --strict
ctest --test-dir build/sm89 -L cpu --output-on-failure
ctest --test-dir build/sm89 -R '^(kernels_moe_experts|kernels_head_sample|kernels_pruned_unembed|dflash2_kernels)$' --output-on-failure
~~~

`draft_suffix` covers window boundaries and guard transitions. `kernels_moe_experts` checks bitwise chain parity and compares 40 paths to ordinary batches containing only their ancestors, with the last row repeated to preserve the shape. The synthetic cancellation case makes sibling order observable after rounding. The test requires a difference from an unmasked tree batch. This establishes the kernel behavior for those inputs. Model-level accuracy still requires an independent gate.
