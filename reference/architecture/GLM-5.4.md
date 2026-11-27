# GLM-5.4 Architecture

## Summary

GLM-5.4 is a sparse-attention Mixture-of-Experts model built around a Loop Transformer. It runs a shared middle block of 28 GLM-5 layers twice, using gated residual updates to refine token representations. A hybrid KV cache and reused sparse-attention indices control the memory and indexing cost of the second pass.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | GLM-5-based sparse-attention Mixture-of-Experts Transformer. |
| Backbone | GLM-5 base has 80 layers and 256 experts. |
| Parameters | GLM-5 base has 744B total parameters and 40B active parameters per token. |
| Loop block | 28 middle layers run for two iterations with shared weights. |
| Attention | DeepSeek Sparse Attention (DSA) with sparse index reuse between loop iterations. |

## Inference path

The input passes through the layers surrounding the looped block. The 28-layer middle block runs once, updating each token's hidden state through gated residual writes. The same block then runs again over those updated states to refine them. During the second pass, the model reuses the first pass's sparse-attention indices and selected sparse KV, while maintaining a separate sliding-window KV stream for newly generated local representations. The remaining layers continue processing the updated representations toward the output.

## Components

### Loop block and shared depth

GLM-5.4 runs 28 middle layers of the GLM-5 base model for two iterations. Both iterations use the same layer weights. The second iteration receives the hidden states produced by the first, adding computational depth without adding another set of parameters.


### Gated Progressive Updates

Each iteration has independent per-token gates that control how much of its candidate update is written into the residual stream:

```text
updated_state = current_state + gate × candidate_update
```

The first pass generally writes smaller updates while building global context. The second pass uses that context to refine the representation and can write larger updates. Gate values also vary with token difficulty: harder tokens can receive more aggressive updates in the first pass.

### Hybrid KV Cache

The second pass reuses sparse KV selected during the first pass and keeps its own KV entries for updated representations within a sliding window. The shared sparse KV provides broad context; the second pass's local KV provides fresh representations for recent tokens. The two streams can overlap at the same token positions, so attention can access both the first-pass and updated local representations.

This design makes the extra loop require one sliding-window KV cache rather than a second full-context cache.

### Sparse Attention Index Reuse

The GLM-5 base uses sparse attention. Its indexer selects context positions for attention during the first pass. The second pass reuses those indices instead of running another indexing pass. Z.ai reports that this performs nearly identically to recomputing the indices on every pass.

## Efficiency and tradeoffs

| Component | Efficiency benefit | Cost or tradeoff |
| --- | --- | --- |
| **Loop block** | Adds a second computation pass through the same 28 layers without adding a second set of weights. | Runs those layers again, increasing computation per token. |
| **Gated Progressive Updates** | Controls residual updates per token and iteration, supporting stable refinement and larger updates for harder tokens. | Adds gate-controlled writes to the residual stream in each pass. |
| **Hybrid KV Cache** | Reuses first-pass sparse KV and limits new cache storage to a sliding window instead of duplicating the full-context cache. | Maintains a separate local KV stream for the second pass. |
| **Sparse Attention Index Reuse** | Avoids a second indexer pass; Z.ai reports nearly identical results to recomputing indices. | The second pass uses the sparse-attention indices selected during the first pass. |

## Sources

- Z.ai, [GLM-5.4: Toward Generalized Coding with Our First Loop Transformer](https://z.ai/blog/glm-5.4).
- Z.ai, [GLM-5: From Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763), for the base model's layer count, expert count, and parameter scale.
