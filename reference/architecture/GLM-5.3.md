# GLM-5.3 Architecture and Training

## Summary

GLM-5.3 is a text-only, autoregressive Mixture-of-Experts (MoE) model with sparse attention and up to a 1M-token context.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Text-only causal language model. |
| Layers | 78 decoder layers. |
| Hidden size | 6,144. |
| Parameters | 753B total. |
| Context length | 1,048,576 tokens. |
| Attention | DeepSeek Sparse Attention (DSA), with an indexer that selects up to 2,048 context positions. |
| Attention dimensions | 64 query heads and 64 KV heads, head dimension 192; low-rank query dimension 2,048 and KV dimension 512. |
| MoE | 256 routed experts and 1 shared expert; 8 routed experts are selected per token. |
| Dense layers | The first 3 MLP layers are dense; the remaining layers use MoE. |
| Expert intermediate size | 2,048. Dense intermediate size: 12,288. |

## Inference path

1. Text tokens enter the decoder-only Transformer and are processed through its 78 layers.
2. In the first three layers, the MLP path is dense. Later MLP layers route each token through selected experts, alongside a shared expert.
3. DSA’s lightweight indexer scores context positions and selects up to 2,048 for attention.
4. The model produces text autoregressively.

## Components

### DeepSeek Sparse Attention (DSA)

DSA uses a learned indexer to find context tokens relevant to a query. Attention then operates on the selected positions rather than computing dense attention over every context position. The indexer uses:

- **Selection budget:** top-k 2,048 positions.
- **Indexer:** 32 heads, each with dimension 128.
- **Indexer roles:** `full` and `shared` layers, with `index_topk_freq` set to 4.
- **Query/KV representation:** 64 attention heads with head dimension 192; query and KV low-rank dimensions are 2,048 and 512, respectively.

The shared-indexer design reuses an indexer across groups of sparse-attention layers, reducing repeated indexer work.

### Mixture-of-Experts (MoE)

Each token is assigned to 8 routed experts, in addition to the shared expert. Routed experts use an intermediate size of 2,048. The first three layers use dense MLPs; the remaining layers use sparse MoE MLPs.

## Efficiency and tradeoffs

| Design | Benefit | Cost or constraint |
| --- | --- | --- |
| DSA | Selects a bounded set of context positions for attention. | Requires indexer computation and attends only to selected positions. |
| Shared indexers | Reuses index results across layers. | Reuses positions selected by the shared indexer. |
| MoE | Activates only a subset of experts for each token. | The full expert weights still contribute to stored model size. |
| 1M context | Supports long-context processing. | Requires substantial memory and runtime support. |

## Sources

- Z.ai, [GLM-5.3: Frontier Coding with Emergent Cyber Capabilities](https://z.ai/blog/glm-5.3).
- Z.ai, [GLM-5.3 developer overview](https://docs.z.ai/guides/llm/glm-5.3).
- Z.ai, [GLM-5.3 model card](https://huggingface.co/zai-org/GLM-5.3).
- Z.ai, [GLM-5.3 checkpoint configuration](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json).
- Z.ai, [IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://arxiv.org/html/2603.12201v1).
