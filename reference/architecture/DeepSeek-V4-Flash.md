# DeepSeek-V4-Flash Architecture

## Summary

DeepSeek-V4-Flash is an autoregressive Mixture-of-Experts (MoE) language model designed to support very long contexts. Its 43-layer Transformer combines Compressed Sparse Attention (CSA), Heavily Compressed Attention (HCA), and a local sliding-window branch. Manifold-Constrained Hyper-Connections (mHC) provide a widened, constrained residual path. The model has 284B total parameters, activates 13B per token, and supports up to 1M tokens of context.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Autoregressive language model with a sparse MoE feed-forward network in every Transformer block. |
| Layers | 43 Transformer layers. |
| Hidden dimension | 4,096. |
| Parameters | 284B total; 13B activated per token. |
| Context length | Up to 1,000,000 tokens. |
| Attention | First two layers use sliding-window attention (SWA); later layers interleave CSA and HCA. |
| MoE per layer | 256 routed experts and 1 shared expert; routed-expert intermediate dimension 2,048. |
| Routed experts per token | 6. The first three MoE layers use hash routing. |
| License | MIT. |

## Inference path

1. The input is embedded and processed autoregressively through the 43-layer Transformer.
2. Each block uses the mHC residual mapping and an MoE feed-forward layer.
3. The first two blocks use only SWA. Later blocks use CSA and HCA in an interleaved configuration. Both attention types also have a local sliding-window branch.
4. CSA compresses historical key/value (KV) entries before sparse selection; HCA compresses them more aggressively and attends densely over the compressed entries.
5. The language-model head generates the next token.

The technical report describes CSA and HCA as interleaved, but does not specify a fixed repeating layer schedule in the model-setup paragraph.

## Components

### Compressed Sparse Attention (CSA)

CSA reduces the number of KV entries along the sequence dimension, then applies sparse attention to select a subset for each query.

- **Compression rate:** 4 input positions per compressed KV entry.
- **Sparse selection:** a lightweight indexer ranks compressed entries; attention top-k is 512 entries.
- **Indexer:** 64 query heads, with indexer head dimension 128.
- **Core attention:** 64 query heads with head dimension 512; query compression dimension 1,024.
- **Output projection:** 8 groups, with 1,024 dimensions per intermediate output.

This combines sequence compression with selective retrieval. It bounds the attention read set for each query, while the separate local branch retains recent fine-grained information.

### Heavily Compressed Attention (HCA)

HCA uses a compression rate of 128, creating a much shorter KV sequence. It applies dense attention over those compressed entries rather than using CSA's sparse indexer. It uses 64 query heads with head dimension 512, query compression dimension 1,024, and 8 output-projection groups with 1,024 dimensions per intermediate output.

### Sliding-window attention (SWA)

The first two layers use pure SWA. In subsequent attention blocks, a local SWA branch supplements the compressed global attention paths. The window size is 128 tokens. This gives the model access to recent, uncompressed token representations alongside its compressed long-range context.

### Mixture-of-Experts (MoE)

Every Transformer block contains an MoE layer with **256 routed experts** and **one shared expert**. Each expert has an intermediate hidden dimension of 2,048. Six routed experts are activated for each token, in addition to the shared expert. The first three MoE layers use hash routing; later routing selects experts based on the token representation. Sparse activation reduces per-token computation, while the full expert set remains part of the model weights.

### Manifold-Constrained Hyper-Connections (mHC)

mHC widens the residual stream by a factor of 4 and constrains the residual-mixing matrix to the manifold of doubly stochastic matrices. The report uses 20 Sinkhorn-Knopp iterations to enforce that constraint. This keeps the residual mapping non-expansive, stabilizing signal propagation through the deep stack while retaining multiple paths for information flow.

## Efficiency and tradeoffs

| Design | Intended benefit | Cost or constraint |
| --- | --- | --- |
| CSA | Compresses the KV sequence and limits each query to selected entries. | Requires indexer scoring and top-k selection; unselected compressed entries are not read by that sparse-attention query. |
| HCA | Makes dense attention practical over a highly compressed sequence. | Compression discards token-level detail from the KV sequence; the local SWA branch supplies recent fine-grained context. |
| SWA branch | Preserves exact local context in a bounded window. | Its uncompressed history is limited to the configured 128-token window. |
| MoE | Activates only a subset of routed experts per token. | Total parameter storage remains 284B even though 13B are activated per token. |
| mHC | Adds residual information paths while constraining signal growth. | Requires residual mixing and its constrained parameterization. |
| 1M context | Enables processing very long prompts and agent trajectories. | Requires long-context serving infrastructure and managing the model's compressed and local attention state. |

## Sources

- DeepSeek-AI, [DeepSeek-V4-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash).
- DeepSeek-AI, [DeepSeek-V4 technical report](https://arxiv.org/html/2606.19348v1), especially §§2.1–2.4, §4.1, §4.2.1–4.2.2, and §5.1.
