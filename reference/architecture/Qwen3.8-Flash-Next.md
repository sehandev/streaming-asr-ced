# Qwen3.8-Flash-Next Architecture

## Summary

Qwen3.8-Flash-Next is a causal language model with a vision encoder. Its backbone combines sparse expert routing with recurrent state updates and selective attention over context. A gated, multi-branch residual path controls information flow between layers, while a context-addressed embedding table adds lookup-based capacity outside the main backbone.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Causal language model with a vision encoder. |
| Backbone | 48 layers arranged as 12 repetitions of three GDN-plus-MoE layers followed by one QSA-plus-MoE layer. |
| Mixture-of-Experts | Each MoE layer has 512 experts; the router selects 10 routed experts and one shared expert per token. |
| Parameters | 125B backbone parameters, with 6B activated per token. |
| Native context | 262,144 tokens. |

## Inference path

Text and vision inputs enter the model, with the vision encoder handling image input. The language backbone then processes the sequence through its 48-layer stack. Gated DeltaNet (GDN) layers carry a recurrent state forward; Qwen Sparse Attention (QSA) layers selectively retrieve context blocks. Each layer's Mixture-of-Experts (MoE) routes each token through a subset of experts. At layer 2, short n-grams ending at the current token provide additional embedding vectors. Gated Residual (GR) paths regulate information flow between the layers. The model produces text autoregressively.

## Components

### Backbone and Mixture-of-Experts

The backbone consists of 12 repetitions of three GDN-plus-MoE layers followed by one QSA-plus-MoE layer:

```text
12 × [3 × (GDN → MoE) → 1 × (QSA → MoE)]
```

Each MoE layer has 512 experts. For each token, the router selects 10 routed experts and one shared expert. The 6B active-parameter count describes the computation for a token; it does not represent the total weight storage needed to serve the model.

### Token mixing: GDN and QSA

#### Gated DeltaNet

GDN maintains a fixed-size recurrent state summarizing the preceding sequence. Content-dependent decay and write gates control which information is retained or updated. Unlike full attention, a GDN layer does not need a separate key/value entry for every preceding token.

Its compressed state supports long-sequence processing, while providing less direct access to a specific past token than attention.

#### Qwen Sparse Attention

QSA complements the recurrent state with selective retrieval. A lightweight indexer scores context at micro-block granularity; the layer then attends to selected blocks rather than applying dense attention across the full context.


### Gated Residual

GR widens the residual stream into four branches. Each sublayer reads from the branches through a dynamic gate and writes its output back through branch-level gates.

The branches give information more paths through the network. The gates control which information each sublayer reads and where its output is written. GR changes information flow between layers; it is separate from MoE routing.

### N-gram Embedding and Host-Memory Offload

At layer 2, the model uses short n-grams ending at the current token to look up vectors in an embedding table. The retrieved vectors augment the token representation through contextual gating. The table has 51B parameters across 20 million bigram/trigram entries.

The table can reside in host memory. On a conventional system with a discrete GPU, this means CPU-side system RAM, separate from GPU VRAM. The runtime can prefetch lookup values from RAM and overlap that work with earlier layer computation.

Offloading reduces the amount of the full table that must reside in VRAM, but does not eliminate VRAM use: values needed for computation still have to reach the accelerator, and the runtime may use additional buffers or caches. On unified-memory systems, CPU and GPU share the physical memory pool, so host placement does not create a separate RAM pool.

Stored as BF16, the 51B-parameter table occupies about 102 GB (95 GiB), before runtime overhead.

## Efficiency and tradeoffs

| Component | Efficiency benefit | Cost or tradeoff |
| --- | --- | --- |
| **Gated DeltaNet (GDN)** | Compresses the preceding sequence into a recurrent state, avoiding a separate KV entry for every preceding token. | Does not retrieve arbitrary past tokens as directly as attention. |
| **Qwen Sparse Attention (QSA)** | Selects relevant context blocks instead of applying dense attention across the full context. | Requires indexing and processing the selected context. |
| **Mixture-of-Experts (MoE)** | Activates a subset of experts for each token. | The full expert weights still need to be stored or distributed. |
| **Gated Residual (GR)** | Provides gated paths for information flow across layers. | Carrying multiple residual branches adds memory traffic. |
| **N-gram embedding** | Adds lookup-based capacity with little per-token arithmetic; host-memory placement reduces the full table's VRAM footprint. | Requires transferring lookup values to the accelerator and may use additional buffers or caches. The table's BF16 weights occupy about 102 GB (95 GiB) before runtime overhead. |

## Sources

- Qwen Team, [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
- Qwen Team, [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/html/2608.30320v1).
