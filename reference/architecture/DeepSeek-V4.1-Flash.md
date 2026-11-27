# DeepSeek-V4.1-Flash Architecture

## Summary

DeepSeek-V4.1-Flash reduces long-context serving costs by changing prompt processing and KV-cache handling. Causal Encoder-Decoder (CED) separates prompt encoding from autoregressive decoding; Compressed Sparse Attention 2 (CSA2) reuses compressed global KV across decoder layers; SWA Bounded Replay reconstructs recent local state instead of persisting the full Sliding-Window Attention history.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Multimodal Mixture-of-Experts Transformer accepting image and text inputs and generating text autoregressively. |
| Backbone | 40-layer causal stack: layers 1–20 form the encoder and layers 21–40 form the decoder. |
| Parameters | 552B backbone parameters plus a 196B Engram conditional-memory module. |
| Active parameters | 8B per token during prefill and 16B per token during decode. |
| Maximum context | 1M tokens. |

## Inference path

During prompt prefill, the causal encoder (layers 1–20) processes the prompt left-to-right and produces final encoder states `H20`. Decoder layers (21–40) generate tokens autoregressively. Each decoder layer projects global KV from `H20` and uses CSA2 for global attention, while also maintaining local Sliding-Window Attention (SWA) state. CSA2's Full, Reindex, and Reuse modes determine how global KV and sparse-attention selections are computed or reused across layers. SWA Bounded Replay reconstructs recent local state from a bounded token segment rather than persisting the full SWA history.

## Components

### Causal Encoder-Decoder (CED)

CED divides the 40-layer causal stack into:

1. **Causal encoder, layers 1–20:** processes the prompt left-to-right and produces final encoder states `H20` for its tokens.
2. **Decoder, layers 21–40:** generates autoregressively and attends to global KV entries projected from `H20`.

For an upper layer `l`, the global KV source is conceptually:

```text
global_KV[l] = layer_specific_projection_l(H20)
```

Each upper layer has its own projection, so CED does not mean that every decoder layer receives identical K/V tensors. The encoder is causal rather than bidirectional, so each position's representation depends only on that position and its prefix. This preserves autoregressive behavior and makes prefix representations reusable.

### Compressed Sparse Attention 2 (CSA2)

CED determines the source used to create decoder global KV. CSA2 determines how global KV and sparse-attention selections are produced and reused across decoder layers.

Most layers combine global attention with SWA; the first two layers use SWA only. Decoder global attention uses CSA2. Each CSA2 layer is assigned one of three modes:

| Mode | Global main KV / indexer K | Top-K selection |
| --- | --- | --- |
| **Full** | Computes its own main KV. In CED, a decoder Full-mode layer computes it from `H20`; indexer K is projected from main KV. | Computes a fresh selection using its indexer query. |
| **Reindex** | Reuses main KV and indexer K from the latest Full-mode layer. | Uses its own indexer query to score those keys and compute a fresh selection. |
| **Reuse** | Reuses the latest main KV; it does not need indexer K for a new scoring pass. | Reuses the latest applicable Top-K indices; does not run a new indexer scoring pass. |

All modes still compute their own attention queries and SWA KV. The shared state is the global KV/indexing path, not every attention state in the layer.

#### Hierarchical sparse indexer

The first decoder Full-mode indexer scans the causally visible context, selects Top-K entries, and builds a larger candidate pool from high-scoring blocks. Later Reindex layers score candidates within this pool instead of rescanning the full context. With a fixed pool size, later indexer work is bounded as context length grows; the initial Full-mode scan remains context-length dependent.

### FP4 main KV

DeepSeek-V4.1-Flash stores main KV in FP4. Combined with CSA2 cross-layer reuse, the report attributes a global KV footprint of 890 bytes per token to these two techniques.

### SWA Bounded Replay

SWA KV is layer-local and can be expensive to persist for long contexts. SWA Bounded Replay reconstructs the needed recent SWA states by replaying a bounded recent token segment rather than storing the full SWA KV history on SSD or host memory.

## Efficiency and tradeoffs

| Component | Efficiency benefit | Cost or tradeoff |
| --- | --- | --- |
| **CED** | Nearly halves prompt prefill computation by deriving decoder global KV from encoder states, so most prompt tokens do not need a full decoder pass to construct global KV. | Does not remove decoder computation: each layer retains its own global query and local SWA computation; SWA KV is derived from each layer's hidden state. The main savings are in prefill, not per-token decode. |
| **CSA2** | Shares global main KV and indexer K across layers; Reuse layers skip fresh scoring, Reindex layers can choose new Top-K positions, and global attention reads selected entries plus local SWA KV rather than every past position. | The initial Full-mode indexer still scans the visible context. Every layer retains its own attention queries and local SWA KV. |
| **FP4 main KV** | Stores fewer bits per global KV entry; together with CSA2 reuse, yields a reported global KV footprint of 890 bytes per token. | Main KV uses a reduced-precision FP4 representation. |
| **SWA Bounded Replay** | Reduces persistent KV footprint to about one eighth of DeepSeek-V4-Flash at the same sequence length. | Recomputes recent local states and introduces an approximation tradeoff; the report describes measured quality impact as negligible. |

## Sources

- DeepSeek-AI, [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/html/2609.19969v1), especially §§2.1–2.3 and §3.2.2.
- DeepSeek-AI, [DeepSeek-V4.1-Flash official model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash).
