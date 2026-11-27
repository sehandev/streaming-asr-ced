# MiniMax-M1 Architecture

## Summary

MiniMax-M1 is an autoregressive Mixture-of-Experts (MoE) reasoning model designed for long inputs and extended generation. Its 80-layer decoder combines Lightning Attention, a linear-attention variant, with periodic softmax attention. Each block also uses sparse expert computation. The model supports an input context of up to 1 million tokens; released M1-40K and M1-80K variants use maximum generation budgets of 40K and 80K tokens, respectively.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Autoregressive text reasoning model. |
| Layers | 80 decoder layers. |
| Hidden size | 6,144. |
| Parameters | 456B total; 45.9B activated per token. |
| Attention | Seven Lightning Attention layers followed by one softmax-attention layer, repeated through the stack. |
| Softmax attention | Grouped-Query Attention (GQA), with 64 query heads, 8 key/value heads, and head dimension 128. |
| MoE | 32 experts; top-2 routing per token; expert intermediate size 9,216. |
| Context length | Up to 1,000,000 input tokens. |
| Model variants | M1-40K and M1-80K, with different maximum generation budgets. |

## Inference path

1. The input text is embedded and processed autoregressively through the decoder.
2. Each decoder layer applies its configured sequence-mixing operation: Lightning Attention in seven layers of each eight-layer group, then softmax attention in the eighth layer.
3. The layer's MoE feed-forward path routes each token to two of the 32 experts and combines their outputs.
4. Residual and normalization paths pass the updated token representations to the next layer.
5. The language-model head produces the next token; generation repeats until completion or the configured output budget is reached.

The two attention mechanisms operate on the same token sequence but keep different inference state. Lightning Attention maintains a fixed-size recurrent key-value summary for earlier tokens. Softmax-attention layers retain key/value (KV) entries for their attended history.

## Components

### Hybrid attention layout

MiniMax-M1 places one softmax-attention Transformer block after every seven TransNormer blocks that use Lightning Attention. The hybrid layout assigns most sequence mixing to linear attention while preserving periodic full softmax attention for direct query-based access to earlier token representations.

The 80-layer stack follows the repeating seven-to-one attention pattern. Softmax-attention layers use GQA with 64 query heads and 8 key/value heads. Each head has dimension 128; rotary positional encoding is applied to half of the softmax attention head dimension.

### Lightning Attention

Lightning Attention is an I/O-aware implementation of a causal linear-attention variant. Rather than computing query-key scores between every current token and every previous token, it accumulates key-value information into a recurrent state and lets later queries read from that state. This avoids retaining a separate attention KV entry for every previous token in these layers.

Lightning Attention-2 uses a tiled computation strategy to make this linear-attention formulation practical on GPUs:

- **Within a block**, it computes causal interactions among tokens in that block using an attention-style matrix computation.
- **Across blocks**, it uses the accumulated linear-attention state to bring earlier context into the current block.

This combines direct interactions within a bounded block with a compact summary of prior blocks. The recurrent state size does not grow with sequence length, although it still depends on the model's head and feature dimensions. Because the state summarizes rather than stores every past token independently, this path does not offer the same direct arbitrary-token lookup as softmax attention.

### Softmax attention

The periodic standard attention layers use scaled dot-product softmax attention with GQA. Queries attend to causally visible keys and use the resulting probabilities to combine values. These layers preserve a direct path to specific previous token representations, complementing the recurrent summary carried by Lightning Attention.

The KV cache for these softmax-attention layers grows with the attended sequence length. GQA reduces KV storage relative to using a separate key and value head for every query head, but it does not remove the sequence-length dependence.

### Mixture-of-Experts

Each decoder layer uses a sparse MoE feed-forward network with an expert intermediate size of 9,216. A learned router selects the top two experts for each token from a pool of 32; their outputs form the layer's feed-forward update.

Sparse routing reduces the feed-forward computation performed for each token compared with activating every expert. The full expert pool still contributes to total model parameter storage and must be available across the serving system.

### Positional encoding

RoPE uses a base frequency of 10,000,000 on the softmax-attention path and is applied to half of each attention head dimension. The model's Lightning Attention layers use the TransNormer-style linear-attention mechanism rather than the same softmax-attention calculation.

## Efficiency and tradeoffs

| Design | Efficiency benefit | Cost or constraint |
| --- | --- | --- |
| Lightning Attention | Uses a fixed-size recurrent state instead of per-token KV entries in most layers; linear-attention computation is designed to scale linearly with sequence length. | The state is a compressed history representation and does not directly preserve every past token for exact lookup. |
| Periodic softmax attention | Adds direct query-based access to previous token representations. | Its KV cache grows with context length, and these layers retain the usual softmax-attention cost. |
| Seven-to-one hybrid layout | Uses linear attention for most layers while retaining periodic softmax-attention layers. | Maintains both recurrent Lightning state and softmax KV state during inference. |
| Top-2 MoE routing | Activates only two routed experts per token, providing a large expert pool with sparse per-token computation. | Total expert weights remain large and require distributed storage or memory. |
| 1M-token input context | Supports very long documents and histories. | Actual concurrency and usable context depend on available accelerator memory and serving configuration. |

## Sources

- MiniMax, [MiniMax-M1 technical report](https://arxiv.org/abs/2506.13585), especially §§1–2.
- MiniMax, [MiniMax-M1 model configuration](https://github.com/MiniMax-AI/MiniMax-M1/blob/main/config.json) and [reference implementation](https://github.com/MiniMax-AI/MiniMax-M1/blob/main/modeling_minimax_m1.py).
- MiniMax, [MiniMax-01 technical report](https://filecdn.minimax.chat/_Arxiv_MiniMax_01_Report.pdf), for the base hybrid architecture and MoE configuration.
- Qin et al., [Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models](https://arxiv.org/abs/2401.04658), for the tiled linear-attention implementation.
