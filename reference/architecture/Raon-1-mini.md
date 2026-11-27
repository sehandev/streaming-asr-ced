# Raon-1-mini Architecture

## Summary

Raon-1 mini is an autoregressive, decoder-only language model with a hybrid attention stack and sparse Mixture-of-Experts (MoE) feed-forward layers. Its 25 decoder layers combine 18 Raon Delta Attention (RDA) layers with 7 full-attention layers using gated Multi-head Latent Attention (MLA). A four-stream Raon-mHC residual path connects the sublayers. The released checkpoint has 28.8B total parameters, about 4.3B active per token, and a 262,144-token context window.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Autoregressive decoder-only language model. |
| Inputs / outputs | Text in; text out. |
| Layers | 25 decoder layers; hidden size 2,560. |
| Attention layout | Layers 1–24 repeat `[RDA, RDA, RDA, MLA]` six times; layer 25 is MLA. |
| RDA | 18 linear-attention layers; 40 heads with head dimension 128; causal convolution kernel size 4. |
| Gated MLA | 7 full-attention layers; 40 heads; Q/K dimension 192 (128 NoPE + 64 additional channels), value dimension 128. Query / KV latent ranks: 576 / 512. |
| Position encoding | NoPE; the 64 MLA channels named `qk_rope_head_dim` in the config are not rotary-encoded in the implementation. |
| MoE | First layer uses a dense MLP. The other 24 layers use 128 routed experts, top 6 selected per token, plus one shared expert. Expert intermediate size: 1,088. |
| Dense MLP | Intermediate size 12,032 in the first layer. |
| MLP activation | SiTU-GLU in the dense MLP and MoE experts. |
| Residual path | Raon-mHC with 4 streams. |
| Parameters | 28.8B total; about 4.3B active per token (marketed as 30B-A4B). |
| Vocabulary / output | 259,840 tokens; untied language-model head. |
| Context | Up to 262,144 tokens. |

## Inference path

1. The token embedding produces a 2,560-dimensional vector for each input token. The model expands it into four identical residual streams.
2. Each decoder layer applies a Raon-mHC selector to combine the streams for its attention input. The attention operation is RDA or gated MLA according to the layer schedule.
3. A second Raon-mHC site combines the streams for the feed-forward input. Layer 1 uses the dense MLP; layers 2–25 route through MoE.
4. After the final layer, the four streams are averaged, normalized, and projected through the untied language-model head to produce next-token logits.
5. Generation repeats autoregressively. RDA layers carry convolution windows and recurrent states; MLA layers carry attention key/value state.

```text
Token IDs → embedding → copy into 4 streams
                         │
           ┌─────────────┴──────────────────┐
           │ 25 decoder layers              │
           │ 3 × RDA → MLA, repeated 6×     │
           │ + final MLA                   │
           │ attention → dense MLP / MoE   │
           │ each sublayer routed by mHC   │
           └─────────────┬──────────────────┘
                         ↓
             average streams → RMSNorm
                         ↓
                   LM head → logits
```

## Components

### Hybrid attention: RDA and gated MLA

The hybrid stack assigns most layers to RDA and keeps seven MLA layers for full attention. They process the same causal sequence, but retain different state during inference.

**Raon Delta Attention (RDA)** is a recurrent linear-attention mechanism. Each head maintains a fixed-size state instead of storing a separate key/value entry for every previous token. For each new token, the layer decays the state, uses the current key to estimate the value already stored at that address, applies a gated correction, and reads the updated state with the query. KRAFTON describes RDA as decoupling the erase and write gates used in Kimi Delta Attention. Its implementation also applies depthwise causal convolutions with kernel size 4 to the query, key, and value projections.

The recurrent state size does not grow with sequence length. This makes RDA attractive for long contexts, although a fixed state summarizes prior tokens rather than preserving every token for exact lookup.

**Gated MLA** uses full causal attention at seven layers. Its low-rank projections produce a 512-dimensional KV latent plus 64 shared key channels, which can support a compact cache representation. Queries use a rank-576 bottleneck before expansion to 40 heads. Each query/key head is 192-dimensional and each value head is 128-dimensional. Although the config calls the 64 extra key channels `qk_rope_head_dim`, the released implementation does not rotate them with RoPE; the model uses NoPE.

### Raon-mHC residual path

Raon-mHC widens the residual path to four parallel streams. At each attention and MLP sublayer, a learned selector forms the sublayer input from those streams. The sublayer output is then written back while a constrained matrix mixes the residual streams. In the released implementation, the stream-mixing matrix is constrained to be doubly stochastic, limiting arbitrary amplification or attenuation as information moves between streams.

This is a modified form of manifold-constrained hyper-connections. KRAFTON describes Raon-mHC as reducing the computation cost of DeepSeek's mHC and speeding training. In the released model implementation, the embedding is copied into four streams at the start and the streams are averaged at the end.

### Mixture-of-Experts feed-forward layers

The first decoder layer has a dense MLP with intermediate size 12,032. Each of the remaining 24 layers has 128 routed experts with intermediate size 1,088. A sigmoid router selects six routed experts per token and renormalizes their selected scores; one shared expert also runs for every token.

The 28.8B total parameter count includes all routed experts, while only a small subset is active for any token. KRAFTON reports 4.3B active parameters per token. The sparse routing reduces feed-forward compute, but the full set of expert weights still has to be available to the serving system.

### SiTU-GLU MLP

SiTU-GLU is the gated activation used by both the dense MLP and the experts. Given gate and value projections `g = W_gate x` and `u = W_up x`, the implementation computes:

```text
SiTU-GLU(g, u) = [βg · tanh(g / βg) · sigmoid(g)] ⊙ [βu · tanh(u / βu)]
MLP(x)         = W_down · SiTU-GLU(W_gate x, W_up x)
```

The `tanh` factors smoothly cap both branches. The released config uses `βg = 4` and `βu = 25`; the result is projected back to the model hidden size.

## Efficiency and tradeoffs

| Design | Intended benefit | Cost or constraint |
| --- | --- | --- |
| 18 RDA layers | Fixed-size recurrent memory and linear sequence scaling in most layers. | Past context is compressed into recurrent state, so it is less directly addressable than a full per-token KV history. |
| 7 gated MLA layers | Full-attention retrieval at selected depths; low-rank KV projections can reduce cache storage. | Full-attention prefill work still grows quadratically with sequence length at these layers; cache use depends on how the runtime stores MLA state. |
| Sparse MoE | Activates six of 128 routed experts per token, plus the shared expert. | Total expert weights remain part of model storage and serving memory. |
| Four-stream Raon-mHC | Adds learned paths for selecting and mixing information across layers. | Adds residual mixing operations and maintains four streams internally. |
| 262K context | Supports long prompts and histories. | Effective batch size and throughput depend on the attention backend, cache representation, and accelerator memory. |

### KV-cache accounting note

The model card reports about 8 KiB per token in BF16 for the seven MLA layers. That figure corresponds to storing the compact 512-dimensional KV latent plus 64 shared key channels per MLA layer. The released Transformers reference implementation instead expands keys and values to 40 heads before adding them to its cache: key shape `[B, 40, T, 192]` and value shape `[B, 40, T, 128]`. At BF16, that representation is about 175 KiB per token across seven layers. The 8 KiB figure should therefore not be assumed for the reference Transformers cache; verify the cache path for the runtime being used.

## Sources

- KRAFTON, [Raon-1 mini model card](https://huggingface.co/KRAFTON/Raon-1-mini).
- KRAFTON, [released `config.json`](https://huggingface.co/KRAFTON/Raon-1-mini/blob/main/config.json), [configuration code](https://huggingface.co/KRAFTON/Raon-1-mini/blob/main/configuration_raon1_mini.py), and [Transformers implementation](https://huggingface.co/KRAFTON/Raon-1-mini/blob/main/modeling_raon1_mini.py).
- Kimi Team, [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692) — Kimi Delta Attention background.
- DeepSeek-AI, [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) — Multi-head Latent Attention background.
- Xie et al., [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) — residual-connection background.
