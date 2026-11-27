# Inkling 2 Mini Architecture

## Summary

Inkling 2 Mini is a multimodal autoregressive Mixture-of-Experts (MoE) model that accepts text and image inputs and generates text. Its distinguishing feature is a fixed-depth loop: the 12 middle layers of a 24-layer decoder run three times per token with shared weights. The model therefore stores 24 decoder layers but applies 48 layer instances per token. It has 26.4B total parameters and a context window of up to 1,048,576 tokens.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Autoregressive multimodal looped Transformer with sparse MoE feed-forward layers. |
| Inputs / outputs | Text and images in; text out. |
| Text backbone | 24 stored decoder layers, hidden size 2,304. |
| Loop layout | Layers 0–5 run once; layers 6–17 run three times with shared weights; layers 18–23 run once. |
| Layer applications | 48 per token: 6 + (12 × 3) + 6. |
| Attention | 20 sliding-window layers and 4 full-attention layers; 24 query heads, 8 key/value heads, head dimension 128. Sliding window: 1,024 tokens. |
| MoE | 128 routed experts per layer; top 8 experts selected per token; no shared expert. |
| Parameters | 26.4B total. |
| Vision encoder | 23-layer ViT; image features are projected into the text model's 2,304-dimensional space. |
| Context | Up to 1,048,576 tokens. |

## Inference path

1. Text is embedded by the language model. Images are processed by the vision encoder and projected into the language model's hidden space, where image and text representations are processed together.
2. The prelude (layers 0–5) processes the input once.
3. The loop core (layers 6–17) runs three passes using the same layer weights. Each pass starts from the prelude output. Beginning with the second pass, every core sublayer also receives learned messages from the previous pass.
4. The coda (layers 18–23) processes the result of the third core pass.
5. The language-model head produces the next token; generation repeats autoregressively.

```text
Text ───────────────────────────────────────┐
Image → 23-layer ViT → projection ──────────┴→ text model
                                                │
                      ┌─ Prelude: layers 0–5 ──┤ (once)
                      │                         ↓
                      └──────────────────→ [Core: layers 6–17] ── pass 1
                                             ↑ messages from pass 1
                                           [Core: layers 6–17] ── pass 2
                                             ↑ messages from pass 2
                                           [Core: layers 6–17] ── pass 3
                                                ↓
                                      Coda: layers 18–23 → logits
```

The core is not a plain recurrent chain in which the final hidden state of pass *p* simply becomes the initial state of pass *p* + 1. All passes start from the prelude output; information from an earlier pass reaches the next pass through its message paths. The three visits to each core layer reuse that layer's weights, but are distinct computation steps.

## Components

### Block Attention Residuals

The 24 layers are divided into four six-layer blocks. Rather than accumulating all layer outputs in one conventional residual stream, the model maintains block representations. A block representation is the accumulated output of its layers; each layer uses learned attention to read a mixture of available block representations. This depth-wise attention is separate from the layer's attention over sequence positions.

Conceptually, for layer *l*, its depth-wise input is a learned weighted mixture of block states:

```text
x_l ≈ Σ_i α_(l,i) · RMS(v_i)
```

where *v_i* is a block representation and *α_(l,i)* is an attention weight. This is a simplified view of the block attention residual operation, not the complete implementation formula.

The design builds on **Block Attention Residuals** (Block AttnRes): learned, input-dependent attention over earlier layer outputs, grouped into blocks to limit the memory and communication cost of attending over every individual layer. Goodfire's analysis of Inkling 2 Mini describes the same two information-flow axes: depth-wise reads across blocks and cross-loop reads across passes.

### Cross-loop messages and controllers

On passes two and three, each of the 12 core layers receives four distinct messages: one each for the attention query, key, and value inputs, and one for the MLP input. Each message is read from the two block outputs produced by the previous pass, using a learned query associated with the layer and input type.

A rank-64 controller merges each message with its current input. The vLLM implementation describes the merge as:

```text
h   = W_down · [RMS(input), RMS(message)]
out = (1 − tanh(W_forget · h)) ⊙ input
    + tanh(W_gain · h) ⊙ message
```

The gates control how much each message contributes. Since there are 12 core layers and four message inputs per layer, a later pass reads 48 messages per token.

### Sequence attention and short convolutions

Each decoder layer has an attention sublayer and an MoE sublayer. Twenty layers use hybrid sliding attention and four use full attention, at indices 5, 11, 17, and 23. Sliding layers use a 1,024-token window. The attention implementation uses relative-position information, a gate and sink, and short convolutions with kernel size 4.

The attention layout and the block-attention residual path serve different purposes: sequence attention mixes information across token positions, while block attention residuals mix information across network depth.

### Mixture-of-Experts

Each layer routes each token to 8 of 128 experts. The full expert set contributes to stored model size, while only selected experts are active for a token.

### Vision encoder

Images are encoded by a 23-layer Vision Transformer and projected to the language model's hidden size of 2,304. The vision encoder has hidden size 1,024, 16 attention heads, a 20-pixel native patch size, and a projection MLP with hidden dimension 4,096. Inkling 2 Mini outputs text rather than image tokens.

## Efficiency, rationale, and tradeoffs

| Design | Intended benefit | Cost or constraint |
| --- | --- | --- |
| Three-pass middle-layer loop | Adds serial computation per token without storing three copies of the core weights; may reduce the amount of reasoning that must be emitted as text. | Re-executes the core for every generated token and maintains per-pass cache state. It is not automatically lower-latency than a conventional model with similar parameter count. |
| Block attention residuals | Lets layers select useful earlier block representations rather than relying only on a fixed residual sum. | Adds learned depth-wise reads and block state. |
| Sparse MoE | Uses only 8 of 128 experts for each token. | The full expert weights still need to be stored; repeated passes increase active computation. |
| Hybrid local/full attention | Keeps local token interactions bounded while retaining four full-attention layers. | Local layers have a finite 1,024-token window; full-attention and cache costs remain relevant for long contexts. |

## Sources

- Thinking Machines, [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/).
- Thinking Machines, [Inkling 2 Mini Model Card](https://thinkingmachines.ai/model-card/inkling-2-mini/).
- Thinking Machines, [Inkling 2 Mini weights and checkpoint config](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [raw `config.json`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/raw/main/config.json).
- vLLM, [Inkling 2 Mini on vLLM: Day-0 Support for a Looped Model](https://vllm.ai/blog/2026-11-20-inkling2-mini) — pass/message semantics and controllers.
- SGLang implementation: [`inkling2.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/inkling2.py), [`inkling2_attn_res.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/inkling_common/inkling2_attn_res.py), [`inkling2_attn.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/inkling_common/inkling2_attn.py), [`inkling2_moe.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/inkling_common/inkling2_moe.py), and [`inkling2_sconv.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/inkling_common/inkling2_sconv.py).
- Kimi Team, [Attention Residuals](https://arxiv.org/abs/2603.15031).
- Dehghani et al., [Universal Transformers](https://arxiv.org/abs/1807.03819).
- Goodfire, [Interpreting Inkling 2 Mini](https://www.goodfire.com/research/interpreting-inkling-2-mini/).
