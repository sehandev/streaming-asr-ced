# NVIDIA Nemotron 3.5 Super VL Architecture

## Summary

Nemotron 3.5 Super VL is a multimodal, autoregressive Mixture-of-Experts (MoE) model. It accepts text, images, and video, and generates text. Its language backbone combines Mamba-2 layers, Transformer attention layers, and LatentMoE layers. A C-RADIO vision encoder and a vision-language connector convert visual inputs into representations the language backbone can process. The model supports context lengths up to 1M tokens.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Autoregressive vision-language MoE model. |
| Inputs / outputs | Text, images, and video in; text out. |
| Language backbone | Hybrid Mamba-2 and Transformer architecture with LatentMoE feed-forward layers. |
| Vision path | C-RADIO vision encoder followed by a vision-language connector. |
| MoE | 512 routed experts per MoE layer; uses LatentMoE. |
| Context length | Up to 1,000,000 tokens, including text and visual input representations. |

## Inference path

1. Text is tokenized into language-model representations.
2. Images and sampled video frames are processed by the C-RADIO vision encoder. The vision-language connector maps the visual features into the language backbone's representation space.
3. Text and visual representations are processed together by the hybrid language backbone. Mamba-2 layers update recurrent sequence state, attention layers read from attention KV state, and LatentMoE layers apply routed expert transformations.
4. The language-model head generates text autoregressively.

Video is supplied as sampled frames and shares the context window with text, conversation history, tool results, and generated output.

## Components

### C-RADIO vision encoder and connector

The vision path consists of a C-RADIO encoder and a vision-language connector. The encoder converts images or video frames into visual features; the connector projects these features into representations consumable by the language backbone. Visual and text representations then share the same downstream language model, which produces text responses.

### Hybrid Mamba-2 and attention backbone

The backbone interleaves Mamba-2 and Transformer attention layers. They provide complementary sequence-mixing mechanisms:

- **Mamba-2** updates a fixed-size recurrent state as tokens are processed. Its state does not grow with the context length.
- **Attention** uses queries and stored key/value (KV) representations to directly read from earlier positions. Its KV cache grows with the attended context.

The combination gives the backbone a recurrent path for efficient sequence processing and attention paths for direct token-to-token interactions. The technical report describes Nemotron 3.5 Super as using fewer attention layers than the Qwen models in its serving comparison, leaving more sequence mixing to Mamba-2. It does not specify a fixed repeating layer schedule for this VL checkpoint in the model-card architecture summary.

### Latent Mixture-of-Experts (LatentMoE)

MoE layers route each token through selected experts rather than applying every expert to every token. Nemotron 3.5 Super VL uses 512 routed experts per MoE layer and applies NVIDIA's LatentMoE design to the routed expert path.

In standard MoE, the routed expert computation operates on the model's full hidden dimension. LatentMoE first projects a token representation from hidden dimension *d* into a smaller latent dimension *ℓ*, performs routing and expert computation in that latent space, then projects the result back to dimension *d*:

```text
token representation (d)
    → latent down-projection (ℓ)
    → routed experts in latent space
    → latent up-projection (d)
```

The smaller routed representation reduces expert weight traffic and the data exchanged when tokens are dispatched to experts across devices. NVIDIA describes using this saving to support more experts and more active experts at a similar inference budget. Non-routed operations, including the routing gate and shared-expert computation, remain in the original hidden dimension.

## Efficiency and tradeoffs

| Design | Efficiency benefit | Cost or constraint |
| --- | --- | --- |
| Mamba-2 layers | Maintain a fixed-size recurrent state instead of a per-token KV entry for every prior position. | A fixed state cannot provide the same direct access to arbitrary past token representations as attention. |
| Attention layers | Provide direct query-based access to past token representations. | Attention KV state grows with context length. |
| LatentMoE | Runs routed expert computation and expert dispatch in a smaller latent dimension, reducing routed weight traffic and expert-parallel communication. | Adds down- and up-projections; total model memory still depends on the expert count, active experts, precision, and runtime state. |
| C-RADIO vision path | Enables image and video-frame features to be processed alongside text by the language model. | Visual representations consume part of the shared context and inference resources. |
| 1M-token context | Supports long documents, video-frame sequences, and extended agent histories. | Actual usable context and concurrency depend on the deployment's memory budget and serving configuration. |

## Sources

- NVIDIA, [Nemotron 3.5 Super VL 120B-A12B BF16 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16).
- NVIDIA, [Nemotron 3.5 Super and Lightning technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf), especially §§1, 2, and 5.
- NVIDIA, [Nemotron 3 white paper](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-White-Paper.pdf), §2.2, for the LatentMoE design and its comparison with standard MoE.
