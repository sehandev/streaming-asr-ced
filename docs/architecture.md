# Multilingual Streaming ASR Architecture Specification

<p align="center"><a href="architecture-anatomy.html"><strong>Open the interactive architecture figure →</strong></a><br>Explore the streaming transport, two-pass decoder loop, and silence rollback.</p>

## 1. Overview & Design Goals

This document specifies a **40-language real-time streaming Automatic Speech Recognition (ASR)** architecture derived from **`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** (`Nemotron-3.5-Lightning` 52-layer backbone, `d = 2688`).

Rather than shrinking or discarding middle backbone layers, this design **preserves all 52 layers of pretrained multilingual knowledge** while:
1. Cutting per-token backbone depth for raw audio frames to **36.5% (`19 / 52` layers — 2.74× fewer backbone layers per audio frame)** via a **Causal Encoder–Decoder (CED)** split aligned with DeepSeek-V4.1-Flash's first-`Full` gateway design (amortizing to **`63.8%` / `1.57×`** on default `480 ms` 6-frame chunks and **`52.9%` / `1.89×`** on `800 ms` 10-frame catch-up chunks once `<A>` and the 66-layer `</A>` decode trigger are included).
2. Expanding decoder effective depth from **52 → 66 layers (`1.27×`)** via an Inkling 2 Mini-style **symmetric 2-block (`7L + 7L = 14L`) × 2-pass message-based loop** and full-decoder **Block Attention Residuals (`L23–L52` + `Post-L52`)**, with virtually **zero weight VRAM multiplication**.
3. Retaining **`relu2` (Squared ReLU)** and **`top-6` routed experts** to preserve direct 2-matrix weight compatibility (including **direct truncated-SVD initialization** into `LatentMoE` without adding an uninitialized third gate matrix) and native **`NVFP4` micro-scaling + QAD** quantization friendliness.

### Target Constraints & Architectural Summary

| Dimension | Finalized Specification | Reference / Rationale |
| --- | --- | --- |
| **Task** | 40-language real-time streaming ASR (transcription only) | Diarization branch, CTC adapter & MTP heads removed |
| **Base Checkpoint** | `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`d = 2688`, 52L) | Preserves 40-lang Audio Encoder, Connector, Embeddings, LM Head, and full 52L depth |
| **Topology** | **CED Topology A (Candidate 2 Split):** `L01–L19` (Causal Encoder) → `L20–L21` (Decoder Prelude) → `L22–L35` (Loop Core ×2: Block A + Block B) → `L36–L52` (Coda: Block C + Block D) | Exact 4-point `* → E` Attention alignment (`L20–21, L27–28, L34–35, L43–44`) matching Inkling 2 Mini |
| **Audio Perception Frontend** | Inherited 32L Transformer ASR Encoder (`d = 1280`, shift-relative RoPE, ~0.6B) + Chunk-Causal Mask (`480 ms` default / `160 ms` low-latency / `800 ms` catch-up) + Fixed Left-Context KV Cache + Linear (`1280 → 2688`) | Preserves 40-lang acoustic representations; shift-relative RoPE enables unbounded multi-hour streaming; no Diarization or CTC |
| **Streaming Protocol** | **Single-Stream Interleaved CED** (DeepSeek-V4.1 native `H_19` `4:1` compression) · Special-token-inclusive `4k`-aligned blocks · Immediate full `L00–L52` rollback on `<SILENCE>` | Multi-turn serving compatible; zero cross-turn audio/text mixing in `4:1` slots; removes silence completely from the model's acoustic + backbone stream |
| **Decoder Loop** | **Message-based 2-pass loop** over `L22–L35` (`Block A: 7L` + `Block B: 7L`) | Symmetric `MEMEM*E × 2`; ~0% weight VRAM duplication |
| **Residual & Cross-Depth** | **Block Attention Residuals** across `L23–L52` + `Post-L52` (block deltas `v_{p,A}, v_{p,B}, v_C, v_D` + Prelude `v_0`; key-only `RMSNorm`) + Rank-64 Zero-Init Cross-Loop Controllers (`L22–L35`) | Matches Inkling 2 Mini full-decoder Block AttnRes; preserves relative block-norm ratios through Pre-`RMSNorm`; stable start at `out = input` |
| **Sequence State** | `L01–L19` & `L36–L52`: Inherited **Mamba-2** (`L06, L13` GQA SWA `W = 512`)<br>`L22–L35` Core (6 recurrent layers): **RDA** + Depthwise **Causal Conv (`k = 4`)** | Decoupled erase/write gates & channel-wise decay prevent noise memory corruption; `L06/L13` SWA keeps Stage 1 strictly $O(1)$ |
| **Global Attention (`L20, L27, L34, L43`)** | **CSA2**: Sparse + `4:1` KV Compression + Cross-Layer/Pass Sharing (`L20 Full`, `L27 Reindex [P1 & P2]`, `L34 Reindex [P1] / Cross-Pass Reuse [P2]`, `L43 Reindex`) + **Gated Latent Attention (`NoPE`)** | Single `Full` scan at `L20` builds global KV & candidate pool for all deeper layers & Pass 2; `L34` Pass 2 reuses `L34` Pass 1 Top-K indices (GLM-5.4 style) |
| **Local Attention (`L20, L27, L34, L43`)** | **Sliding Window Attention (`W = 256`)** with **GQA (`32Q / 4KV`)** + **`ALiBi`**: `L20` attends over uncompressed `H_19` (audio + text); `L27, L34, L43` attend over decoder `[</A> + text]` | `L20` directly compensates `4:1` global compression on the active acoustic frontier; `L27/34/43` track fresh per-pass text context |
| **FFN / MoE** | **`LatentMoE`** (`d = 2688 → l = 672`, 128 routed experts, **`top-6`**) + **1 Shared Expert** (`d = 2688`) + Learned Router | Direct truncated-SVD initialization from 2-matrix `relu2` weights; reduces routed-expert VRAM/comm ~4× and routed MACs ~3.2× |
| **FFN Activation** | **`relu2`** ($\max(0, x)^2$, 2-matrix FFN) | 2/3 weight bandwidth vs 3-matrix GLU; one-sided high sparsity pairs natively with **NVFP4** 16-element micro-scaling |
| **Output & Deployment** | Inherited Untied Multilingual **LM Head** | Supports **BF16 / FP8 / NVFP4** weights + **NVFP4 Global KV** deployment |

---

## 2. High-Level Data Flow & 52-Layer Split Map

The baseline `Nemotron-3.5-Lightning` 52-layer pattern (`M` = Mamba-2, `E` = MoE, `*` = Attention):

```text
L01–L19 (19L): (M E M E M * E) × 2 + M E M E M       [9M · 8E · 2* (L06, L13)]  → Causal Encoder
L20–L21  (2L): * E                                    [0M · 1E · 1* (L20)]       → Decoder Prelude (CSA2 Full → v_0)
L22–L28  (7L): M E M E M * E                          [3M · 3E · 1* (L27)]       → Loop Core · Block A (×2 passes → v_{p,A})
L29–L35  (7L): M E M E M * E                          [3M · 3E · 1* (L34)]       → Loop Core · Block B (×2 passes → v_{p,B})
L36–L44  (9L): M E M E M E M * E                      [4M · 4E · 1* (L43)]       → Decoder Coda · Block C (Final Grounding → v_C)
L45–L52  (8L): M E M E M E M E                        [4M · 4E · 0*]             → Decoder Coda · Block D (Output Refinement)
```

### End-to-End Inference Diagram

```text
[16 kHz Streaming Multilingual Audio]
   │  128-bin Log-Mel + 8× Frame Stacking (80 ms/frame, 12.5 frames/s)
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 0 · Audio Perception Encoder (Inherited ~0.6B, Diarization/CTC ×) │
│   32-layer Transformer ASR Encoder (d = 1280, shift-relative RoPE)      │
│   + Chunk-Causal Mask (480ms / 160ms / 800ms catch-up + left KV cache)  │
│   + Inherited Linear Connector (1280 → 2688)                            │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼  Audio Embeddings (d = 2688)
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 1 · Causal Encoder (Inherited L01–L19, 19L, 1× Pass)              │
│   (M E M E M * E) × 2 + M E M E M   [9 Mamba-2 · 8 MoE · 2 SWA(W=512)]  │
│   • Unified interleaved stream: [<A>, a1..a_{4k-2}, </A>, t1..tm,       │
│     <WAIT>, (<WAIT> pad...)] (every audio & non-empty text turn is 4k)  │
│   • ALL tokens produce H_19 → sequential 4:1 compressed into Global KV  │
│   • Only </A> (trigger) & t1..tm enter Stage 2                          │
│     (<A>, a_i, and all 1–4 <WAIT> tokens stop at L19)                   │
└───────────────────────────┬──────────────────────────┬──────────────────┘
                            │ H_19 (Unified Global KV  │ h_19 of </A> &
                            │ & L20 Local SWA source)  │ text tokens t1..tm
                            ▼                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 2 · Decoder Prelude (L20–L21, 2L, 1× Pass — Gateway & Anchor)     │
│   • L20 (*): CSA2 [Full] (Global Gated MLA NoPE + Local SWA on H_19)    │
│              Projects 4:1 compressed global KV from H_19 & builds       │
│              hierarchical candidate pool + initial Top-K ONCE;          │
│              Local SWA (W=256, ALiBi) reads recent uncompressed H_19    │
│   • L21 (E): MoE (relu2, top-6) → emits anchored Block 0 state (v_0)    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼  v_0 (Stable Prelude Output)
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 3 · Decoder Loop Core (L22–L35, 14L × 2 Passes — </A> + Text)     │
│   • Block A (L22–L28, 7L): 3×RDA(Conv4) · 3×LatentMoE · L27 CSA2        │
│   • Block B (L29–L35, 7L): 3×RDA(Conv4) · 3×LatentMoE · L34 CSA2        │
│   • Pass 1 starts from v_0 → commits block deltas (v_{1,A}, v_{1,B})    │
│   • Pass 2 restarts from v_0; EVERY Core layer (L22–L35) reads cross-   │
│     loop messages from (v_{1,A}, v_{1,B}) via rank-64 zero-init ctrl    │
│   • Depth-wise mixing: Block AttnRes (v_0, v_{p,A}, partial_b)          │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼  (v_0, v_{2,A}, v_{2,B})
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 4 · Decoder Coda & Output (L36–L52, 17L, 1× Pass)                 │
│   • Block C (L36–L44, 9L): 4×Mamba-2 · 4×MoE · L43 CSA2 [Reindex]       │
│     Block AttnRes(v_0, v_{2,A}, v_{2,B}, [partial_C]) → commits v_C     │
│   • Block D (L45–L52, 8L): 4×Mamba-2 · 4×MoE                            │
│     Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, [partial_D]) → commits v_D│
│   • Post-L52 Read: Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, v_D)       │
│     → Final RMSNorm → Inherited Untied Multilingual LM Head             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
               [Streaming Multilingual Transcript Tokens]
```

### Why the `L19 / L20–L21 / L22–L35 / L36–L52` Split Is Optimal

1. **Exact Match to DeepSeek-V4.1-Flash's First-`Full` Gateway:**
   - The first `Full`-mode CSA2 layer (`L20`) sits immediately at the CED boundary (`H_19`) and **outside the loop** (executed once in Prelude). It performs the decoder's only $O(T)$ context scan to materialize global KV and the hierarchical candidate pool. All downstream `CSA2` layers—including both passes of the Loop Core and the Coda—operate strictly in $O(\text{pool})$ **`Reindex` / `Reuse`** modes.
   - Audio frames traverse `32L Audio Encoder + 19L Causal Encoder = 51L` before `H_19`, ensuring high semantic abstraction and high indexer recall at `L20`, while cutting per-frame backbone depth to **`19 / 52 = 36.5%` (2.74×)** (`63.8%` / `1.57×` chunk-amortized on default 6-frame `480 ms` chunks including `<A>` and the 66-layer `</A>` trigger).
2. **Exact 4-Point Attention & Block AttnRes Isomorphism with Inkling 2 Mini:**
   - Inkling 2 Mini places its 4 Full Attention layers at **Prelude end · Block A end · Block B end · Coda** and extends Block Attention Residuals through the Coda.
   - This split places its 4 Decoder `CSA2` (`* → E`) landmarks in exact 1:1 correspondence: **`L20–L21` (Prelude: `Full` + MoE → `v_0`) · `L27–L28` (Block A end: `Reindex` [P1 & P2] + LatentMoE → `v_{p,A}`) · `L34–L35` (Block B end: `Reindex` [P1] / Cross-Pass `Reuse` [P2] + LatentMoE → `v_{p,B}`) · `L43–L44` (Coda Block C end: `Reindex` + MoE → `v_C`)**, followed by Coda Block D (`L45–L52` → `v_D`) and a final `Post-L52` Block AttnRes read before Final `RMSNorm`.
3. **Symmetric `7L + 7L` Core & Final Audio Grounding in Coda:**
   - `Block A (L22–L28)` and `Block B (L29–L35)` are identical `MEMEM*E` (7-layer) blocks, terminating at `L28` (`v_{p,A}`) and `L35` (`v_{p,B}`).
   - Keeping `L43` inside Coda Block C lets the decoder run one **final audio grounding check** against `H_19` after 2-pass refinement, suppressing multilingual proper-noun and spelling hallucinations.
4. **Bottom-of-Decoder Stability (Topology A):**
   - Generated text tokens pass through inherited `L01–L19` before entering `L20–L21`, preserving exact pretrained hidden-state alignment during Phase 1a/1b warm-up and providing a smooth starting point for Phase 1c CED and Phase 2 streaming adaptation.

---

## 3. Stage-by-Stage Specification

### Stage 0: Audio Perception Encoder
- **Frontend:** 16 kHz waveform → 128-bin log-mel spectrogram → `8×` frame stacking (`80 ms/frame`, `45,000` frames/hour).
- **Backbone:** Inherited 32-layer Transformer ASR encoder (`d = 1280`, ~0.6B).
- **Streaming Adaptation:** Weights and layer structure remain untouched; attention masks are adapted to **Chunk-Causal Masks** (`480 ms` = 6 frames default, `160 ms` = 2 frames low-latency, or `800 ms` = 10 frames catch-up) with a **fixed left-context KV cache** using **shift-relative RoPE position re-indexing** so positional embeddings remain strictly bounded and drift-free over multi-hour (`45,000+`-frame) continuous streams.
- **Connector:** Inherited linear projection (`1280 → 2688`).
- **Removed:** Nemotron 3 Diarization branch, sinusoidal speaker kernel, and CTC head.

### Stage 1: Causal Encoder (`L01–L19`, 19 Layers, 1 Pass)
- **Structure:** Inherited `L01–L19` (`(MEMEM*E) × 2 + MEMEM`): 9 Mamba-2, 8 `relu2` MoE (`top-6` + 1 shared), and 2 GQA Attention layers (`L06`, `L13`) bounded by a **Sliding Window (`W = 512`)** so Stage 1 memory remains strictly $O(1)$ across multi-hour streams.
- **Behavior:** Audio blocks (`[<A>, a_1..a_{4k-2}, </A>]`) and non-empty text blocks (`[t_1..t_m, <WAIT>, (<WAIT> pad...)]`) pass causally through `L01–L19` once as a unified interleaved stream, producing `H_19` (the shared source for `4:1` `CSA2` Global KV and `L20` uncompressed local SWA). Strictly **`</A>`** (decode trigger) and emitted text tokens (**`t_1..t_m`**) proceed to `Stage 2 (L20–L52)`; `<A>`, audio frames `a_i`, and all `1–4` `<WAIT>` tokens (emitted first `<WAIT>` + `0–3` pads) stop at `L19`. When `m = 0` (`<WAIT>` or `<SILENCE>` emitted immediately at `</A>`), `0` text tokens are appended to `L01–L19`.

### Stage 2: Decoder Prelude (`L20–L21`, 2 Layers, 1 Pass)
- **`L20 (*)` — `CSA2 [Full]`:**
  - **Global Branch:** Projects `4:1` sequence-compressed global latent KV (`d_c = 512`, `NoPE`) and indexer keys (`d_idx = 128`) from `H_19`, and runs the decoder's sole full-context scan to construct the **hierarchical candidate pool** and initial Top-K.
  - **Local Branch (`W = 256`, GQA `32Q/4KV`, `ALiBi`):** Attends directly over the most recent `W = 256` **uncompressed `H_19` tokens (audio + text)**, preserving exact acoustic-text alignment on the active frontier and compensating for `4:1` global compression.
- **`L21 (E)` — MoE (`relu2`, `top-6` + 1 shared):**
  - Refines the newly audio-grounded representation to emit the stable **Prelude anchor state `v_0` (`Block 0`)**.

### Stage 3: Decoder Loop Core (`L22–L35`, 14 Layers × 2 Passes)

#### Layer-by-Layer & 2-Pass CSA2 Schedule

| Layer(s) | Block | Module Type | Pass 1 | Pass 2 |
| --- | --- | --- | --- | --- |
| **`L22`** | Block A (Entry) | **`RDA`** + `Causal Conv(k=4)` | Starts from `v_0` (no `partial_A`); updates Pass 1 state | Restarts from `v_0` + Pass 1 cross-loop msg |
| `L23, L25` | Block A | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, partial_A)`; routed in `l = 672` | `Block AttnRes(v_0, partial_A)` + Pass 1 cross-loop msg |
| `L24, L26` | Block A | **`RDA`** + `Causal Conv(k=4)` | `Block AttnRes(v_0, partial_A)`; updates Pass 1 state | `Block AttnRes(v_0, partial_A)` + Pass 1 cross-loop msg |
| **`L27`** | Block A (Attn) | **`CSA2`** (`Gated MLA NoPE` + `SWA ALiBi`) | `Block AttnRes(v_0, partial_A)`; **`Reindex`** (pool only) | `Block AttnRes(v_0, partial_A)`; **`Reindex`** (pool only) + Pass 1 cross-loop msg |
| **`L28`** | **Block A End** | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, partial_A)` → commits block delta **`v_{1,A}`** | `Block AttnRes(v_0, partial_A)` + Pass 1 cross-loop msg → commits **`v_{2,A}`** |
| **`L29`** | Block B (Entry) | **`RDA`** + `Causal Conv(k=4)` | `Block AttnRes(v_0, v_{1,A})` (no `partial_B`) | `Block AttnRes(v_0, v_{2,A})` (no `partial_B`) + Pass 1 cross-loop msg |
| `L30, L32` | Block B | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, v_{1,A}, partial_B)`; routed in `l = 672` | `Block AttnRes(v_0, v_{2,A}, partial_B)` + Pass 1 cross-loop msg |
| `L31, L33` | Block B | **`RDA`** + `Causal Conv(k=4)` | `Block AttnRes(v_0, v_{1,A}, partial_B)` | `Block AttnRes(v_0, v_{2,A}, partial_B)` + Pass 1 cross-loop msg |
| **`L34`** | Block B (Attn) | **`CSA2`** (`Gated MLA NoPE` + `SWA ALiBi`) | `Block AttnRes(v_0, v_{1,A}, partial_B)`; **`Reindex`** (pool only) | `Block AttnRes(v_0, v_{2,A}, partial_B)`; **Cross-Pass `Reuse`** (`L34` Pass 1 Top-K, zero indexer cost) + Pass 1 cross-loop msg |
| **`L35`** | **Block B End** | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, v_{1,A}, partial_B)` → commits block delta **`v_{1,B}`** | `Block AttnRes(v_0, v_{2,A}, partial_B)` + Pass 1 cross-loop msg → commits **`v_{2,B}`** |

#### Core Operator Specifications (`d = 2688`)

1. **Raon Delta Attention (`RDA`) + Causal Convolution** *(6 layers: `L22, L24, L26, L29, L31, L33`)*
   - **Heads:** `24 heads × head_dim 128` (`3072 → 2688` output projection; Triton/FLA-friendly `head_dim = 128`).
   - **Short Conv:** Depthwise causal 1D convolution (`kernel_size = 4`) on `Q`, `K`, and `V`.
   - **State Update:** Channel-wise diagonal decay $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ with **decoupled erase ($g_{\text{erase}}$) and write ($g_{\text{write}}$) gates**:
     $$\widetilde{S}_t = S_{t-1}\operatorname{Diag}(\boldsymbol{\alpha}_t), \qquad S_t = \widetilde{S}_t - g_{\text{erase}}(\widetilde{S}_t k_t)k_t^\top + g_{\text{write}}\, v_t k_t^\top$$

2. **CSA2: Global `Gated MLA (NoPE)` + Local `SWA (GQA + ALiBi)`** *(4 Decoder layers: `L20, L27, L34, L43`)*
   - **Global Branch (`Gated Latent Attention`, `NoPE`):**
     - `4:1` sequence-compressed global KV projected once from `H_19` at `L20`, shared across `L20, L27, L34, L43` and both loop passes.
     - **Indexing Schedule:** `L20` runs **`Full`** (builds global KV + candidate pool); `L27` runs **`Reindex`** in both Pass 1 and Pass 2; `L34` runs **`Reindex`** in Pass 1 and **Cross-Pass `Reuse`** in Pass 2 (reusing `L34` Pass 1's Top-K indices, GLM-5.4 style); `L43` runs **`Reindex`** in Coda Block C.
     - Latent widths: `d_c = 512` (KV), `d_q = 672` (Query); sigmoid output gate; **pure `NoPE`** (zero decoupled RoPE channels, clean latent matrix absorption, unbounded streaming extrapolation).
   - **Local Branch (`Sliding Window Attention`, `W = 256`, `GQA 32Q/4KV`, `head_dim = 128`, `ALiBi`):**
     - **`L20` (Prelude):** Reads the most recent `W = 256` **uncompressed `H_19` tokens (audio + text)** to provide lossless monotonic audio-text alignment on the active frontier despite `4:1` global compression.
     - **`L27, L34, L43` (Core & Coda):** Each layer attends over its own most recent `W = 256` decoder representations (`</A>` + text), refreshed on every pass for refined local textual coherence.
     - **`ALiBi`:** Fixed per-head geometric slopes $m_h$ (zero learnable parameters) providing strong recency bias and shift-invariant streaming stability.

3. **Message-Based 2-Pass Loop & Full-Decoder Block Attention Residuals (`L23–L52` + `Post-L52`)**
   - **Block States (Block-Delta Semantics):** `v_0` is the cumulative Prelude output (`h_21`). Within each subsequent block `b ∈ {A, B, C, D}`, `partial_b` accumulates **only that block's sublayer outputs** ($\text{partial}_b \leftarrow \text{partial}_b + f_l(\operatorname{RMSNorm}_l(x_l))$, without re-adding $x_l$), and commits as the **block delta** `v_{p,A}` (`L28`), `v_{p,B}` (`L35`), `v_C` (`L44`), and `v_D` (`L52`) at block end.
   - **Block Attention Residuals (`L23–L52` + `Post-L52`):** Every layer `l` forms its depth-wise input over all preceding completed block states plus (for non-entry layers within a block) its current block's non-empty `partial_b` accumulator — **omitting empty `partial_b` on block-entry layers** (`L22` starts directly from `v_0` with no query; `L29` reads `[v_0, v_{p,A}]`; `L36` reads `[v_0, v_{2,A}, v_{2,B}]`; `L45` reads `[v_0, v_{2,A}, v_{2,B}, v_C]`). After `L52` commits `v_D`, a **final `Post-L52` read** (`x_out`, query `q_out`) aggregates `[v_0, v_{2,A}, v_{2,B}, v_C, v_D]` before Final `RMSNorm`:
     $$\alpha_{l,i} = \operatorname{softmax}_i\!\bigl(q_l^\top \operatorname{RMS}(v_i)\bigr), \qquad x_l = \sum_i \alpha_{l,i}\, v_i$$
     Applying `RMSNorm` **only to the attention keys** (while averaging **unnormalized** `v_i` values) preserves **relative block-norm ratios**, so uniform zero-init ($q_l = 0 \Rightarrow x_l = \frac{1}{K}\sum v_i$) reproduces the pretrained residual direction after each layer's Pre-`RMSNorm` and Final `RMSNorm` (up to negligible $\epsilon$ scaling).
   - **Cross-Loop Messages (Pass 2, `L22–L35`):** Every Core layer (`L22–L35`) reads learned messages from `(v_{1,A}, v_{1,B})` and merges via a rank-64 zero-initialized controller:
     $$h = W_{\text{down}} [\operatorname{RMS}(\text{input}), \operatorname{RMS}(\text{message})], \qquad \text{out} = \bigl(1 - \tanh(W_{\text{forget}} h)\bigr) \odot \text{input} + \tanh(W_{\text{gain}} h) \odot \text{message}$$
   - `W_gain = 0` and `W_forget = 0` at initialization ensure Pass 2 starts smoothly at `out = input` without disrupting the pretrained backbone.

4. **LatentMoE + Shared Expert + `relu2` (`top-6`)** *(Core MoE layers: `L23, L25, L28, L30, L32, L35`)*
   - **Activation:** **`relu2`** ($\max(0, x)^2$) — 2-matrix FFN (`W_up`, `W_down`), preserving 2/3 weight bandwidth vs 3-matrix GLU and high one-sided sparsity suited for **NVFP4** 16-element micro-scaling.
   - **Latent Space:** Down-project `d = 2688 → l = 672` (`4:1`), execute `128` routed experts (`top-6` active via learned router in full `d = 2688`), up-project `672 → 2688`. Reduces routed-expert weight VRAM/communication by ~4× and routed MACs by ~3.2× (after accounting for latent down/up projections).
   - **Direct Truncated-SVD Initialization:** Because both the baseline MoE and target `LatentMoE` use **2-matrix `relu2`** (`W_up`, `W_down`), pretrained `L22–L35` experts can be directly warm-started via rank-672 truncated SVD into shared latent projections + latent experts without introducing an uninitialized third gate matrix (with approximation error recovered in Phase 1a distillation).
   - **Shared Expert:** `1` shared expert operating in full `d = 2688` with `relu2` (directly inherited from pretrained shared experts).

### Stage 4: Decoder Coda & Output Head (`L36–L52`, 17 Layers, 1 Pass)
- **`Block C` (`L36–L44`, 9L):** `M E M E M E M * E` — `L36` reads `Block AttnRes(v_0, v_{2,A}, v_{2,B})` (omitting empty `partial_C`), `L37–L44` read `Block AttnRes(v_0, v_{2,A}, v_{2,B}, partial_C)`, **`L43` (`CSA2 Reindex`)** runs a **final audio grounding check** against `H_19` after the 2-pass loop completes, and `L44` commits block delta **`v_C`**.
- **`Block D` (`L45–L52`, 8L):** `M E M E M E M E` — `L45` reads `Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C)` (omitting empty `partial_D`), `L46–L52` read `Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, partial_D)` across inherited Mamba-2 + `relu2` MoE refinement layers, and `L52` commits block delta **`v_D`**.
- **Final Read & Output Head:** **`Post-L52` `Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, v_D)`** (`x_out`) → Final `RMSNorm` → inherited untied 40-language **LM Head**.

---

## 4. Single-Stream Interleaved Streaming Protocol & Full-Pipeline Silence Eviction

Audio chunks and generated transcript tokens share a **single unified stream** through `Stage 1 (L01–L19)`, matching DeepSeek-V4.1-Flash's multi-turn prefill/decode runtime (`User Turn = Audio Chunk Prefill`, `Assistant Turn = Text Decode`) and applying **native sequential `4:1` compression** directly on `H_19`.

### 4.1 Special-Token-Inclusive `4k` Block Alignment

Every audio turn and every non-empty text turn—**including boundary and control tokens**—is aligned to an exact multiple of `4`, guaranteeing that sequential `4:1` compression on `H_19` naturally yields pure audio KV slots and pure text KV slots with **zero cross-turn modality mixing or cross-turn carry-over** (within an active text turn, `1–3` uncommitted tokens briefly stage in `H_19` until a 4-token group completes, while remaining immediately visible via `L20`'s uncompressed `W = 256` local SWA):

- **Control Tokens (reusing unused special token IDs):**
  - `<A>`, `</A>`: Audio chunk boundaries (`</A>` also triggers text decoding at `L20`).
  - `<WAIT>`: Speech-in-progress / end-of-chunk read signal (keep audio, pause decoding, wait for next audio chunk).
  - `<SILENCE>`: Pure silence / background noise signal (triggers immediate full-pipeline audio excision and state rollback).
  - `<EOS>`: End of streaming session.
- **Audio Block (`[<A>, a_1 .. a_{4k-2}, </A>]` = `4k` tokens):**
  - Because `<A>` and `</A>` occupy `2` tokens, audio frames are batched to **`4k - 2` frames** (`80 ms/frame`):
    - **Default (`480 ms`):** `6` frames → `[<A>, a_1..a_6, </A>]` = **`8` tokens** (`2` global KV entries).
    - **Low-Latency (`160 ms`):** `2` frames → `[<A>, a_1, a_2, </A>]` = **`4` tokens** (`1` global KV entry).
    - **Catch-Up (`800 ms`, `1120 ms`, ...):** `10, 14, ...` frames → `12, 16, ...` tokens (`3, 4, ...` global KV entries).
  - If frames accumulate during decoding to a non-aligned count, the ingress buffer briefly waits to complete the next `4k - 2` boundary (flushing with masked pooling/padding only at stream end).
- **Text Block (`[t_1 .. t_m, <WAIT>, (<WAIT> pad...)]` = `4n` tokens):**
  - Decoding (`L20–L52`) **stops immediately** as soon as `t_m` outputs the first `<WAIT>` (zero extra decoder latency; `<WAIT>` never enters `L20–L52`).
  - To close an exact `4n`-token block in `H_19`, the runtime immediately feeds **`1–4` `<WAIT>` tokens** (the emitted first `<WAIT>` plus `0–3` trailing pad `<WAIT>`s) in **one parallel micro-prefill into `L01–L19` only**:
    - Example (`m = 3`): `[t_1, t_2, t_3, <WAIT>]` = `4` tokens (`1` `<WAIT>` micro-prefilled into `L01–L19` only; `0` extra pads).
    - Example (`m = 2`): `[t_1, t_2, <WAIT>, <WAIT>]` = `4` tokens (`2` `<WAIT>`s micro-prefilled into `L01–L19` only).
  - If `m = 0` (`<WAIT>` or `<SILENCE>` emitted immediately at `</A>`): **`0` text tokens (`4 × 0`)** are appended to `L01–L19`.

### 4.2 VAD-Free Full-Pipeline Silence Excision (`<WAIT>` vs. `<SILENCE>`)

Separating `<WAIT>` (speech ongoing / mid-word lookahead) from `<SILENCE>` (pure silence / background noise) lets the model act as a 40-language neural VAD without an external VAD module. Whenever `<SILENCE>` is emitted, **that entire audio chunk is excised from the input stream across all stages (`Stage 0` + `L01–L52`)**, so the model perceives seamlessly stitched speech as if no silence ever occurred (works identically across `160 ms`, `480 ms`, and `800 ms` chunk sizes):

1. **Speech-in-Progress (`<WAIT>` with `0` text tokens):** Keep the audio chunk across `Stage 0` and `L01–L52` (`0` text tokens added to `L01–L19`) so partial word onsets are never lost.
2. **Any `<SILENCE>` Chunk (Immediate Full `L00–L52` Rollback):** Before each audio chunk begins, the runtime holds a lightweight pre-chunk state snapshot (tens of MiB per active stream). If `</A>` decodes `<SILENCE>`:
   - **Evict `CSA2` Global KV:** Drop the newly appended global KV entries for that silence chunk (`0` long-term KV growth).
   - **Rollback `Stage 0` Audio Encoder Cache:** Restore the pre-chunk left-context KV cache snapshot of the 32-layer Audio Perception Encoder so even the acoustic frontend sees cleanly stitched speech.
   - **Rollback `Stage 1` (`L01–L19`):** Restore all `9` Mamba-2 recurrent/conv states and pop the chunk from `L06`/`L13` (`W = 512`) KV caches.
   - **Rollback `Stage 2–4` Decoder States (`L20–L52`):** Pop the chunk from `L20`'s uncompressed `H_19` Local SWA (`W = 256`); restore all `12` Loop Core `RDA` + `Conv(k=4)` states (`L22–L35` × 2 passes) and all `8` Coda `Mamba-2` recurrent/conv states (`L36–L52`); and pop the `</A>` entry from all `5` Decoder Local SWA ring buffers (`L27` ×2, `L34` ×2, `L43`).

```text
[Speech Chunk 1 (6 frames = 480ms)]  → [<A>, a1..a6, </A>] (8 tok → 2 KV)
                                       └─ Decode: t1, t2, t3, <WAIT> → micro-prefill 1×<WAIT> in L01–L19 (4 tok → 1 KV)
[Onset Chunk 2 ("hel-")]             → [<A>, a7..a12, </A>] (8 tok → 2 KV)
                                       └─ Decode: <WAIT> (speech ongoing → KEEP chunk, 0 text tok)
[Silence Chunk 3+ (any silence)]     → Stage 0 + L01–L19 prefill + </A> L20–L52 decode → <SILENCE>
                                       └─ EVICT CSA2 KV + FULL ROLLBACK (Stage 0 + L01–L52 snapshot: 0 token/state cost!)
[Speech Chunk 4 ("-lo")]             → Sees Chunk 2 seamlessly stitched right before Chunk 4 across L00–L52
```

---

## 5. Parameter, Compute & VRAM Budget

### Weight & Active Compute Comparison

*(Component baseline: Audio Encoder `~0.6B`, 52L backbone `~3.3B` [`19L ≈ 1.2B`, `14L Pass 2 ≈ 0.85B`], Untied LM Head `~0.35B`, per-MoE `LatentMoE` active savings `~0.04B` after latent projections.)*

| Metric | Baseline `Nemotron-3.5-Transcribe` | **Core-LatentMoE (Default)** *(Core 6 MoE → LatentMoE; rest inherited)* | **Full-LatentMoE Variant** *(All 23 MoE SVD → LatentMoE)* | **Direct-Upcycle Variant** *(All 23 standard MoE kept)* |
| --- | --- | --- | --- | --- |
| **Effective Depth (Text)** | 52 layers (1.00×) | **66 layers (1.27×)** | **66 layers (1.27×)** | **66 layers (1.27×)** |
| **Audio Prefill Backbone Depth** | 52 layers / frame | **19 L/tok (36.5% · 2.74×)** per raw audio frame<br>**`63.8%` (`1.57×`)** chunk-amortized on 6-frame `480 ms` chunks incl. `<A>` + 66L `</A>` (`52.9%` on 10-frame `800 ms`; `118.3%` on 2-frame `160 ms`) | Same (`36.5%` raw / `63.8%` 6-frame amortized) | Same (`36.5%` raw / `63.8%` 6-frame amortized) |
| **Total Stored Parameters** | ~34.0B | **~27.5B** | **~11.9B** | ~33.0B |
| **Stored Footprint (FP8 / NVFP4)** | ~34 GB / ~18 GB | **~28 GB / ~15 GB** | **~12 GB / ~6.5 GB** | ~33 GB / ~17 GB |
| **Audio Prefill Active Params** | ~3.9B *(Audio 0.6B + 52L ~3.3B)* | **~1.8B** *(Audio 0.6B + 19L ~1.2B; ~2.2× lighter per raw audio token; ~2.7B/frame amortized on 6-frame chunks)* | **~1.5B** *(~2.6× lighter raw; ~2.2B/frame amortized on 6-frame chunks)* | ~1.8B *(~2.8B/frame amortized on 6-frame chunks)* |
| **Text Decode Active (2 passes total, excl. Audio Enc)** | ~3.7B *(52L ~3.3B + LM Head ~0.35B)* | **~4.0B** *(+10% active for +27% depth)* | **~3.3B** *(−9% — lighter than baseline despite 66L!)* | ~4.5B *(+23% active for +27% depth)* |

> [!NOTE]
> `<SILENCE>` rollback reduces **long-term Global KV memory and attention cost**, not audio prefill compute: each incoming silence chunk still executes `Stage 0` + `L01–L19` + `</A>` through `L20–L52` to classify `<SILENCE>` before rolling back.

### Why 2-Pass Looping Does NOT Multiply Inference VRAM

- **Model Weight VRAM:** **+1–2% only** (Core weights `L22–L35` are reused identically across Pass 1 and Pass 2; only rank-64 cross-loop controllers and `L23–L52` + `Post-L52` Block AttnRes depth queries are added).
- **1-Hour Continuous Streaming Global KV (`45,000` frames at `80 ms/frame`, `480 ms` = 6-frame default chunks):**
  - **Upper bound (0% silence evicted):** `7,500` audio chunks × `8` tokens (`[<A>, a_1..a_6, </A>]`) = `60,000` audio-turn tokens (`15,000` compressed entries) + `~12,000` `4n`-aligned text tokens (`~3,000` entries) = **`~18,000` total entries** × (`d_c = 512` + `d_idx = 128`), shared across all 4 Decoder `CSA2` layers and both passes:
    - **BF16:** `~22 MiB` | **FP8:** `~11 MiB` | **NVFP4 (`d_c` NVFP4 w/ 16-elem FP8 scales + `d_idx` FP8):** `~7.1 MiB` *(or `~6.2 MiB` if `d_idx` is also NVFP4)*
  - **Typical with ~35% silence excised (`<SILENCE>` full rollback):** `~12,750` entries → **BF16:** `~16 MiB` | **FP8:** `~8 MiB` | **NVFP4:** `~5.1 MiB` *(or `~4.4 MiB` with NVFP4 `d_idx`)*.
- **Constant $O(1)$ Recurrent & Local States (Length-Independent):**
  - `Stage 0` Audio Encoder: `32` fixed left-context KV windows (shift-relative RoPE).
  - `Mamba-2`: `9` Causal Encoder (`L01–L19`) + `8` Coda (`L36–L52`) = `17` fixed recurrent/conv states.
  - `Stage 1` SWA (`W = 512`): `L06`, `L13` GQA KV caches = `2` fixed windows.
  - `RDA` + `Conv(k=4)`: `6` layers × `2` passes = `12` fixed states.
  - `Decoder` SWA (`W = 256`): `L20` (`1×`, over uncompressed `H_19`) + `L27, L34` (`2×` passes each) + `L43` (`1×`) = `6` small ring buffers.
  - `Block AttnRes`: **`5` peak live vectors per active token** (`[v_0, v_{1,A}, v_{1,B}, v_{2,A}, partial_B]` during Pass 2 Block B, `[v_0, v_{2,A}, v_{2,B}, v_C, partial_D]` during `L46–L52`, and `[v_0, v_{2,A}, v_{2,B}, v_C, v_D]` at the `Post-L52` final read).
  - `Silence Rollback Snapshot`: `1` shadow copy of `Stage 0` left-context KV + `29` backbone recurrent/conv states (tens of MiB per active stream).
- **Training Activations (Only Place Memory Scales with Passes):** Activations inside `L22–L35` scale by `2×` for backprop; mitigated with standard activation checkpointing.

---

## 6. Training, Distillation & NVFP4 Deployment Roadmap

Because CTC is excluded, alignment is preserved directly through the inherited weights and frozen **`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** teacher distillation. Phase 1 is split into three surgical stages (`1a → 1b → 1c`) so operator conversion, 2-pass looping, and CED cold-state Coda adaptation each converge cleanly without conflicting objectives.

### Phase 1a — Operator Conversion (1-Pass, Non-CED, Full 52L — Exact 1:1 Teacher Alignment)
- **Data Regime:** Offline `[ALL AUDIO] → [ALL TEXT]` multilingual ASR data (with audio padded to `4k` frames so `4:1` `CSA2` compression never mixes audio and text at the boundary). **CED is OFF** (all audio and text tokens pass through all 52 layers) and **only Pass 1 executes**, so frozen `L01–L19` and frozen Coda Mamba-2 states (`L36–L42`, `L45–L52`) match the Teacher **1:1**.
- **Frozen:** `Audio Encoder`, `Connector`, `Token Embedding`, `L01–L19`, `L36–L42`, `L45–L52`, `LM Head`.
- **Trainable:** `CSA2` modules (`L20, L27, L34, L43`), their immediately following MoE layers (`L21, L44`), and `Loop Core` (`L22–L35`: `6 RDA + Conv4` layers and `6 relu2 LatentMoE` layers warm-started via rank-672 truncated SVD).
- **Objectives:** Exact layer-wise hidden-state alignment (`L35 → Teacher L35`, `L44 → Teacher L44`) + next-token KL logit distillation from frozen `Nemotron-3.5-Transcribe-30B-A4B` + multilingual ASR cross-entropy.

### Phase 1b — 2-Pass Message Loop & Full-Decoder `Block AttnRes` Activation (Non-CED, 52L → 66L)
- **Data Regime:** Same `4k`-padded offline `[ALL AUDIO] → [ALL TEXT]` regime with **CED still OFF**.
- **Architectural Activation:** Enable **Pass 2** (`Rank-64 Zero-Init Cross-Loop Controllers` on all Core layers `L22–L35`) and **Block Attention Residuals** across `L23–L52` + `Post-L52` (block deltas `v_{p,A}, v_{p,B}, v_C, v_D` + `v_0`, key-only `RMSNorm`). Zero initialization ($q_l = 0$, $W_{\text{gain}} = W_{\text{forget}} = 0$) yields uniform $1/K$ block averages whose Pre-`RMSNorm` / Final `RMSNorm` inputs match converged Phase 1a at Step 0 (up to negligible $\epsilon$ scaling).
- **Frozen:** `Audio Encoder`, `Connector`, `Token Embedding`, `L01–L19`, Coda Mamba-2/MoE weights (`L36–L42`, `L45–L52`), `LM Head`.
- **Trainable:** `L20–L35`, `L43–L44`, cross-loop controllers, and all lightweight `Block AttnRes` depth-query parameters across `L23–L52` + `Post-L52 (q_out)`.
- **Objectives:** Scale-invariant hidden-state alignment on block-boundary `Block AttnRes` reads (`RMS(x_36) → RMS(Teacher L35)` over `[v_0, v_{2,A}, v_{2,B}]`, and `RMS(x_45) → RMS(Teacher L44)` over `[v_0, v_{2,A}, v_{2,B}, v_C]`) + Teacher KL logit distillation + multilingual ASR cross-entropy.

### Phase 1c — CED Activation & Cold-State Coda Adaptation (Offline `≤ 15 s` + `<A>`, `</A>` Trigger)
- **Data Regime:** Offline utterances capped at **`≤ 15 s` (`≤ 188` audio frames)** wrapped as `4k`-aligned `[<A>, a_1..a_{4k-2}, </A>, t_1..t_m]` (with `t_m` predicting `<EOS>`), so audio + text stays comfortably within `L20`'s `W = 256` Local SWA window while introducing `<A>` and `</A>`.
- **Architectural Activation:** Turn **CED ON** for the first time (`<A>` and audio frames `a_i` stop at `L19`; strictly `</A>` and `t_1..t_m` enter `L20–L52`).
- **Frozen:** `Audio Encoder`, `Connector`, `L01–L19`.
- **Trainable:** `L20–L52` — explicitly **unfreezing Coda (`L36–L42`, `L45–L52`) at a low learning rate** (plus the new `<A>`, `</A>` input rows in `Token Embedding`) so the 8 Coda Mamba-2 layers adapt cleanly to starting from zero audio state at `</A>`.
- **Objectives:** Teacher KL logit distillation + multilingual ASR cross-entropy.

### Phase 2 — End-to-End Chunk-Causal Streaming & `<WAIT>` / `<SILENCE>` Adaptation
- Enable **Chunk-Causal Masks** (`480 ms` = 6 frames default / `160 ms` = 2 frames / `800 ms` = 10 frames catch-up with fixed left-context cache and shift-relative RoPE) in the 32-layer Audio Encoder, and enable `W = 512` SWA on `L06` and `L13`.
- Construct `4k`-aligned single-stream interleaved sequences (`<A>...</A>`, `<WAIT>`, `<SILENCE>`) using offline word end-timestamps extracted from the Teacher (with 1-chunk lookahead).
- **Exact CED Gather/Scatter & Loss Masking (1:1 Inference Match):**
  - **Skip `L20–L52` (Input to `L01–L19` only, `Loss = 0`):** `<A>`, audio frames `a_i`, and—for non-empty text turns (`m > 0`)—**all `1–4` `<WAIT>` tokens** (emitted first `<WAIT>` + `0–3` trailing pads).
  - **Never Appended to `L01–L19` (`0` tokens):** `m = 0` `<WAIT>`, `<SILENCE>`, and `<EOS>` (preserving exact `4k` alignment).
  - **Enter `L20–L52` & Compute Loss on Output Logits:** Strictly **`</A>`** (target = `t_1`, `<WAIT>`, `<SILENCE>`, or `<EOS>`) and **`t_1..t_m`** (`t_1..t_{m-1}` target = `t_2..t_m`; `t_m` target = the **first `<WAIT>`** or `<EOS>`).
- **Train–Inference Consistency for Full `<SILENCE>` Excision:** Continuous interleaved speech sequences have silence chunks excised (matching seamlessly stitched post-rollback inference), while `<SILENCE>` detection is trained via terminal/branched silence probe chunks appended to valid speech prefixes so silence states never leak into subsequent speech chunks.
- Include **5–10% Noisy Prefix Augmentation** (occasional simulated prior-chunk substitution/deletion) so the single stream trusts `H_19` acoustic evidence over minor past transcript errors.
- Unfreeze the full network (`Stage 0`, `L01–L19`, `L20–L52`, `<A>`, `</A>`, `<WAIT>` rows in `Token Embedding`, and `<WAIT>`, `<SILENCE>` rows in `LM Head`) and fine-tune at low learning rates on multilingual streaming ASR data with on-policy Teacher KL distillation.

### Phase 3 — NVFP4 QAD (Weights + Global KV)
- Apply **Quantization-Aware Distillation (QAD)** into **NVFP4** using the converged BF16 model as teacher:
  - **Weights:** `NVFP4` (16-element FP8 micro-scaling blocks) for `relu2` MoE/FFN weights + `FP8` for sensitive attention/Mamba/RDA projections.
  - **Global KV Cache:** Explicit **`NVFP4` quantization & calibration** for `L20`'s `4:1` compressed `CSA2` Global KV latent (`d_c = 512`, with `d_idx = 128` indexer keys in `FP8` or `NVFP4`), enabling single-GPU (`16–24 GB VRAM`) real-time 40-language streaming deployment.

---

## 7. Architecture References

- [DeepSeek-V4.1-Flash.md](../reference/architecture/DeepSeek-V4.1-Flash.md) — Causal Encoder–Decoder (CED), CSA2 (`Full / Reindex / Reuse`), hierarchical sparse indexer, FP4 global KV.
- [Inkling-2-Mini.md](../reference/architecture/Inkling-2-Mini.md) — Prelude / 2-block Loop Core / Coda layout, 4-point attention placement, message-based looping, full-decoder Block Attention Residuals, rank-64 controllers.
- [Raon-1-mini.md](../reference/architecture/Raon-1-mini.md) — Raon Delta Attention (RDA), decoupled erase/write gates, Gated MLA with `NoPE`, depthwise causal convolution.
- [Nemotron-3.5-Super-VL.md](../reference/architecture/Nemotron-3.5-Super-VL.md) — LatentMoE, Mamba-2/Transformer hybrid interleaving.
- [DeepSeek-V4-Flash.md](../reference/architecture/DeepSeek-V4-Flash.md) — CSA 4:1 compression and local SWA branch pairing.
- [GLM-5.4.md](../reference/architecture/GLM-5.4.md) — Cross-pass sparse index reuse and hybrid loop KV caching.
