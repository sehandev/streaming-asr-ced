# Multilingual Streaming ASR Architecture Specification

<p align="center"><a href="architecture-anatomy.html"><strong>Open the interactive architecture figure →</strong></a><br>Explore the streaming transport, two-pass decoder loop, and coda grounding.</p>

## 1. Overview & Design Goals

This document specifies a **40-language real-time streaming Automatic Speech Recognition (ASR)** architecture derived from **`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** (`Nemotron-3.5-Lightning` 52-layer backbone, `d = 2688`).

Rather than shrinking or discarding middle backbone layers, this design **preserves all 52 layers of pretrained multilingual knowledge** while:
1. Cutting per-token backbone depth for raw audio frames to **36.5% (`19 / 52` layers — 2.74× fewer backbone layers per audio frame)** via a **Causal Encoder–Decoder (CED)** split aligned with DeepSeek-V4.1-Flash's first-`Full` gateway design (amortizing to **`63.8%` / `1.57×`** on default `480 ms` 6-frame chunks and **`52.9%` / `1.89×`** on `800 ms` 10-frame catch-up chunks once `<|im_start|>` and the 66-layer audio-turn `<|im_end|>` decode trigger are included; optional `160 ms` 2-frame low-latency chunks trade compute for latency at `118.3%`).
2. Expanding end-to-end text depth from **52 → 66 layers (`1.27×`; Decoder `L20–L52`: `33 → 47` layers, `1.42×`)** via an Inkling 2 Mini-style **symmetric 2-block (`7L + 7L = 14L`) × 2-pass message-based loop** and full-decoder **Block Attention Residuals (`L23–L52` + `Post-L52`)**, with virtually **zero weight VRAM multiplication**.
3. Retaining **`relu2` (Squared ReLU)** and **`top-6` routed experts** to preserve direct 2-matrix weight compatibility (including **direct truncated-SVD initialization** into `LatentMoE` without adding an uninitialized third gate matrix) and native **`NVFP4` micro-scaling + QAD** quantization friendliness.

### Target Constraints & Architectural Summary

| Dimension | Finalized Specification | Reference / Rationale |
| --- | --- | --- |
| **Task** | 40-language real-time streaming ASR (transcription only) | Diarization branch, CTC adapter & MTP heads removed |
| **Base Checkpoint** | `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`d = 2688`, 52L) | Preserves 40-lang Audio Encoder, Connector, Embeddings, LM Head, and full 52L depth |
| **Topology** | **CED Topology A (Candidate 2 Split):** `L01–L19` (Causal Encoder) → `L20–L21` (Decoder Prelude) → `L22–L35` (Loop Core ×2: Block A + Block B) → `L36–L52` (Coda: Block C + Block D) | Inkling 2 Mini-inspired 4-point `* → E` Attention alignment (`L20–21, L27–28, L34–35, L43–44`) + Coda `Block D` output refinement |
| **Audio Perception Frontend** | Inherited 32L Transformer ASR Encoder (`d = 1280`, shift-relative RoPE, ~0.6B) + Chunk-Causal Mask (`480 ms` default / `160 ms` low-latency / `800 ms` catch-up) + Fixed Left-Context KV Cache + Linear (`1280 → 2688`) | Preserves 40-lang acoustic representations; shift-relative RoPE enables unbounded multi-hour streaming; no Diarization or CTC |
| **Streaming Protocol** | **Single-Stream Interleaved CED** (DeepSeek-V4.1 native `H_19` `4:1` compression) · Special-token-inclusive `4k`-aligned blocks · Inherited ChatML control (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) | Multi-turn serving compatible; zero new/repurposed token IDs; zero cross-turn audio/text mixing in `4:1` slots; purely append-only streaming |
| **Decoder Loop** | **Message-based 2-pass loop** over `L22–L35` (`Block A: 7L` + `Block B: 7L`) | Symmetric `MEMEM*E × 2`; ~0% weight VRAM duplication |
| **Residual & Cross-Depth** | **Block Attention Residuals** across `L23–L52` + `Post-L52` (block deltas `v_{p,A}, v_{p,B}, v_C, v_D` + Prelude `v_0`; key-only `RMSNorm`) + Rank-64 Zero-Init Cross-Loop Controllers (`L22–L35`) | Matches Inkling 2 Mini full-decoder Block AttnRes; preserves relative block-norm ratios through Pre-`RMSNorm`; stable start at `out = input` |
| **Sequence State** | **100% Inherited `Mamba-2`** across all 23 recurrent layers (`L01–L19`: 9 · `L22–L35` Core: 6 × 2 passes = 12 states · `L36–L52`: 8) + `L06, L13` GQA SWA (`W = 512`) | Zero randomly initialized sequence mixers; uniform `Mamba-2` kernel stack (`d_conv = 4` built-in); `L06/L13` SWA keeps Stage 1 strictly $O(1)$ |
| **Global Attention (`L20, L27, L34, L43`)** | **`CSA2-GQA` (Per-Layer `H_19` Projection):** Inherited `GQA (32Q / 2KV, head_dim = 128, NoPE)` + `4:1` `H_19` Compression + Shared Hierarchical Sparse Indexer (`L20 Full`, `L27 Reindex [P1 & P2]`, `L34 Reindex [P1] / Cross-Pass Reuse [P2]`, `L43 Reindex`) | Preserves 100% of pretrained `W_Q, W_K, W_V, W_O` across all 4 layers; single `Full` indexer scan at `L20` builds shared `d_idx = 128` keys & candidate pool; Pass 2 reuses Pass 1 per-layer Global KV & `L34` Top-K indices |
| **Local Attention (`L20, L27, L34, L43`)** | **Sliding Window Attention (`W = 256`)** with **`GQA (32Q / 2KV, head_dim = 128)`** + **`ALiBi`**: `L20` attends over uncompressed `H_19` (audio + text); `L27, L34, L43` attend over decoder `[audio-end <|im_end|> + text]` | Matches inherited `32Q / 2KV` geometry (`2×` smaller Local SWA cache vs. `4KV`); `L20` compensates `4:1` global compression on the active frontier; `L27/34/43` track fresh per-pass text context |
| **FFN / MoE** | **`Full-LatentMoE` (All 23/23 MoE layers `L01–L52`):** **`LatentMoE`** (`d = 2688 → l = 672`, 128 routed experts, **`top-6`**) + 1 Shared Expert (`d = 2688`) across Stage 1 (`8`), Prelude (`1`), Loop Core (`6`), and Coda (`8`) | Direct rank-672 truncated-SVD initialization from 2-matrix `relu2` weights across all 23 MoE layers; reduces routed-expert VRAM/comm ~4× and routed MACs ~3.2× (`~11.9B` total, Mixed NVFP4 `~9.1 GB`) |
| **FFN Activation** | **`relu2`** ($\max(0, x)^2$, 2-matrix FFN) | 2/3 weight bandwidth vs 3-matrix GLU; one-sided high sparsity pairs natively with **NVFP4** 16-element micro-scaling |
| **Output & Deployment** | Inherited Untied Multilingual **LM Head** | Supports **BF16 / FP8 / NVFP4** weights + **NVFP4 Global KV** deployment |

---

## 2. High-Level Data Flow & 52-Layer Split Map

The baseline `Nemotron-3.5-Lightning` 52-layer pattern (`M` = Mamba-2, `E` = MoE, `*` = Attention):

```text
L01–L19 (19L): (M E M E M * E) × 2 + M E M E M       [9M · 8E · 2* (L06, L13)]  → Causal Encoder
L20–L21  (2L): * E                                    [0M · 1E · 1* (L20)]       → Decoder Prelude (CSA2-GQA Full → v_0)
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
│ Stage 1 · Causal Encoder (L01–L19, 19L, 1× Pass)                        │
│   (M E M E M * E) × 2 + M E M E M  [9 Mamba-2 · 8 LatentMoE · 2 SWA512] │
│   • Unified interleaved stream: [<|im_start|>, a1..a_{4k-2}, <|im_end|>,│
│     t1..tm, <|im_end|>, (<|im_end|> pad...)] (every turn is 4k-aligned) │
│   • ALL tokens produce H_19 → sequential 4:1 compressed into Global KV  │
│   • Only audio-end <|im_end|> (trigger) & t1..tm run L20–L52 queries    │
│     (<|im_start|>, a_i, text-end <|im_end|> feed H_19 KV/SWA only)      │
└───────────────────────────┬──────────────────────────┬──────────────────┘
                            │ H_19 (Unified Global KV  │ h_19 of audio-end
                            │ & L20 Local SWA source)  │ <|im_end|> & t1..tm
                            ▼                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 2 · Decoder Prelude (L20–L21, 2L, 1× Pass — Gateway & Anchor)     │
│   • L20 (*): CSA2-GQA [Full] (Inherited 32Q/2KV NoPE + Local SWA H_19)  │
│              4:1 compresses H_19 → per-layer Global KV (L20/27/34/43) & │
│              shared indexer keys (d_idx=128) + candidate pool ONCE;     │
│              Local SWA (W=256, 2KV, ALiBi) reads uncompressed H_19      │
│   • L21 (E): LatentMoE (l=672, relu2, top-6) → anchored Block 0 (v_0)   │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼  v_0 (Stable Prelude Output)
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 3 · Decoder Loop Core (L22–L35, 14L × 2 Passes — Trigger + Text)  │
│   • Block A (L22–L28, 7L): 3×Mamba-2 · 3×LatentMoE · L27 CSA2-GQA       │
│   • Block B (L29–L35, 7L): 3×Mamba-2 · 3×LatentMoE · L34 CSA2-GQA       │
│   • Pass 1 starts from v_0 → commits block deltas (v_{1,A}, v_{1,B})    │
│   • Pass 2 restarts from v_0; EVERY Core layer (L22–L35) reads cross-   │
│     loop messages from (v_{1,A}, v_{1,B}) via rank-64 zero-init ctrl    │
│   • Depth-wise mixing: Block AttnRes (v_0, v_{p,A}, partial_b)          │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼  (v_0, v_{2,A}, v_{2,B})
┌─────────────────────────────────────────────────────────────────────────┐
│ Stage 4 · Decoder Coda & Output (L36–L52, 17L, 1× Pass)                 │
│   • Block C (L36–L44, 9L): 4×Mamba-2 · 4×LatentMoE · L43 CSA2-GQA       │
│     Block AttnRes(v_0, v_{2,A}, v_{2,B}, [partial_C]) → commits v_C     │
│   • Block D (L45–L52, 8L): 4×Mamba-2 · 4×LatentMoE                      │
│     Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, [partial_D]) → commits v_D│
│   • Post-L52 Read: Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, v_D)       │
│     → Final RMSNorm → Inherited Untied Multilingual LM Head             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
               [Streaming Multilingual Transcript Tokens]
```

### Why the `L19 / L20–L21 / L22–L35 / L36–L52` Split Is Optimal

1. **Exact Match to DeepSeek-V4.1-Flash's First-`Full` Gateway:**
   - The first `Full`-mode `CSA2-GQA` layer (`L20`) sits immediately at the CED boundary (`H_19`) and **outside the loop** (executed once in Prelude). It runs the decoder's only $O(T)$ indexer scan to materialize shared `d_idx = 128` indexer keys and the hierarchical candidate pool (while `L20, L27, L34, L43` each project their own per-layer `2KV × 128` global KV once from `4:1` compressed `H_19`). All downstream `CSA2-GQA` layers—including both passes of the Loop Core and the Coda—operate strictly in $O(\text{pool})$ **`Reindex` / `Reuse`** modes.
   - Audio frames traverse `32L Audio Encoder + 19L Causal Encoder = 51L` before `H_19`, ensuring high semantic abstraction and high indexer recall at `L20`, while cutting per-frame backbone depth to **`19 / 52 = 36.5%` (2.74×)** (`63.8%` / `1.57×` chunk-amortized on default 6-frame `480 ms` chunks including `<|im_start|>` and the 66-layer audio-end `<|im_end|>` trigger).
2. **Inkling 2 Mini-Inspired 4-Point Attention & Full-Decoder Block AttnRes Layout:**
   - Inkling 2 Mini places its 4 Full Attention layers at **Prelude end · Block A end · Block B end · Coda end** (4 blocks, 3 passes) and extends Block Attention Residuals through the Coda.
   - This 2-pass split aligns its 4 Decoder `CSA2-GQA` (`* → E`) landmarks across the same 4 structural positions — **`L20–L21` (Prelude: `Full` + LatentMoE → `v_0`) · `L27–L28` (Block A end: `Reindex` [P1 & P2] + LatentMoE → `v_{p,A}`) · `L34–L35` (Block B end: `Reindex` [P1] / Cross-Pass `Reuse` [P2] + LatentMoE → `v_{p,B}`) · `L43–L44` (Coda Block C end: `Reindex` + LatentMoE → `v_C`)** — and appends Coda **`Block D` (`L45–L52` → `v_D`)** plus a final `Post-L52` Block AttnRes read before Final `RMSNorm` for pretrained output-space refinement.
3. **Symmetric `7L + 7L` Core & Final Audio Grounding in Coda:**
   - `Block A (L22–L28)` and `Block B (L29–L35)` are identical `MEMEM*E` (7-layer) blocks, terminating at `L28` (`v_{p,A}`) and `L35` (`v_{p,B}`).
   - Keeping `L43` inside Coda Block C lets the decoder run one **final audio grounding check** against `H_19` after 2-pass refinement, suppressing multilingual proper-noun and spelling hallucinations.
4. **Bottom-of-Decoder Stability (Topology A):**
   - Generated text tokens pass through `L01–L19` before entering `L20–L21`, preserving pretrained hidden-state alignment from `L01–L19` (anchored via `L19` hidden-state alignment during Phase 1b `Full-LatentMoE` SVD recovery) throughout Phase 1a–1c CED training and Phase 2 streaming adaptation.

---

## 3. Stage-by-Stage Specification

### Stage 0: Audio Perception Encoder
- **Frontend:** 16 kHz waveform → 128-bin log-mel spectrogram → `8×` frame stacking (`80 ms/frame`, `45,000` frames/hour).
- **Backbone:** Inherited 32-layer Transformer ASR encoder (`d = 1280`, ~0.6B).
- **Streaming Adaptation:** Weights and layer structure remain untouched; attention masks are adapted to **Chunk-Causal Masks** (`480 ms` = 6 frames default, `160 ms` = 2 frames low-latency, or `800 ms` = 10 frames catch-up) with a **fixed left-context KV cache** using **shift-relative RoPE position re-indexing** so positional embeddings remain strictly bounded and drift-free over multi-hour (`45,000+`-frame) continuous streams.
- **Connector:** Inherited linear projection (`1280 → 2688`).
- **Removed:** Nemotron 3 Diarization branch, sinusoidal speaker kernel, and CTC head.

### Stage 1: Causal Encoder (`L01–L19`, 19 Layers, 1 Pass)
- **Structure:** `L01–L19` (`(MEMEM*E) × 2 + MEMEM`): 9 inherited `Mamba-2`, 8 `relu2` **`LatentMoE`** (`l = 672`, `top-6` + 1 shared), and 2 inherited GQA Attention layers (`L06`, `L13`) bounded by a **Sliding Window (`W = 512`)** so Stage 1 memory remains strictly $O(1)$ across multi-hour streams.
- **Behavior:** Audio blocks (`[<|im_start|>, a_1..a_{4k-2}, <|im_end|>]`) and non-empty text blocks (`[t_1..t_m, <|im_end|>, (<|im_end|> pad...)]`) pass causally through `L01–L19` once as a unified interleaved stream, producing `H_19` (the shared source for `4:1` `CSA2-GQA` Global KV/indexer projections and `L20` uncompressed local SWA K/V). Strictly the **audio-turn closing `<|im_end|>`** (decode trigger) and emitted text tokens (**`t_1..t_m`**) execute the decoder query/residual forward pass through `Stage 2–4 (L20–L52)`; `<|im_start|>`, audio frames `a_i`, and all `1–4` text-turn `<|im_end|>` tokens (emitted first `<|im_end|>` + `0–3` pads) skip the `L20–L52` decoder query path (contributing only via their `H_19` states to the `4:1` Global KV/indexer and `L20` Local SWA K/V projections). When `m = 0` (`<|im_end|>` emitted immediately at the audio-turn trigger), `0` text tokens are appended to `L01–L19`.

### Stage 2: Decoder Prelude (`L20–L21`, 2 Layers, 1 Pass)
- **`L20 (*)` — `CSA2-GQA [Full]`:**
  - **Global Branch:** Runs the `4:1` `H_19` sequence compressor, projects `L20`'s `2KV × 128` (`512`-elem, `NoPE`) global KV via inherited `W_K, W_V` (while `L27, L34, L43` project their own per-layer `2KV × 128` global KV from the same `4:1` compressed `H_19`), computes shared indexer keys (`d_idx = 128`), and executes the decoder's sole full-context scan to construct the **hierarchical candidate pool** and initial Top-K.
  - **Local Branch (`W = 256`, GQA `32Q/2KV`, `head_dim = 128`, `ALiBi`):** Attends directly over the most recent `W = 256` **uncompressed `H_19` tokens (audio + text)**, preserving exact acoustic-text alignment on the active frontier and compensating for `4:1` global compression.
- **`L21 (E)` — `LatentMoE` (`l = 672`, `relu2`, `top-6` + 1 shared):**
  - Refines the newly audio-grounded representation to emit the stable **Prelude anchor state `v_0` (`Block 0`)**.

### Stage 3: Decoder Loop Core (`L22–L35`, 14 Layers × 2 Passes)

#### Layer-by-Layer & 2-Pass CSA2-GQA Schedule

| Layer(s) | Block | Module Type | Pass 1 | Pass 2 |
| --- | --- | --- | --- | --- |
| **`L22`** | Block A (Entry) | **Inherited `Mamba-2`** (`d_conv = 4`) | Starts from `v_0` (no `partial_A`); updates Pass 1 state | Restarts from `v_0` + Pass 1 cross-loop msg; updates Pass 2 state |
| `L23, L25` | Block A | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, partial_A)`; routed in `l = 672` | `Block AttnRes(v_0, partial_A)` + Pass 1 cross-loop msg |
| `L24, L26` | Block A | **Inherited `Mamba-2`** (`d_conv = 4`) | `Block AttnRes(v_0, partial_A)`; updates Pass 1 state | `Block AttnRes(v_0, partial_A)` + Pass 1 cross-loop msg; updates Pass 2 state |
| **`L27`** | Block A (Attn) | **`CSA2-GQA`** (`32Q/2KV NoPE` + `SWA ALiBi`) | `Block AttnRes(v_0, partial_A)`; **`Reindex`** (pool only) | `Block AttnRes(v_0, partial_A)`; **`Reindex`** (pool only) + Pass 1 cross-loop msg |
| **`L28`** | **Block A End** | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, partial_A)` → commits block delta **`v_{1,A}`** | `Block AttnRes(v_0, partial_A)` + Pass 1 cross-loop msg → commits **`v_{2,A}`** |
| **`L29`** | Block B (Entry) | **Inherited `Mamba-2`** (`d_conv = 4`) | `Block AttnRes(v_0, v_{1,A})` (no `partial_B`); Pass 1 state | `Block AttnRes(v_0, v_{2,A})` (no `partial_B`) + Pass 1 msg; Pass 2 state |
| `L30, L32` | Block B | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, v_{1,A}, partial_B)`; routed in `l = 672` | `Block AttnRes(v_0, v_{2,A}, partial_B)` + Pass 1 cross-loop msg |
| `L31, L33` | Block B | **Inherited `Mamba-2`** (`d_conv = 4`) | `Block AttnRes(v_0, v_{1,A}, partial_B)`; Pass 1 state | `Block AttnRes(v_0, v_{2,A}, partial_B)` + Pass 1 msg; Pass 2 state |
| **`L34`** | Block B (Attn) | **`CSA2-GQA`** (`32Q/2KV NoPE` + `SWA ALiBi`) | `Block AttnRes(v_0, v_{1,A}, partial_B)`; **`Reindex`** (pool only) | `Block AttnRes(v_0, v_{2,A}, partial_B)`; **Cross-Pass `Reuse`** (`L34` Pass 1 Top-K, zero indexer cost) + Pass 1 cross-loop msg |
| **`L35`** | **Block B End** | **`LatentMoE`** (`relu2`, `top-6`) + Shared | `Block AttnRes(v_0, v_{1,A}, partial_B)` → commits block delta **`v_{1,B}`** | `Block AttnRes(v_0, v_{2,A}, partial_B)` + Pass 1 cross-loop msg → commits **`v_{2,B}`** |

#### Core Operator Specifications (`d = 2688`)

1. **Inherited `Mamba-2` Sequence State** *(All 23 recurrent layers; Core 6 layers `L22, L24, L26, L29, L31, L33` × 2 passes)*
   - **Zero Operator Replacement:** All 23 `Mamba-2` layers (`9` Stage 1 + `6` Loop Core + `8` Coda) preserve 100% of their pretrained `Nemotron-3.5-Lightning` weights and built-in depthwise causal convolution (`d_conv = 4`), eliminating randomly initialized sequence mixers and keeping a single uniform Mamba-2 CUDA/Triton kernel across the entire backbone.
   - **Per-Pass State Isolation:** Core `Mamba-2` layers share weights across Pass 1 and Pass 2 while maintaining independent recurrent and conv states per pass (`6 × 2 = 12` fixed Core states).

2. **`CSA2-GQA`: Global Per-Layer `GQA (32Q/2KV, NoPE)` + Local `SWA (32Q/2KV, ALiBi)`** *(4 Decoder layers: `L20, L27, L34, L43`)*
   - **Global Branch (Inherited `32Q / 2KV`, `head_dim = 128`, `NoPE`):**
     - **100% Pretrained Weight Preservation:** Each of `L20, L27, L34, L43` retains its inherited `W_Q, W_K, W_V, W_O` (`32Q / 2KV, head_dim = 128`, native `NoPE` — `2 × 128 × 2 = 512` KV elements per compressed entry per layer, identical per-layer width to `d_c = 512` MLA while keeping full layer-specific KV expressivity).
     - **`4:1` `H_19` Compression & Cross-Pass Reuse:** A lightweight `4:1` sequence compressor condenses `H_19` once per 4-token block; `L20, L27, L34, L43` each project their own per-layer global `K_l, V_l` (`512` elems) from compressed `H_19` once and reuse them identically across Pass 1 and Pass 2 (`0` extra global KV for Pass 2).
     - **Shared Hierarchical Sparse Indexer (`d_idx = 128`):** `L20` computes shared indexer keys from `4:1` compressed `H_19` and runs **`Full`** (builds candidate pool + initial Top-K); `L27` runs **`Reindex`** in Pass 1 and Pass 2; `L34` runs **`Reindex`** in Pass 1 and **Cross-Pass `Reuse`** in Pass 2 (reusing `L34` Pass 1 Top-K indices, GLM-5.4 style); `L43` runs **`Reindex`** in Coda Block C.
   - **Local Branch (`Sliding Window Attention`, `W = 256`, `GQA 32Q/2KV`, `head_dim = 128`, `ALiBi`):**
     - **`L20` (Prelude):** Warm-started from `L20`'s inherited `32Q / 2KV` projections; attends directly over the most recent `W = 256` **uncompressed `H_19` tokens (audio + text)** for lossless monotonic audio-text alignment on the active frontier despite `4:1` global compression.
     - **`L27, L34, L43` (Core & Coda):** Each layer attends over its own most recent `W = 256` decoder representations (audio-end `<|im_end|>` + text), refreshed on every pass for refined local textual coherence, using standard `32Q / 2KV` FlashAttention kernels (`2×` smaller Local SWA cache vs. `4KV`).
     - **`ALiBi`:** Fixed per-head geometric slopes $m_h$ (zero learnable parameters) providing strong recency bias and shift-invariant streaming stability.

3. **Message-Based 2-Pass Loop & Full-Decoder Block Attention Residuals (`L23–L52` + `Post-L52`)**
   - **Block States (Block-Delta Semantics):** `v_0` is the cumulative Prelude output (`h_21`). Within each subsequent block `b ∈ {A, B, C, D}`, `partial_b` accumulates **only that block's sublayer outputs** ($\text{partial}_b \leftarrow \text{partial}_b + f_l(\operatorname{RMSNorm}_l(x_l))$, without re-adding $x_l$), and commits as the **block delta** `v_{p,A}` (`L28`), `v_{p,B}` (`L35`), `v_C` (`L44`), and `v_D` (`L52`) at block end.
   - **Block Attention Residuals (`L23–L52` + `Post-L52`):** Every layer `l` forms its depth-wise input over all preceding completed block states plus (for non-entry layers within a block) its current block's non-empty `partial_b` accumulator — **omitting empty `partial_b` on block-entry layers** (`L22` starts directly from `v_0` with no query; `L29` reads `[v_0, v_{p,A}]`; `L36` reads `[v_0, v_{2,A}, v_{2,B}]`; `L45` reads `[v_0, v_{2,A}, v_{2,B}, v_C]`). After `L52` commits `v_D`, a **final `Post-L52` read** (`x_out`, query `q_out`) aggregates `[v_0, v_{2,A}, v_{2,B}, v_C, v_D]` before Final `RMSNorm`:
     $$\alpha_{l,i} = \operatorname{softmax}_i\!\bigl(q_l^\top \operatorname{RMS}(v_i)\bigr), \qquad x_l = \sum_i \alpha_{l,i}\, v_i$$
     Applying `RMSNorm` **only to the attention keys** (while averaging **unnormalized** `v_i` values) preserves **relative block-norm ratios**, so uniform zero-init ($q_l = 0 \Rightarrow x_l = \frac{1}{K}\sum v_i$) reproduces the pretrained residual direction after each layer's Pre-`RMSNorm` and Final `RMSNorm` (up to negligible $\epsilon$ scaling).
   - **Cross-Loop Messages (Pass 2, `L22–L35`):** Every Core layer (`L22–L35`) reads learned messages from `(v_{1,A}, v_{1,B})` and merges via a rank-64 zero-initialized controller:
     $$h = W_{\text{down}} [\operatorname{RMS}(\text{input}), \operatorname{RMS}(\text{message})], \qquad \text{out} = \bigl(1 - \tanh(W_{\text{forget}} h)\bigr) \odot \text{input} + \tanh(W_{\text{gain}} h) \odot \text{message}$$
   - `W_gain = 0` and `W_forget = 0` at initialization ensure Pass 2 starts smoothly at `out = input` without disrupting the pretrained backbone.

4. **`Full-LatentMoE` + Shared Expert + `relu2` (`top-6`)** *(All 23 MoE layers across `L01–L52`: 8 Stage 1 + 1 Prelude + 6 Loop Core + 8 Coda)*
   - **Activation:** **`relu2`** ($\max(0, x)^2$) — 2-matrix FFN (`W_up`, `W_down`), preserving 2/3 weight bandwidth vs 3-matrix GLU and high one-sided sparsity suited for **NVFP4** 16-element micro-scaling.
   - **Latent Space:** Down-project `d = 2688 → l = 672` (`4:1`), execute `128` routed experts (`top-6` active via learned router in full `d = 2688`), up-project `672 → 2688`. Reduces routed-expert weight VRAM/communication by ~4× and routed MACs by ~3.2× (after accounting for latent down/up projections) across the entire 52-layer backbone.
   - **Direct Truncated-SVD Initialization:** Because both the baseline MoE and target `LatentMoE` use **2-matrix `relu2`** (`W_up`, `W_down`), all 23 pretrained MoE layers (`L01–L52`) can be directly warm-started via rank-672 truncated SVD into shared latent projections + latent experts without introducing an uninitialized third gate matrix (with approximation error recovered in Phase 1b distillation).
   - **Shared Expert:** `1` shared expert operating in full `d = 2688` with `relu2` (directly inherited from pretrained shared experts).

### Stage 4: Decoder Coda & Output Head (`L36–L52`, 17 Layers, 1 Pass)
- **`Block C` (`L36–L44`, 9L):** `M E M E M E M * E` — `L36` reads `Block AttnRes(v_0, v_{2,A}, v_{2,B})` (omitting empty `partial_C`), `L37–L44` read `Block AttnRes(v_0, v_{2,A}, v_{2,B}, partial_C)`, **`L43` (`CSA2-GQA Reindex`)** runs a **final audio grounding check** against `H_19` after the 2-pass loop completes, and `L44` commits block delta **`v_C`**.
- **`Block D` (`L45–L52`, 8L):** `M E M E M E M E` — `L45` reads `Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C)` (omitting empty `partial_D`), `L46–L52` read `Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, partial_D)` across inherited `Mamba-2` + `relu2 LatentMoE` refinement layers, and `L52` commits block delta **`v_D`**.
- **Final Read & Output Head:** **`Post-L52` `Block AttnRes(v_0, v_{2,A}, v_{2,B}, v_C, v_D)`** (`x_out`) → Final `RMSNorm` → inherited untied 40-language **LM Head**.

---

## 4. Single-Stream Interleaved Streaming Protocol

Audio chunks and generated transcript tokens share a **single unified stream** through `Stage 1 (L01–L19)`, matching DeepSeek-V4.1-Flash's multi-turn prefill/decode runtime (`User Turn = Audio Chunk Prefill`, `Assistant Turn = Text Decode`) and applying **native sequential `4:1` compression** directly on `H_19`.

### Special-Token-Inclusive `4k` Block Alignment

Every audio turn and every non-empty text turn—**including boundary and control tokens**—is aligned to an exact multiple of `4`, guaranteeing that sequential `4:1` compression on `H_19` naturally yields pure audio KV slots and pure text KV slots with **zero cross-turn modality mixing or cross-turn carry-over** (within an active text turn, `1–3` uncommitted tokens briefly stage in `H_19` until a 4-token group completes, while remaining immediately visible via `L20`'s uncompressed `W = 256` local SWA):

- **Control Tokens (100% inherited pretrained ChatML / EOS tokens — zero new or repurposed IDs):**
  - `<|im_start|>`: Audio chunk turn start (skips `L20–L52` decoder query path; feeds `H_19` KV/SWA only).
  - `<|im_end|>`: Turn boundary token matching its native ChatML semantics — as **audio-turn end** (runs `L01–L52`), triggers text decoding at `L20`; as **text-turn end** (predicted by `LM Head`), stops decoding for the current chunk and waits for the next audio chunk (never enters the `L20–L52` decoder query path, so input vs. output roles in the decoder are 100% unambiguous).
  - `<|endoftext|>`: End of streaming session.
- **Audio Block (`[<|im_start|>, a_1 .. a_{4k-2}, <|im_end|>]` = `4k` tokens):**
  - Because `<|im_start|>` and `<|im_end|>` occupy `2` tokens, audio frames are batched to **`4k - 2` frames** (`80 ms/frame`):
    - **Default (`480 ms`):** `6` frames → `[<|im_start|>, a_1..a_6, <|im_end|>]` = **`8` tokens** (`2` global KV entries).
    - **Low-Latency (`160 ms`):** `2` frames → `[<|im_start|>, a_1, a_2, <|im_end|>]` = **`4` tokens** (`1` global KV entry).
    - **Catch-Up (`800 ms`, `1120 ms`, ...):** `10, 14, ...` frames → `12, 16, ...` tokens (`3, 4, ...` global KV entries).
  - If frames accumulate during decoding to a non-aligned count, the ingress buffer briefly waits to complete the next `4k - 2` boundary (flushing with state-gated zero-padding — skipping `Mamba-2`/conv state updates on pad frames — only at stream end).
- **Text Block (`[t_1 .. t_m, <|im_end|>, (<|im_end|> pad...)]` = `4n` tokens):**
  - Decoding (`L20–L52`) **stops immediately** as soon as `t_m` outputs the first `<|im_end|>` (zero extra decoder query/residual latency; text-turn `<|im_end|>` never enters the `L20–L52` decoder query path).
  - To close an exact `4n`-token block in `H_19`, the runtime immediately feeds **`1–4` `<|im_end|>` tokens** (the emitted first `<|im_end|>` plus `0–3` trailing pad `<|im_end|>`s) in **one parallel micro-prefill through `L01–L19`** (plus their lightweight `H_19` `4:1` Global KV/indexer and `L20` Local SWA K/V projections):
    - Example (`m = 3`): `[t_1, t_2, t_3, <|im_end|>]` = `4` tokens (`1` `<|im_end|>` micro-prefilled through `L01–L19`; `0` extra pads).
    - Example (`m = 2`): `[t_1, t_2, <|im_end|>, <|im_end|>]` = `4` tokens (`2` `<|im_end|>`s micro-prefilled through `L01–L19`).
  - If `m = 0` (`<|im_end|>` emitted immediately at the audio-turn trigger): **`0` text tokens (`4 × 0`)** are appended to `L01–L19` (the next audio chunk's `<|im_start|>` immediately follows in `Stage 1`).

```text
[Audio Chunk 1 (6 frames = 480ms)]  → [<|im_start|>, a1..a6, <|im_end|>] (8 tok → 2 KV)
                                      └─ Decode: t1, t2, t3, <|im_end|> → micro-prefill 1×<|im_end|> in L01–L19 (4 tok → 1 KV)
[Audio Chunk 2 ("hel-")]            → [<|im_start|>, a7..a12, <|im_end|>] (8 tok → 2 KV)
                                      └─ Decode: <|im_end|> (m = 0 → keep chunk, 0 text tok appended to L01–L19)
[Audio Chunk 3 ("-lo")]             → [<|im_start|>, a13..a18, <|im_end|>] (8 tok → 2 KV)
                                      └─ Decode: t4, t5, <|im_end|> → micro-prefill 2×<|im_end|> in L01–L19 (4 tok → 1 KV)
[Final Chunk (End of Stream)]       → Decode: t6, <|endoftext|> (session terminates)
```

---

## 5. Parameter, Compute & VRAM Budget

### Weight & Active Compute Comparison

*(Component baseline: Audio Encoder `~0.6B`, 52L backbone `~3.3B` [`19L ≈ 1.2B`, `14L Pass 2 ≈ 0.85B`], Untied LM Head `~0.35B`, per-MoE `LatentMoE` active savings `~0.04B` after latent projections.)*

| Metric | Baseline `Nemotron-3.5-Transcribe` | **`Full-LatentMoE` (Finalized)** *(All 23/23 MoE SVD → LatentMoE)* | *Reference: Core-LatentMoE* *(Core 6 MoE only)* | *Reference: Direct-Upcycle* *(All 23 standard MoE)* |
| --- | --- | --- | --- | --- |
| **Effective Depth (Text)** | 52 layers (1.00×) | **66 layers (1.27×)** | 66 layers (1.27×) | 66 layers (1.27×) |
| **Audio Prefill Backbone Depth** | 52 layers / frame | **19 L/tok (36.5% · 2.74×)** per raw audio frame<br>**`63.8%` (`1.57×`)** chunk-amortized on 6-frame `480 ms` chunks incl. `<|im_start|>` + 66L `<|im_end|>` (`52.9%` on 10-frame `800 ms`; `118.3%` on 2-frame `160 ms`) | Same (`36.5%` raw / `63.8%` 6-frame amortized) | Same (`36.5%` raw / `63.8%` 6-frame amortized) |
| **Total Stored Parameters** | ~34.0B | **~11.9B** *(−65% vs baseline)* | ~27.5B | ~33.0B |
| **Stored Footprint (FP8 / Mixed NVFP4)** *(MoE `NVFP4` · Attn/Mamba/Audio `FP8` · Emb/LM `BF16`)* | ~35 GB / ~22 GB | **~13 GB / ~9.1 GB** *(~9.7 GB if Block D MoE stays FP8)* | ~28 GB / ~18 GB *(~20 GB if Block D FP8)* | ~34 GB / ~21 GB |
| **Audio Prefill Active Params** | ~3.9B *(Audio 0.6B + 52L ~3.3B)* | **~1.5B** *(Audio 0.6B + 19L ~0.9B; ~2.6× lighter per raw audio token; **~2.2B/frame** amortized on 6-frame chunks)* | ~1.8B *(~2.7B/frame amortized)* | ~1.8B *(~2.8B/frame amortized)* |
| **Text Decode Active (2 passes total, excl. Audio Enc)** | ~3.7B *(52L ~3.3B + LM Head ~0.35B)* | **~3.3B** *(−9% — lighter than baseline despite 66L!)* | ~4.0B *(+10% active for +27% depth)* | ~4.5B *(+23% active for +27% depth)* |

### Why 2-Pass Looping Does NOT Multiply Inference VRAM

- **Model Weight VRAM:** **+1–2% only** (Core weights `L22–L35` are reused identically across Pass 1 and Pass 2; only rank-64 cross-loop controllers and `L23–L52` + `Post-L52` Block AttnRes depth queries are added).
- **1-Hour Continuous Streaming Global KV (`45,000` frames at `80 ms/frame`, `480 ms` = 6-frame default chunks):**
  - `7,500` audio chunks × `8` tokens (`[<|im_start|>, a_1..a_6, <|im_end|>]`) = `60,000` audio-turn tokens (`15,000` compressed entries) + `~12,000` `4n`-aligned text tokens (`~3,000` entries) = **`~18,000` total entries** × (`4 layers × 2KV × 128 × 2 = 2,048` per-layer KV + `d_idx = 128` shared indexer keys = `2,176` elements/entry, reused identically across Pass 1 and Pass 2):
    - **BF16:** `~75 MiB` | **FP8:** `~37 MiB` | **NVFP4 (`K,V` NVFP4 w/ 16-elem FP8 scales + `d_idx` FP8):** **`~22 MiB`** *(or `~21 MiB` if `d_idx` is also NVFP4)*
- **Constant $O(1)$ Recurrent & Local States (Length-Independent):**
  - `Stage 0` Audio Encoder: `32` fixed left-context KV windows (shift-relative RoPE).
  - `Mamba-2` (All 23 layers, built-in `d_conv = 4`): `9` Causal Encoder (`L01–L19`) + `6 × 2 = 12` Loop Core (`L22–L35` × 2 passes) + `8` Coda (`L36–L52`) = **`29` fixed recurrent/conv states**.
  - `Stage 1` SWA (`W = 512`): `L06`, `L13` GQA (`2KV`) KV caches = `2` fixed windows.
  - `Decoder` SWA (`W = 256`, `2KV`): `L20` (`1×`, over uncompressed `H_19`) + `L27, L34` (`2×` passes each) + `L43` (`1×`) = `6` small ring buffers.
  - `Block AttnRes`: **`5` peak live vectors per active token** (`[v_0, v_{1,A}, v_{1,B}, v_{2,A}, partial_B]` during Pass 2 Block B, `[v_0, v_{2,A}, v_{2,B}, v_C, partial_D]` during `L46–L52`, and `[v_0, v_{2,A}, v_{2,B}, v_C, v_D]` at the `Post-L52` final read).
- **Training Activations (Only Place Memory Scales with Passes):** Activations inside `L22–L35` scale by `2×` for backprop — and under CED-first training, only apply to decoder text tokens (`<|im_end|> + t_1..t_m`), mitigated with standard activation checkpointing.

---

## 6. Training, Distillation & NVFP4 Deployment Roadmap

Because CTC is excluded, alignment is preserved directly through the inherited weights (`23/23 Mamba-2` + `6/6 GQA` 100% preserved) and frozen **`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** teacher distillation. Phase 1 follows a **CED-First 3-stage curriculum (`1a → 1b → 1c`)** so every stage inherits 100% of the prior stage's adapted weights without cold-state shock.

- **Optimizer, Hardware & Blackwell NVFP4 Training Recipe (`2× B200 180 GB`, 2-way FSDP):**
  - **Optimizer:** **`Muon`** (Newton-Schulz orthogonalized momentum on 2D linear/expert matrices; `AdamW` on `< 1%` 1D norms, biases, Mamba-2 `A/D/dt_bias/conv1d`, routers, and `Block AttnRes` queries). Because `Full-LatentMoE` shrinks the student to `~11.9B` from Phase 1b onward, **`FP32`-master Muon (`10 B/param`)** fits comfortably across **every phase** (`1a`: `~151 GB/GPU` [`~109 GB` BF16-SR], `1b`: `~128 GB/GPU`, `1c`: `~92 GB/GPU`, `2`: `~119 GB/GPU`, `3`: `~126 GB/GPU`) — zero `BF16-SR` precision compromise required (optional `BF16-SR` lowers Phase 2–3 further to `~97–104 GB/GPU`).
  - **Optional Native NVFP4 Training Acceleration (per NVIDIA *Pretraining LLMs with NVFP4*, arXiv:2509.25149):** Run `L03–L44` MoE/FFN GEMMs via Blackwell Transformer Engine (`NVTEGroupedTensor`) with **2D `16×16` weight scaling**, **1D `1×16` activation/gradient scaling**, **`16×16` RHT on `Wgrad` inputs**, and **hardware stochastic rounding on backward gradients only** (RTNE on forward). Keep **`Stage 0`, `L01–L02`, `Block D (L45–L52)`, `Mamba-2` SSM scan, `CSA2-GQA` softmax/indexer, routers, `Block AttnRes`, `Rank-64` controllers, `Token Embedding`, and `LM Head`** in `BF16/FP8`, and switch to a **BF16 cooldown** in the final ~15–20% of Phase 2 before Phase 3 QAD.

### Phase 1a — Pure CED Conversion (1-Pass, 52L, Uncompressed `H_19` `GQA` · Standard MoE · Zero Random Init)
- **Architectural Setup:** Turn **CED ON from Step 0** (`<|im_start|>` and audio frames `a_i` skip the `L20–L52` decoder query path; strictly audio-end `<|im_end|>` and `t_1..t_m` run `L20–L52` queries). Retain 100% of inherited `Mamba-2` (23L), standard `MoE` (23L), and `GQA (32Q/2KV)` weights, rewiring only the K/V input source of `L27, L34, L43` from `H_26/33/42` to `H_19`.
- **Data Regime:** Offline utterances (`≤ 30 s`, `≤ 374` audio frames) wrapped as `4k`-aligned `[<|im_start|>, a_1..a_{4k-2}, <|im_end|>, t_1..t_m]` (with `t_m` predicting `<|im_end|>`, matching the Teacher's native end-of-turn output 1:1).
- **Frozen:** `Audio Encoder`, `Connector`, `Token Embedding`, `L01–L19`, `LM Head`.
- **Trainable:** `L20–L52` (`L20, L27, L34, L43` GQA at standard LR; `Mamba-2` + `MoE` at low LR for cold-state decoder adaptation).
- **Objectives:** Next-token KL logit distillation from frozen offline `Nemotron-3.5-Transcribe-30B-A4B` + multilingual ASR cross-entropy → produces the lossless **`Pure-CED-52L`** checkpoint. Because `L01–L19` stays frozen in Phase 1a, `Pure-CED-52L` shares `Stage 0 + L01–L19` bit-for-bit with the already-resident frozen original Teacher, so only its **`L20–L44` slice (`~15.1B` FP8)** needs to stay resident as the frozen **`CED-Teacher`** in Phase 1b–1c.

### Phase 1b — `CSA2-GQA` (`4:1` Compression · Sparse Indexer · Local SWA) & `Full-LatentMoE` (All 23 MoE Layers SVD, 1-Pass, CED ON)
- **Architectural Setup:** Keep 100% of Phase 1a's CED-adapted `L20, L27, L34, L43` `GQA (32Q/2KV)` weights and attach the `4:1` `H_19` compressor, shared `d_idx = 128` hierarchical sparse indexer (`L20 Full`, `L27/L34/L43 Reindex`), and `W = 256` Local SWA (`32Q/2KV, ALiBi`); warm-start **all 23 MoE layers (`L01–L19` 8L, `L21` 1L, `L22–L35` 6L, `L36–L52` 8L)** into `relu2 LatentMoE (l = 672)` via rank-672 truncated SVD (`~33.0B → ~11.9B`).
- **Data Regime (2-Stage Length Curriculum):**
  - **Stage 1 (Local-Frontier Stabilization):** Capped at **`≤ 12 s` (`≤ 150` audio frames → `≤ 152` audio-block tokens, filtered by `audio_tokens + m ≤ 256`)**, keeping the entire utterance inside `L20`'s `W = 256` Local SWA window while the `4:1` compressor, indexer, and 23 `LatentMoE` SVD projections warm up.
  - **Stage 2 (Global-KV Grounding):** Expand to **`≤ 30 s` (`≤ 374` audio frames → `≤ 376` audio-block tokens, `4k - 2` aligned)** so `L20`'s Local SWA overflows and the `4:1` Global KV + sparse indexer path is explicitly trained under CED.
- **Frozen:** `Audio Encoder`, `Connector`, `Token Embedding`, `LM Head`.
- **Trainable:** All `L01–L52` backbone modules (`23 LatentMoE` layers, `4:1` compressor, indexer, `CSA2-GQA`, and `23 Mamba-2` at low LR; `~10.6B` trainable total).
- **Objectives:** Feed the frozen original Teacher's `L19` output (`H_19`) into the frozen **`Pure-CED-52L`** `L20–L44` slice (zero duplicated `L01–L19` VRAM) for **3-point exact hidden-state alignment** (`L19 → Teacher L19` to recover `Stage 1` 8-layer SVD error, `L35 → CED-Teacher L35`, `L44 → CED-Teacher L44`) + frozen original Teacher KL logit distillation + multilingual ASR cross-entropy.

### Phase 1c — 2-Pass Message Loop & Full-Decoder `Block AttnRes` Activation (CED ON, 52L → 66L)
- **Data Regime:** Same `4k`-aligned CED offline regime (`≤ 30 s`, `≤ 374` audio frames) — 2-pass activations run only over decoder text tokens (`<|im_end|> + t_1..t_m`), keeping training memory 3–5× lighter than non-CED looping.
- **Architectural Activation:** Enable **Pass 2** (`Rank-64 Zero-Init Cross-Loop Controllers` on all Core layers `L22–L35`, separate Pass 2 `Mamba-2` states, `L34` Cross-Pass `Reuse`) and **Block Attention Residuals** across `L23–L52` + `Post-L52` (block deltas `v_{p,A}, v_{p,B}, v_C, v_D` + `v_0`, key-only `RMSNorm`). Zero initialization ($q_l = 0$, $W_{\text{gain}} = W_{\text{forget}} = 0$) yields uniform $1/K$ block averages whose Pre-`RMSNorm` / Final `RMSNorm` inputs match converged Phase 1b at Step 0 (up to negligible $\epsilon$ scaling).
- **Frozen:** `Audio Encoder`, `Connector`, `Token Embedding`, `L01–L19` (SVD-recovered in Phase 1b), Coda Mamba-2/LatentMoE weights (`L36–L42`, `L45–L52`), `LM Head`.
- **Trainable:** `L20–L35`, `L43–L44`, cross-loop controllers, and all lightweight `Block AttnRes` depth-query parameters across `L23–L52` + `Post-L52 (q_out)` (`~4.0B` trainable).
- **Objectives:** Scale-invariant hidden-state alignment on block-boundary `Block AttnRes` reads (`RMS(x_36) → RMS(CED-Teacher L35)` over `[v_0, v_{2,A}, v_{2,B}]`, and `RMS(x_45) → RMS(CED-Teacher L44)` over `[v_0, v_{2,A}, v_{2,B}, v_C]`) + frozen original Teacher KL logit distillation + multilingual ASR cross-entropy.

### Phase 2 — End-to-End Chunk-Causal Streaming & Turn-Boundary (`<|im_end|>`) Adaptation
- Enable **Chunk-Causal Masks** (`480 ms` = 6 frames default / `160 ms` = 2 frames / `800 ms` = 10 frames catch-up with fixed left-context cache and shift-relative RoPE) in the 32-layer Audio Encoder, and enable `W = 512` SWA on `L06` and `L13`.
- Construct `4k`-aligned single-stream interleaved sequences (`<|im_start|>...<|im_end|>`, text-turn `<|im_end|>`, session-end `<|endoftext|>`) using offline word end-timestamps extracted from the Teacher (with 1-chunk lookahead).
- **Exact CED Gather/Scatter & Loss Masking (1:1 Inference Match):**
  - **Skip `L20–L52` Decoder Query Path (`L01–L19` + `H_19` KV/SWA projections only, `Loss = 0`):** `<|im_start|>`, audio frames `a_i`, and—for non-empty text turns (`m > 0`)—**all `1–4` text-turn `<|im_end|>` tokens** (emitted first `<|im_end|>` + `0–3` trailing pads).
  - **Never Appended to `L01–L19` (`0` tokens):** `m = 0` `<|im_end|>` and `<|endoftext|>` (preserving exact `4k` alignment).
  - **Enter `L20–L52` & Compute Loss on Output Logits:** Strictly **audio-turn closing `<|im_end|>`** (target = `t_1`, `<|im_end|>`, or `<|endoftext|>`) and **`t_1..t_m`** (`t_1..t_{m-1}` target = `t_2..t_m`; `t_m` target = the **first `<|im_end|>`** or `<|endoftext|>`).
- Include **5–10% Noisy Prefix Augmentation** (occasional simulated prior-chunk substitution/deletion) so the single stream trusts `H_19` acoustic evidence over minor past transcript errors.
- **Masked Offline-to-Streaming Teacher KL:** Run the frozen offline `Nemotron-3.5-Transcribe-30B-A4B` Teacher in parallel on the utterance's offline `[ALL AUDIO] → [stripped text prefix t_1..t_k]` (with `<|im_start|>` and `<|im_end|>` removed, preserving any noisy-prefix tokens so Teacher logits condition on the same text prefix). Set **`Loss_KL = 0` on all `<|im_end|>` and `<|endoftext|>` targets** (audio-end trigger when `m = 0`, and `t_m` ending each chunk or session) so streaming CE learns chunk-end vs. session-end timing without interference; on text-token (`t_1..t_m`) targets only, apply KL over the renormalized text vocabulary $V \setminus \{\text{<|im\_end|>}, \text{<|endoftext|>}\}$ (with low KL weight, e.g., $\lambda_{\text{KL}} \approx 0.1\text{–}0.3$, optionally decayed late in Phase 2).
- **Frozen:** Pretrained `Token Embedding` (entire table) and pretrained vocabulary rows of `LM Head` (except `<|im_end|>` and `<|endoftext|>`).
- **Trainable:** `Stage 0` (`Audio Encoder` + `Connector`), `L01–L19`, `L20–L52`, and the `<|im_end|>`, `<|endoftext|>` rows of `LM Head` (`~11.2B` trainable — fits cleanly in **`FP32`-master `Muon`** at `~119 GB/GPU` on `2× B200`) — fine-tuned at low learning rates on multilingual streaming ASR data using streaming cross-entropy + the masked offline-to-streaming Teacher KL above.

### Phase 3 — Mixed-Precision NVFP4 QAD (Weights + Global KV)
- Apply **Quantization-Aware Distillation (QAD)** into Mixed **NVFP4** (`~126 GB/GPU` in **`FP32`-master `Muon`** on `2× B200`) using the converged BF16 (post-cooldown) Phase 2 model as teacher:
  - **Weights:** `NVFP4` (`0.5625 B/param`, 16-element FP8 micro-scaling blocks) for all 23 `relu2 LatentMoE` weights (optionally retaining `Block D` `L45–L52` MoE in `FP8`), `FP8` for `Stage 0`, attention, and `Mamba-2` projections, and `BF16` for `Token Embedding` and `LM Head`.
  - **Global KV Cache:** Explicit **`NVFP4` quantization & calibration** for the 4 per-layer `4:1` compressed `CSA2-GQA` Global KV caches (`4 × 2KV × 128 × 2 = 2,048` elems, with shared `d_idx = 128` indexer keys in `FP8` or `NVFP4`), enabling single **`12–16 GB VRAM` GPU** real-time 40-language streaming deployment (**`~9.1 GB`** Mixed NVFP4 weights, or **`~9.7 GB`** if `Block D` MoE stays `FP8`, plus `~22 MiB/h` Global KV).

---

## 7. Architecture References

- [DeepSeek-V4.1-Flash.md](../reference/architecture/DeepSeek-V4.1-Flash.md) — Causal Encoder–Decoder (CED), CSA2 (`Full / Reindex / Reuse`), hierarchical sparse indexer, FP4 global KV.
- [Inkling-2-Mini.md](../reference/architecture/Inkling-2-Mini.md) — Prelude / 2-block Loop Core / Coda layout, 4-point attention placement, message-based looping, full-decoder Block Attention Residuals, rank-64 controllers.
- [Nemotron-3.5-Super-VL.md](../reference/architecture/Nemotron-3.5-Super-VL.md) — LatentMoE, Mamba-2/Transformer hybrid interleaving.
- [DeepSeek-V4-Flash.md](../reference/architecture/DeepSeek-V4-Flash.md) — CSA 4:1 compression and local SWA branch pairing.
- [GLM-5.4.md](../reference/architecture/GLM-5.4.md) — Cross-pass sparse index reuse and hybrid loop KV caching.
