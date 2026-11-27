# Global State Model (GSM) Architecture

## Summary

The Global State Model (GSM) is a causal encoder–decoder architecture that separates historical information aggregation from layer-by-layer decoding. The encoder retrieves and aggregates information from the causal history into recent representations. The decoder layers then reuse a fixed-size shared key–value (KV) state instead of independently indexing and storing the full history.

The shared state is a window of recent KV entries enriched with retrieved historical information; it is not a single global vector.

## Architecture at a glance

| Property | Description |
| --- | --- |
| Model type | Causal encoder–decoder language model. |
| Encoder | Builds causal representations and performs multi-stage retrieval over historical KV. |
| Aggregation | Accumulates retrieval outputs across designated encoder stages, reusing the encoder attention's local window and Top-K selections. |
| Shared state | KV entries derived from the final encoder representations and accumulated retrieval outputs; the decoder reads the most recent `M = W + K` valid entries. |
| Decoder | Each layer forms its own query, while all layers attend to the same shared KV state. |

## Data flow

```text
Input sequence
      │
      ▼
Causal encoder ───────────────► Historical KV bank
      │                                  │
      ├─ aggregation stage 1 ◄── Top-K selections + local window
      ├─ aggregation stage 2 ◄── Top-K selections + local window
      ├─ ...                              │
      ▼                                  │
Final encoder representations            │
      │                                  │
      └──── fuse with accumulated retrieval outputs
                         │
                         ▼
              Shared KV state (recent M entries)
                         │
             ┌───────────┼───────────┐
             ▼           ▼           ▼
        Decoder 1    Decoder 2   ... Decoder L
        own query    own query       own query
             └────── same shared KV state ──────┘
                         │
                         ▼
                       Output
```

## Components

### Causal encoder and history representations

The encoder processes the sequence causally. Its attention layers construct historical KV representations and select sparse historical positions, while also retaining a local window. These representations and selections provide the retrieval source for the aggregation stages.

### Multi-stage history aggregation

Let `h_t^(s)` be the encoder representation at position `t` for aggregation stage `s`, and `r_t^(s)` the retrieval output accumulated through that stage. The initial retrieval output is zero. The first stage forms its query from the current representation; later stages condition their query on both the current representation and the retrieval accumulated so far:

```text
u_t^(1) = h_t^(1)
u_t^(s) = [h_t^(s); r_t^(s-1)]                    (s > 1)
q_t^(s) = Query_s(RMSNorm_s(u_t^(s)), position_t)
Δr_t^(s) = Output_s(Attention(q_t^(s), local_window, selected_history_KV))
r_t^(s) = r_t^(s-1) + Δr_t^(s)
```

At each stage, the aggregation branch reuses the corresponding encoder layer's local window, historical KV bank, and Top-K indices. The aggregation query computes attention over those selected entries; it does not select a new Top-K set. Retrieval outputs accumulate across stages without being written back into the main encoder path between stages.

### Shared state construction

After the encoder finishes, its final representation `e_t` is fused with the accumulated retrieval output. A shared KV mapping converts the result into one state entry for position `t`:

```text
z_t = e_t + r_t^(S)
m_t = KV_shared(z_t, position_t)
```

At position `t`, the decoder attends to the most recent `M` valid entries:

```text
M = W + K
state_t = [m_(t-M+1), ..., m_t]
```

`W` is the local-window size and `K` is the sparse retrieval budget. Document boundaries and position masks restrict which entries are valid. The encoder incorporates retrieved distant information into recent representations before they enter this state.

### Shared-state decoding

Each decoder layer generates a query from the representation passed forward from the preceding layer. The layer uses its own query and output projections, but attends to the same shared KV state as every other decoder layer. The shared state does not change between decoder layers at a given position, and the decoder performs no additional long-range indexing.

As the sequence advances, the causal encoder processes the next position and constructs the corresponding state entry. The decoder then uses the updated recent state window for that position.

## Source

- Yunao Zheng et al., [GSM: Efficient Language Modeling with Shared Global State](https://arxiv.org/abs/2609.33465), arXiv:2609.33465v3, §§3.1–3.3.
