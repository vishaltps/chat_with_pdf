# RAG Experiments

Deliberate knob-turning to build intuition. For each: change **one** variable, ask the
**same** questions, record what changed and a hypothesis for *why*.

Fixed question set (use the same ones every time so results are comparable):
1. "What was my most recent company?"
2. "What was my first company's name?"   ← positional/ordering question (hard for embeddings)
3. "Did the user make any open source contribution?"
4. "What is the recipe for sourdough?"   ← out-of-document; must decline

Baseline config: `CHUNK_SIZE=500`, `CHUNK_OVERLAP=100`, `TOP_K=5`, `RELEVANCE_MAX_DISTANCE=0.75`, Voyage `voyage-3.5-lite` (1024-d).

---

## Experiment 0 — Model choice (generation stage)

Same prompt, same retrieved chunks; only `CHAT_MODEL` changed.

Q: "first company" — Haiku declined-and-then-answered (self-contradiction) on an ambiguous
positional question; Opus answered cleanly with one citation. Same retrieval both times, so the
delta is generation, not retrieval.

**Hypothesis:** stronger instruction-following resolves the "say ONLY the decline" rule that Haiku
softened, and resolves the ambiguous "first" correctly. Model choice is a knob on the *generation*
stage. Cost: Opus ≈ 5× Haiku — worth it for a demo; for volume, try tightening the prompt first.

---

## Experiment 1 — Chunk size

Re-ingest the same PDF at each size (replace-on-filename, so just re-run `ingest` after editing
`CHUNK_SIZE`), then ask the fixed questions.

| `CHUNK_SIZE` | Top distance (Q3) | Citation precision | Answer quality | Notes |
|---|---|---|---|---|
| 250 | 0.398,0.424 | p.5, p.5 | Excellent | |
| 500 (baseline) | 0.424, 0.435 | p.5, p.2 | Good | |
| 1000 |0.424, 0.441 | p.5, p.3 | Not so good | |

**Watch:** smaller chunks → sharper (lower) distances and more precise page citations, but risk
splitting context across chunks. Recall the clustered ~0.64 distances at 500 — does 250 separate them?
**Observation:** Distance rose and answer quality fell as chunks grew (250 → 0.398/Excellent, 1000 → 0.441/Not so good), monotonically. Citations were also more consistent at 250 than at 1000.
**Hypothesis:** A big chunk's vector is the average of everything in it, so the relevant signal gets diluted — higher distance, noisier passage for the LLM. Small chunks isolate the answer: sharper match, cleaner citation. The opposite risk (chunks too small to hold a complete idea) would appear well below 250 tokens; not hit here.

---

## Experiment 2 — top_k

One chunk size; vary `TOP_K`.

| `TOP_K` | Answer quality | Failure mode |
|---|---|---|
| 2 | | misses the answer? | you › What is multi-head attention?
pdf › Multi-head attention is a mechanism where, instead of performing a single attention function with d_model-dimensional keys, values, and queries, the model linearly projects the queries, keys, and values h times with different learned linear projections to d_k, d_k, and d_v dimensions respectively. The attention function is then performed in parallel on each of these projected versions, yielding d_v-dimensional output values. These outputs are concatenated and projected again to produce the final values (p. 4).

The key benefit of multi-head attention is that it allows the model to jointly attend to information from different representation subspaces at different positions, whereas with a single attention head, averaging inhibits this capability (p. 4).
| 5 (baseline) | | | you › What is multi-head attention?
pdf › Multi-head attention is an extension of the scaled dot-product attention mechanism that allows a model to jointly attend to information from different representation subspaces at different positions (p. 4).

Instead of performing a single attention function with full-dimensional keys, values, and queries, multi-head attention linearly projects the queries, keys, and values multiple times (h times) with different learned projections to lower dimensions (dk, dk, and dv respectively). The attention function is then performed in parallel on each of these projected versions, yielding dv-dimensional output values. These outputs are concatenated and projected once more to produce the final result (p. 4).

The key advantage is that "with a single attention head, averaging inhibits" the model's ability to attend to different representation subspaces, whereas multi-head attention overcomes this limitation (p. 4).

In the Transformer architecture described in the document, h = 8 parallel attention heads are employed, with dk = dv = dmodel/h = 64, such that the total computational cost remains similar to single-head attention with full dimensionality (p. 5).

| 10 | | vague/unfocused from too much context? | you › What is multi-head attention?
pdf › Multi-head attention is a technique where instead of performing a single attention function, the model linearly projects the queries, keys, and values multiple times with different learned linear projections, then performs the attention function in parallel on each of these projected versions (p. 1).

Specifically, the model computes h parallel attention heads, each operating on projected versions of the queries, keys, and values in reduced dimensions (dk, dk, and dv respectively). Each head produces dv-dimensional output values, which are then concatenated and projected again to produce the final output (p. 3).

The key benefit of multi-head attention is that "it allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this" (p. 1). In the Transformer architecture, h = 8 parallel attention heads are employed, with dk = dv = dmodel/h = 64, and "due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality" (p. 3).
| 15 | | vague/unfocused from too much context? | you › What is multi-head attention?
pdf › # Multi-Head Attention

Multi-head attention is a mechanism where instead of performing a single attention function, the model linearly projects the queries, keys, and values multiple times with different learned projections, then performs the attention function in parallel on each set of projections (p. 1).

Specifically, the process works as follows:

- The queries, keys, and values are projected **h times** with different learned linear projections to dimensions d_k, d_k, and d_v respectively (p. 1)
- The attention function is performed in parallel on each of these projected versions, yielding d_v-dimensional output values (p. 1)
- These outputs are concatenated and projected again to produce the final values (p. 1)

## Key Benefits

**Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.** (p. 1)

## Implementation Details

In the Transformer architecture specifically, the model employs **h = 8 parallel attention layers (heads)**. For each head, d_k = d_v = d_model/h = 64. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality (p. 3).

**Observation:** k=2 and k=5 cited the precise definitional pages (p.4–5) and stayed focused. k=10 and k=15 produced longer, more elaborately formatted answers and citations drifted to p.1/p.3 — the abstract/intro, where multi-head attention is only mentioned in passing. No "missing answer" at k=2 because this topic is densely covered.
**Hypothesis:** top_k is a recall↔noise dial. Too few risks missing the answer (would bite on a thinly-covered question, not this one); too many floods the prompt with marginally-relevant chunks that inflate the answer and pull citations toward incidental mentions. Sweet spot here: 2–5.

---

## Experiment 3 — The "I don't know" boundary

Vary `RELEVANCE_MAX_DISTANCE`. Ask in-document questions AND clearly-outside ones.

| Threshold | Sourdough (should decline) | Real questions (should answer) |
|---|---|---|
| 0.6 (stricter) | | wrongly declines? | I couldn't find this in the document. (Immidiate Answer)
| 0.75 (baseline) | declines ✓ | | I couldn't find this in the document. (took some time)
| 0.9 (looser) | answers from junk? | |  I couldn't find this in the document. (too some extra time)

**Goal:** honest without being over-cautious — decline true out-of-doc questions while never
refusing answerable ones.
**Observation:** All three thresholds correctly declined the out-of-doc question, but response time differed: stricter declined instantly, looser took longer. Cross-referencing the other experiments: real questions sit at ~0.40 distance, the out-of-doc question's nearest chunk is ~0.6–0.7 (it tripped the gate at 0.6 but not 0.75).
**Hypothesis:** A strict threshold catches out-of-doc questions at the relevance gate (free, instant, no LLM); a loose threshold lets them reach the LLM, which declines anyway but costs a call + latency. Since real questions (~0.40) and junk (~0.6–0.7) are well separated, the threshold belongs in the gap — ~0.55 declines junk instantly while still answering everything real. The baseline 0.75 was too high (junk slipped past the gate).

---

## Takeaways

_What you understand now that you didn't at Task 0; what you'd change to make this production-grade
(re-ranking, better chunking, an evaluation harness)._
