# What changed and why: Metal on M5 Max for Qwen4-35B-A3B

Each section is one change: the problem it addresses, what the change does, what it gained, and whether it changes the
numbers the model produces. Build, run and flag reference: [METAL-M5-QWEN4.md](METAL-M5-QWEN4.md).

## Context

- **Hardware:** Apple M5 Max, 40-core GPU, 64 GB unified memory (~560 GB/s measured DRAM read). Metal 4 with the tensor
  API (`matmul2d`): fp16 ~64 TFLOP/s, int8 x int8 -> int32 ~123 TOPS in a microbenchmark.
- **Model:** Qwen4-35B-A3B in Q8_0 (MoE, ~3B active parameters per token). 40 layers: 30 Gated DeltaNet layers and 10
  sparse-attention (QSA) layers. A QSA layer scores the cached keys in pools of 4 with a small "lightning indexer"
  (4 heads, dim 128), keeps the top 512 pools (2048 keys) plus the current partial pool, and runs attention (16 query
  heads, 2 KV heads, head dim 256) over those 2051 keys only. A 41 GB BF16 n-gram embedding table stays on SSD.
- **Measuring:** wall-clock t/s on this model moves +-10% with page-cache state (the n-gram table is read from SSD), so
  kernel changes were compared by summed GPU time per graph (`GGML_METAL_GPUTIME=1`) and per-op profiles
  (`GGML_METAL_PROF=1`). End results are wall clock, from `llama-bench` and from a live `llama-server` with MTP.
- **Numerics checks:** changes that should not change results were checked byte-for-byte (greedy generation, 200 tokens
  after a ~30k-token prompt). Changes that do were checked with KL divergence of the logits against a reference
  (`llama-perplexity --kl-divergence`) and perplexity.

## 1. Dense flash attention for prefill (`m5-freeze-1`)

**Problem.** Every QSA attention op carries the indexer's `n_kv_max = 2051` hint, so the Metal backend always took the
sparse path: build a list of the selected keys per query row, then run the vec kernel, which handles one query row per
simdgroup. During prefill at short context the lists cover almost all keys anyway, and the vec kernel ran at ~3 TFLOP/s.

**Change.** For batches of more than 8 queries, use the dense flash-attention kernel (with the mask) when
`n_kv_max >= 0.1 * n_kv`. The crossover was measured: dense wins up to ~10x more keys than the list length.

**Gain.** Prefill pp2048 GPU time per graph 728 -> 631 ms (-13%).
**Numerics.** Different kernel, different summation order: KLD 0.004 at 512 context, perplexity unchanged.

## 2. INT8 prefill matmuls, W8A8 (`m5-freeze-1`, opt-in `GGML_METAL_W8A8=1`)

**Problem.** Q8_0 weights are already int8 with one scale per 32 values, but the tensor kernels dequantized them to fp16
and multiplied by fp32 activations. The M5's int8 matmul is ~1.9x the fp16 rate.

**Change.** Activations are quantized to int8 per 32 values (with a float scale) by a small kernel; the matmul runs
int8 x int8 -> int32 per 32-wide block and rescales into a float accumulator. Separate kernels for the MoE expert matmul
(`mul_mm_id`, 128-row tiles; 64 rows ran at half speed) and dense matmuls (32 x 128 or 32 x 64 tiles, element
coordinates precomputed once: computing them per step dropped the microbenchmark from 76 to 11 TOPS). Used from 32
tokens up; below that fp16 is faster.

**Gain.** MoE gate/up 18.5 -> ~22 TFLOP/s, dense 44 -> 58 TFLOP/s; prefill GPU time 631 -> 573 ms (cumulative -21%).
**Numerics.** KLD 0.015 at 512 context, the same size as the difference between llama.cpp's own CPU and Metal backends
(0.0155; the CPU backend also uses int8 activations). Perplexity within noise.

## 3. Fused MoE gate + up + SwiGLU (`m5-freeze-1`)

**Problem.** The GGUF stores the expert gate and up matrices separately, so each MoE layer ran two expert matmuls, two
activation passes and a SwiGLU op, with two large intermediates. Merging the weights at load time would cost ~24 GB.

**Change.** A Metal fusion `{MUL_MAT_ID, MUL_MAT_ID, GLU(swiglu)}`: one matmul stages matching gate and up rows against
the same activation tile and writes `silu(g) * u` directly. Works on both the fp16 and the INT8 path.

**Gain.** -3.1% to -3.5% prefill GPU time. **Numerics.** Identical perplexity to 4 decimals.

**Decode fix (after `m5-freeze-4`).** The graph optimizer packed gate, up and SwiGLU into one node for reordering even
for single-token batches, which this fusion never runs (decode uses the matrix-vector kernels). The packing changed the
concurrency of decode graphs: short-context decode was 2.5% slower than upstream (80.2 vs 83.2 t/s). The pattern is now
packed only when the fused kernel will run; decode is back within ~1% of upstream. Output is byte-identical.

## 4. Sparse attention index lists for decode (`m5-freeze-2`)

**Problem.** At long context, decode spent most of its extra time in the kernel that turns each mask row into a list of
selected keys: one threadgroup per row reading a 128k-entry row with poorly coalesced loads.

**Change.** Scan the row in coalesced chunks (32 entries per thread, half4 loads) and place the positions with a
threadgroup prefix sum. Same ascending output.

**Gain.** Decode 66.4 -> 70.1 t/s at 128k (+5.6%), 56.6 -> 63.2 t/s at 256k (+12%). **Numerics.** Bit-identical.

## 5. Key selection for decode (`m5-freeze-3`)

**Problem.** Each QSA layer gathered all pooled index keys into an f32 copy (16.8 MB per layer at 128k) before the
indexer read them, and the top-k radix select used one atomic per key.

**Change.** A fusion `{GET_ROWS, RESHAPE, LIGHTNING_INDEXER}`: the indexer reads the pooled q8_0 keys in place through
the row list. The top-k histogram aggregates atomics per simdgroup (lanes that hit the same bin add once). The model
graph orders the indexer inputs so the gather sits right before the indexer.

**Gain.** Decode at 128k +4% (72.9 t/s), at 256k +9% (69.0 t/s). Together with section 4: +10% at 128k, +22% at 256k.
**Numerics.** Bit-identical.

## 6. Sparse attention for prefill: one threadgroup per token and KV head (`m5-freeze-4`)

**Problem.** Above ~21k context, prefill used the sparse vec path: per query row and head, gather 2051 selected K/V rows
and do scalar dot products. All 8 query heads that share a KV head attend to the same rows (the selection is per token),
so every row was gathered and dequantized 8 times: ~18 GB of cache traffic per layer per 1024 tokens. This took
15-16 ms per layer per 1024 tokens, a third of all prefill time at 32k. (The other suspect, writing the
[n_kv x n_tokens] mask, measured at 0.2-0.6 ms and was left alone.)

**Change.** A new kernel, `kernel_flash_attn_ext_sparse_mma`: one threadgroup per (token, KV head). For each step of 32
listed keys it gathers the K rows once (dequantized to fp16 in threadgroup memory), computes the 8 heads x 32 keys scores
with 8x8 simdgroup matrices (the heads are the matrix rows), runs the online softmax, gathers the V rows into the same
buffer and accumulates P x V. Four simdgroups split the score columns, the softmax rows and the output columns. The
running max is updated lazily (only when it grows by more than e^8; the final normalization uses the same max), which
skips most rescales of the output. Used for batches of more than 8 queries with an 8:1 head ratio, f16 or q8_0 KV and
head size 128 or 256. Its cost no longer grows with context (~5 ms per layer per 1024 tokens from 8k to 128k), so it
replaces the dense kernel from ~6.8k context up (threshold 0.3 instead of 0.1).

What did not help: 16 keys per step (less memory, more barriers), 8 simdgroups, a transposed K layout (2x slower), a
double-buffered index list. The kernel is limited by occupancy: 4 KB more threadgroup memory costs ~12%.

**Gain.** Attention per layer per 1024 tokens: 15.8 -> 4.6 ms at 32k, 17.2 -> 5.3 ms at 128k.
**Numerics.** Different summation order. At long context any rounding difference can flip a few top-k picks in later
layers, so KLD there is dominated by selection flips: the two existing exact kernels (dense vs vec) already differ by
0.060 at 32k. Against an all-dense reference the old vec kernel scores 0.0606 and the new kernel 0.0600, so they're
equally accurate. Perplexity unchanged. Off switch: `GGML_METAL_FA_SPARSE_MMA=0`.

## 7. Lightning indexer, batched (`m5-freeze-4`)

**Problem.** The indexer kernel computed one token at a time with 8-row head tiles, but the model has 4 indexer heads,
so half of every matrix multiply was padding, and it re-staged the query and synchronized twice per token. At 128k it
took 6.2 ms per layer per 1024 tokens (~5.6 TFLOP/s).

**Change.** `kernel_lightning_indexer_v2`: the 8 rows of each tile are (token, head) pairs (2 tokens x 4 heads), 16
tokens per threadgroup are staged once, and the ReLU-weighted head sums run one lane per (token, key). Same arithmetic in
the same order, so the scores are bit-identical. Used for batches of 8 or more tokens (decode keeps the old kernel,
which is slightly faster for 1-3 tokens).

**Gain.** 6.1 -> 3.1 ms per layer per 1024 tokens at 128k. **Numerics.** Bit-identical (greedy output byte-identical).
Off switch: `GGML_METAL_LI_V2=0`.

## Where the time goes now (prefill, 2048 tokens at 128k context, GPU)

Total 774 ms vs 591 ms at zero context. The remaining context-dependent cost: attention 95 ms, indexer 64 ms, top-k 17 ms,
mask 13 ms. The rest is the MoE and DeltaNet layers, which do not depend on context length.

Ideas not done yet: attention over the union of two neighbouring tokens' key lists (16-row tiles; depends on how much the
lists overlap, not measured), the indexer on the tensor API, a multi-workgroup top-k, the same gate+up fusion for the
shared expert, and decode matvec bandwidth (MoE down projection runs at ~330 GB/s of ~560).
