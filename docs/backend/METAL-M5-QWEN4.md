# Metal M5 Max work for Qwen4-35B-A3B (branch `m5-q8-tensor`)

Fork of llama.cpp, not upstream. Prefill and decode work for Qwen4-35B-A3B Q8_0 (`qwen4exp`: 30 DeltaNet layers + 10 sparse
QSA attention layers with a lightning indexer and top-k pool selection) on an M5 Max (40-core GPU, 64 GB).

| tag | what | numerics |
|---|---|---|
| `m5-freeze-1` | INT8 (W8A8) prefill matmuls, dense FA heuristic for prefill, fused MoE gate+up+SwiGLU, profiling helpers | INT8 changes logits (KLD ~0.015 at 512 ctx) |
| `m5-freeze-2` | coalesced sparse-FA index kernel (decode at long context) | bit-identical |
| `m5-freeze-3` | GET_ROWS -> LIGHTNING_INDEXER fusion, aggregated TOP_K histogram atomics | bit-identical |
| `m5-freeze-4` | sparse FA mma kernel for prefill (8 GQA heads per threadgroup), lightning indexer v2 | FA changes summation order (same accuracy vs a dense reference); indexer v2 bit-identical |

What each change does and why: [METAL-M5-QWEN4-IMPROVEMENTS.md](METAL-M5-QWEN4-IMPROVEMENTS.md).

## Build

```sh
cmake -B build-m5 -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_CURL=OFF   # Metal library embedded (default)
cmake --build build-m5 -j 16 --target llama-server        # or no --target for everything (tests, bench, ...)
```

The binaries load their dylibs through an rpath pointing at the build directory. Running a copy from another directory
(a "frozen" deployment copied from an experiment build) needs the rpath rewritten and the files re-signed:

```sh
cp -R build-exp/bin build-m5/bin
for f in build-m5/bin/*; do
  file "$f" | grep -q Mach-O || continue
  install_name_tool -rpath "$PWD/build-exp/bin" "$PWD/build-m5/bin" "$f" 2>/dev/null || true
  codesign -f -s - "$f"
done
DYLD_PRINT_LIBRARIES=1 build-m5/bin/llama-server --version 2>&1 | grep -E "libggml|libllama"   # all must be in build-m5/bin
```

Record the commit of every deployed build (e.g. `git rev-parse --short HEAD > build-m5/FROZEN-commit.txt`) and tag it.

## Run

The one flag a deployment must set: **`GGML_METAL_W8A8=1`** (INT8 prefill matmuls are off by default in the code).
Everything else below is on by default.

```sh
GGML_METAL_W8A8=1 build-m5/bin/llama-server \
  -m Qwen4-35B-A3B-Q8_0-00001-of-0000N.gguf \
  --ple Qwen4-35B-A3B-engram-BF16.gguf_file -ot per_layer_token_embd=CPU \   # n-gram table stays on SSD
  --lazy-mode on --load-mode mmap -ngl 999 -fa on -ctk q8_0 -ctv q8_0 \
  -c 262144 -np 1 --fit off --cache-ram 2048 -ub 1024 \
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --spec-type draft-mtp --spec-draft-n-max 2 [-md mtp-....gguf] \               # -md only if MTP ships separately
  --host 127.0.0.1 --port 8082
```

- `--spec-type draft-mtp --spec-draft-n-max 2`: MTP speculative decoding, 2 tokens ahead. Generation t/s (acceptance)
  by draft length: off 81.2 | 1: 95.7 (77%) | **2: 97.2 (60%)** | 3: 87.7 (44%) | 4: 75.0 (34%) | 5: 64.1 (25%).
  By prompt at 2: math 111, code 102, reasoning 93, prose 84. Turn off (`MTP=0` in the launcher) for long fiction.
- `-ub 1024`: prompt t/s at depth 0 / 32k / 128k: ub512 2110 / 1725 / 1569, **ub1024 2286 / 1808 / 1630**,
  ub2048 2208 / 1729 / 1542 (stock build, q8_0 KV).
- `-ctk q8_0 -ctv q8_0`: ~3 GB less than f16 at 256k, same speed, 96/96 on a needle test at 64k-256k (f8 is refused for
  `qwen4exp`).
- `--cache-ram 2048`: the default 8 GiB prompt cache grows per conversation and looks like a leak.
- `-fa on` is required (the sparse paths are flash-attention paths).
- After each reboot: `sudo sysctl iogpu.wired_limit_mb=56320` (the Q8_0 body has to be wired on the GPU).
- Keep big files out of the page cache while serving: the weights are mmap'd, and evicting them shows up as a uniformly
  slower GPU (~20%).

## Environment flags

Read once per process (static). Unset = the default in the table.

### Features and kill switches

| flag | default | effect |
|---|---|---|
| `GGML_METAL_W8A8` | off | `1`: INT8 activations x Q8_0 weights for prefill matmuls (dense and MoE) |
| `GGML_METAL_FA_SPARSE_MMA` | `1` | `0`: disable the sparse FA mma kernel (`m5-freeze-4`), use the vec kernel for sparse batches |
| `GGML_METAL_FA_SPARSE_RATIO_MMA` | `0.3` | batches the mma kernel can run use the dense FA kernel when `n_kv_max >= ratio * n_kv` |
| `GGML_METAL_FA_SPARSE_RATIO` | `0.1` | same threshold for the vec sparse path (other shapes) |
| `GGML_METAL_LI_V2` | `1` | `0`: lightning indexer v1 for all batch sizes (v2 is used for >= 8 tokens; identical scores) |
| `GGML_METAL_GATE_UP_DISABLE` | unset | set: disable the fused MoE gate+up+SwiGLU |
| `GGML_METAL_GET_ROWS_INDEXER_DISABLE` | unset | set: keep the key gather and the lightning indexer as separate ops |
| `GGML_METAL_FUSION_DISABLE` | unset | (upstream) set: disable all Metal op fusion |

To roll back the riskiest change (the sparse FA mma kernel) without rebuilding: `GGML_METAL_FA_SPARSE_MMA=0`.

### Tuning overrides (experiments only)

| flag | format | effect |
|---|---|---|
| `GGML_METAL_MM_I8` | `nr0,nr1,ks,min_n` | force the dense INT8 matmul tile (default: 32 x 128 for >= 256 tokens and >= 1024 rows, else 32 x 64; fp16 below 32 tokens) |
| `GGML_METAL_MMID_I8` | `nr0,nr1,sub` | MoE INT8 matmul tile (default `128,32,16` with W8A8) |
| `GGML_METAL_SMMA_C` / `GGML_METAL_SMMA_NSG` | `32`/`16`, `4`/`8` | sparse FA mma: KV rows per step / simdgroups (defaults 32 / 4 measured best) |

### Diagnostics

| flag | effect |
|---|---|
| `GGML_METAL_GPUTIME=1` | print GPU ms per graph (graphs with > 1000 nodes) at exit |
| `GGML_METAL_PROF=1` | per-fusion-group GPU profile at exit (one command buffer per group: ~2.5 us overhead each, slow) |
| `GGML_METAL_PROF_N=N` | number of profile lines (default 60) |
| `GGML_METAL_PROF_SKIP=N` | do not count the first N big graphs (e.g. llama-bench `-d D -ub U`: N = D/U with `--no-warmup`) |
| `GGML_METAL_FA_DEBUG=1` | print the dense/sparse decision and shapes of every FA op |
| `GGML_METAL_FUSION_DEBUG=1` | (upstream) fusion statistics at exit |

## Verify a build

```sh
build/bin/test-backend-ops -o FLASH_ATTN_EXT    -b MTL0 -p "hsk="   # 5503 cases
build/bin/test-backend-ops -o LIGHTNING_INDEXER -b MTL0
build/bin/test-backend-ops -o GET_ROWS_INDEXER  -b MTL0
build/bin/test-backend-ops -o TOP_K             -b MTL0
build/bin/test-backend-ops -o TOP_K_MASK        -b MTL0
```

Known failure, upstream (also fails at the base commit 72a780e, and not used by qwen4exp): running all of
`-o FLASH_ATTN_EXT` aborts on `GGML_ASSERT(!has_rows || ne11_attn % OP_FLASH_ATTN_EXT_NCPSG == 0)` in a K/V-rows test;
hence the `-p "hsk="` filter.

- Bit-identical changes: greedy generation must not change, e.g. `llama-completion -f <~30k-token text> -n 200 --temp 0
  --top-k 1 -c 40000 -ub 1024 ...` before/after, then `cmp`.
- Numerics-changing changes: `llama-perplexity --kl-divergence-base` / `--kl-divergence` at the context where the change
  runs (e.g. `-c 32768 --chunks 2`). At long context the KLD is dominated by top-k selection flips (two exact FA kernels
  differ by ~0.06), so compare against an all-dense reference (`GGML_METAL_FA_SPARSE_RATIO=0
  GGML_METAL_FA_SPARSE_RATIO_MMA=0`) and against the previous kernel, not against a short-context number. The logits files
  are large (~8 GB per 16k scored tokens): delete them afterwards.

## Reference numbers (M5 Max, `m5-freeze-4`, W8A8 on, q8_0 KV, ub 1024)

| | before `m5-freeze-4` | `m5-freeze-4` |
|---|---|---|
| prefill pp2048 wall t/s, depth 0 / 8k / 32k / 128k | 3368 / 2756 / 2178 / 1735 | 3368 / 3047 / 2857 / 2294 |
| live server prefill t/s, 32k doc / 240k doc | 1940 / 1513 (stock: 1626 / 1408) | 2308 / 2066 |
| decode t/s without MTP, 128k | 73.1 | 73.5 |

Upstream (`72a780e`, `build/`) vs this branch after `m5-freeze-4` plus the decode fix below, GPU-bound t/s from summed
GPU time per graph (`GGML_METAL_GPUTIME=1`), mean of two alternating rounds (2026-12-17):

| | upstream | this branch |
|---|---|---|
| pp2048, depth 0 / 32k / 128k | 2520 / 1922 / 1701 | 3413 / 2917 / 2612 |
| tg128, depth 0 / 128k | 86.1 / 71.7 | 85.0 / 78.1 |
| live server prefill t/s, 32k doc / 97k / 3k turn at 128k / 240k doc | 1632 / 1512 / 1346 / 1410 | 2151 / 2019 / 1931 / 1918 |
