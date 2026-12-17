# llama.cpp, M5 Max fork for Qwen4-35B-A3B

This is a fork of [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (based on commit `72a780e`) with Metal
backend changes for Apple M5-class GPUs, tuned on **Qwen4-35B-A3B in Q8_0**. It is not affiliated with the upstream
project. The upstream README follows below, unchanged.

## Summary

On an M5 Max (40-core GPU, 64 GB), this fork processes prompts **1.35x faster at short context and ~1.5x faster at
32k-128k context** than upstream llama.cpp, and generates **9% faster at 128k context**. Short-context generation is
within 1.5% of upstream. On a live `llama-server` with speculative decoding, a 240k-token document is read in 130 s
instead of 176 s. On top of that, the server settings below (speculative decoding with the model's MTP head, 2 tokens
ahead; prompt batch 1024) give 1.20x generation and +4-8% prompt processing on upstream and on this fork alike.

| Qwen4-35B-A3B Q8_0, M5 Max | upstream | this fork | speedup |
|---|---|---|---|
| prompt processing, short context | 2520 t/s | 3413 t/s | **1.35x** |
| prompt processing at 32k context | 1922 t/s | 2917 t/s | **1.52x** |
| prompt processing at 128k context | 1701 t/s | 2612 t/s | **1.54x** |
| generation, short context | 86.1 t/s | 85.0 t/s | 0.99x |
| generation at 128k context | 71.7 t/s | 78.1 t/s | **1.09x** |

GPU-bound throughput from `llama-bench` (pp2048 / tg128, ub 1024, q8_0 KV cache, flash attention), measured as summed GPU
time per graph (mean of two alternating upstream/fork rounds, each the median of 3 repetitions). Wall-clock numbers on
this model swing by up to +-7% between runs because a 41 GB n-gram embedding table is read from SSD; they show the same
picture (prompt processing +19% to +41% depending on depth and run, generation within 2% at short context and +8% at
128k).

Live `llama-server` (256k context, MTP speculative decoding with 2 draft tokens), two alternating runs each:

| prompt | upstream | this fork | speedup |
|---|---|---|---|
| 32k-token document | 1632 t/s | 2151 t/s | 1.32x |
| 97k tokens on top of a cached 31k | 1512 t/s | 2019 t/s | 1.34x |
| 3k-token turn in a 128k conversation | 1346 t/s | 1931 t/s | 1.43x |
| 240k-token document | 1410 t/s (176 s) | 1918 t/s (130 s) | 1.36x |

### What changed

1. **INT8 prompt matmuls (W8A8, opt-in):** Q8_0 weights x int8 activations on the M5's int8 matrix units.
2. **Fused MoE gate + up + SwiGLU** in one expert matmul.
3. **Dense flash attention for short-context prompts**, where the sparse path's key lists cover almost everything.
4. **Sparse attention for long prompts:** one threadgroup per token and KV head gathers each selected key once for all
   8 query heads and uses the matrix units (~3.3x faster attention at 32k-128k).
5. **Batched lightning indexer:** 2 tokens x 4 heads per matrix tile instead of 4 heads plus 4 rows of padding (2x).
6. **Long-context decode:** coalesced key-list construction, the indexer reads the selected keys in place, cheaper top-k.

Details, measurements and numerics for each: [docs/backend/METAL-M5-QWEN4-IMPROVEMENTS.md](docs/backend/METAL-M5-QWEN4-IMPROVEMENTS.md).
Build, deploy and all environment flags: [docs/backend/METAL-M5-QWEN4.md](docs/backend/METAL-M5-QWEN4.md).

### Running the server

Build as usual (`cmake -B build && cmake --build build -j`). The fork's kernels are on by default except the INT8
matmuls, which need **`GGML_METAL_W8A8=1`**. The rest of the gain on this model comes from `llama-server` settings,
which work on upstream llama.cpp too (the upstream column in the tables above used the same settings):

```sh
GGML_METAL_W8A8=1 build/bin/llama-server \
  -m Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --ple Qwen4-35B-A3B-engram-BF16.gguf_file -ot per_layer_token_embd=CPU --lazy-mode on --load-mode mmap \
  -ngl 999 -fa on -ctk q8_0 -ctv q8_0 \
  -c 262144 -np 1 --fit off --cache-ram 2048 -ub 1024 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 127.0.0.1 --port 8082
```

| setting | why (measured on the M5 Max) |
|---|---|
| `--spec-type draft-mtp --spec-draft-n-max 2` | Multi-token prediction with the model's own MTP head, guessing 2 tokens ahead: **1.20x generation** (81 -> 97 t/s, 60% of guesses accepted). 1 guess: 1.18x, 3: 1.08x, 4 or more is slower than no MTP. Creative prose gains least (guesses are accepted less often); turn it off for long fiction. If a quant ships the MTP layer separately, add `-md mtp-....gguf`. |
| `-ub 1024` | Prompt batch size: +4% to +8% prompt processing vs the default 512; 2048 is no faster with a q8_0 KV cache. |
| `-ctk q8_0 -ctv q8_0` | 8-bit KV cache: ~3 GB less memory at 256k context than f16, same speed, no loss on a long-context retrieval test (f8 KV is not supported for this architecture). |
| `-fa on` | Required: the sparse-attention paths are flash-attention kernels. |
| `--ple ... -ot per_layer_token_embd=CPU --lazy-mode on --load-mode mmap` | The 41 GB BF16 n-gram embedding table stays on SSD and only the rows used are read; the Q8_0 body (~36 GB) fits on the GPU of a 64 GB machine. Needs `sudo sysctl iogpu.wired_limit_mb=56320` after each reboot. |
| `--cache-ram 2048` | Caps the prompt cache kept in RAM between conversations (default 8 GiB, which looks like a memory leak as it fills). |
| `-np 1 -c 262144 --fit off` | One user, full 256k context, no automatic context shrinking. |
| sampling flags | The model's recommended sampling (thinking mode). |

Keep other large files out of the page cache while serving: the weights are memory-mapped, and evicting them makes the
GPU look ~20% slower.

### Numerics

INT8 (opt-in) changes the logits by about as much as llama.cpp's CPU and Metal backends differ from each other (KL
divergence 0.015). The long-prompt attention kernel adds in a different order than upstream's; it is as accurate as the
existing kernels when all are compared against a dense reference. The other changes give byte-identical output.

### Scope

Tested only on an M5 Max with Qwen4-35B-A3B (`qwen4exp`). The kernels are generic (other quantization types, head sizes
128/256, an 8:1 query-to-KV head ratio for the sparse attention kernel) and fall back to upstream's code otherwise, but
other models and other Apple GPUs were not measured.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
