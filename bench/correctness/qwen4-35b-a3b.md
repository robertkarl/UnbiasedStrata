# Qwen4-35B-A3B bring-up

The CUDA runner executes the Qwen4 target, its embedded MTP head and the optional RadixArk DFlash2 drafter. The UnbiasedStrata server reads vocabulary and chat-template metadata from the same GGUF. Qwen4's tokenizer tries a whole-piece vocabulary match before BPE. [Model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [llama.cpp tokenizer change](https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050)

On a 4090, initialize the llama.cpp submodule and run the following from the fork root. Set `MODEL` to shard one of the Unsloth UD-IQ4_XS GGUF, with shard two beside it. Set `DRAFT` to the RadixArk DFlash2 directory if using the external drafter.

```sh
make qwen4 CUDA_ARCHS=89
build-frontend/bin/unbiased-strata --engine strata-poly-qwen4 -m "$MODEL" --jinja --port 8080 -- \
    --max-context 18432 --kv q8_0 --lookup 0 --tail-skip 0 --defer-rank -1 --route-top 0 \
    --threads 8 --conversation-cache-mib 0
# For DFlash2 append --draft-model "$DRAFT" to the engine options above.
python3 frontend/tests/qwen4_chat.py http://127.0.0.1:8080
```

The CUDA runner has its own build directory because its graph and speculative-decoding interfaces depend on the newer PolyStrata kernels. The fork history preserves the authors and source commits of the Qwen4 and DFlash2 backports. Shared engine sources are pinned to [PolyStrata d7b01bbf](https://github.com/simplexai-labs/PolyStrata/tree/d7b01bbf337f03a2e5c20bdeffaea25ace897a28/engine).

| GGUF property | Flash-Next | Qwen4-35B-A3B |
| --- | ---: | ---: |
| Architecture | qwen4exp | qwen4exp |
| Trunk blocks | 48 | 40 |
| Hidden width / HC rank | 2,560 / 320 | 2,048 / 256 |
| Query heads / KV heads | 24 / 2 | 16 / 2 |
| GDN key / value heads | 16 / 48 | 16 / 32 |
| Routed experts / active / FFN width | 512 / 10 / 640 | 256 / 8 / 512 |
| Engram embedding width per head | 160 | 128 |

Both trunks use three recurrent blocks followed by one QSA block and four HC streams. In the measured Qwen4 GGUF, block 40 is an additional full-attention MTP block with its own indexer and HC head. The converter numbers the Engram layer as `blk.1`. Its 16 head ranges occupy a padded IQ4_NL table of 160,003,584 rows in shard 2. The first shard uses merged HC down/inject, GDN QKV/gate, and beta/alpha tensors. [llama.cpp graph and tensor loader](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/src/models/qwen4exp.cpp)

## Reference run

The oracle was llama.cpp b12973 (`59b716523`) on Apple Silicon. The two UD-IQ4_XS shards have SHA-256 identifiers `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` and `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` in shard order. [GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)

With `MODEL` pointing at shard 1, `strata-gguf "$MODEL" --layout` checked all 912 tensors. The reference tokenizer and Strata's Python tokenizer both gave IDs 104328, 108918 and 109160 for the separate words 俱乐部, 加拿大 and 新加坡.

Build `tools/qwen35/q36_llama_dump.cpp` against the oracle's matching headers and libraries. The host reader check can also run on a machine with only a C++20 compiler.

```sh
c++ -O2 -std=c++17 tools/qwen35/q36_llama_dump.cpp \
    -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" -L"$LLAMA_LIB" \
    -Wl,-rpath,"$LLAMA_LIB" -lllama -lggml -lggml-base -o qwen4-oracle
c++ -O2 -std=c++20 -pthread -Iinclude src/ngram/ple_reader_test.cpp \
    src/kernels/ngram.cpp src/ngram/ple_reader.cpp src/platform/direct_file.cpp -o ple-reader
export STRATA_DUMP_CTX=256 STRATA_DUMP_THREADS=6

./qwen4-oracle --model "$MODEL" --ngl 0 --tokens 760,6511,314,9338,369,248044,104328 \
    --force 198,108918 --dump-ple ple.f32
echo 760,6511,314,9338,369,248044,104328,198,108918 > ple.ids
./ple-reader --model "$MODEL" --rows 0 --tokens ple.ids --oracle ple.f32
```

This exercises missing history, the EOS boundary, batched prefill and two subsequent decode steps. All 18,432 floats from Strata's direct and memory-mapped reads matched llama.cpp's `ple_embd` bit for bit.

For the first end-to-end decoder comparison, the prompt `The capital of France is` tokenized to `760,6511,314,9338,369`. The CPU run chose `11751,13,561,6511`. Metal chose the same argmax at all four positions under teacher forcing. The mean full-vocabulary KL divergence from Metal to CPU was 0.0167891 nats over those positions.

```sh
./qwen4-oracle --model "$MODEL" --ngl 0 --tokens 760,6511,314,9338,369 \
    --n 4 --dump-full-logits cpu.full
./qwen4-oracle --model "$MODEL" --ngl 99 --tokens 760,6511,314,9338,369 \
    --force 11751,13,561 --dump-full-logits metal.full
python3 bench/correctness/score.py floor metal.full cpu.full
```

## CUDA regression against upstream main

An RTX 3090 Ti (24 GiB, CUDA 12.4, SM 86) ran upstream main `c0d3cd3b7` and the Qwen4 changes in `47613bafe` against the same checkpoints. The QFN input was the existing correctness suite's `short/p00` prompt and the first 40 token IDs of its llama.cpp `p00.answer.flash-next.ids` continuation. Each engine processed the 29-token prompt with `--prefill 32` and teacher-forced the continuation with `--spec-follow`. Both builds used the same expert profile, 5,000-slot cache budget, `--pcie-frac 1`, disabled adaptation and mmap PLE reads.

| Checkpoint and decode mode | Compared output | Result |
|---|---|---|
| QFN GSQ-RCO IQ3_XXS, no MTP | All 248,320 float32 logits at 40 output positions, 40 window hashes | Bit-identical |
| Same QFN, MTP with a four-token window | All 248,320 float32 logits at 40 output positions, 22 window hashes | Bit-identical, with 21 of 63 drafts accepted in each build |
| Qwen3.6-35B-A3B UD-IQ3_XXS MTP, `strata-poly` | 32 greedy output IDs and the 20 highest-probability entries printed at each step | Byte-identical |

The ordinary QFN executables wrote the full first-step logits and each verify window's residual hash and argmaxes. A test-only build of each revision also copied every emitted position's full logits from the verifier. Its first-step logits and window hashes matched its ordinary executable. The full-logit SHA-256 was `86ba6347f2f8359cd8765dfba254dfbc1e07ba7877b9be6138681a16189c225c` without MTP and `3e78edbeb6b93fe7ee93235fd6545d846f6d27220ae385a5aa0d820c854289f9` with MTP.

The QFN reader also ran directly from shard 2 using the legacy hash constants. Its mmap and direct gathers each matched upstream main on 9 × 2,560 float32 values. Whole-engine canonical-pack startup requires AVX512-VNNI and AVX512-VBMI, which the test host's Ryzen 7 1700 lacks.

The unmodified HIP engine compiled and linked for `gfx1100` with ROCm 7.2.4. The changed SYCL engine source compiled with oneAPI 2026.1.1. Its full build needed the same `-mbmi2 -mavx512vpopcntdq` flags on `iq_avx512.cpp` that the top-level build already supplies. No AMD or Intel GPU was available for inference.

On an Apple M3 Ultra, the unmodified full Metal build stopped in shared code inherited from main. A local diagnostic build with updated Metal compatibility declarations and kernel stubs completed a real QFN prefill and four decode steps using SSD streaming. The prompt IDs `760,6511,314,9338,369` produced `11751,11,864,369`. The diagnostic compatibility changes and the SYCL build flags are outside the Qwen4 feature branch.
