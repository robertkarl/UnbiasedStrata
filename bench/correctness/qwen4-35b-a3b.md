# Qwen4-35B-A3B bring-up

Strata reads the two-shard Unsloth UD-IQ4_XS checkpoint and computes its per-layer n-gram embeddings (Engram). Native transformer execution still requires the 2,048-wide hyper-connection, GDN, attention and MoE paths. The Python tokenizer supports the GGUF's `qwen4` pre-tokenizer. The server's pinned llama.cpp still needs its vocabulary backport. [Model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [llama.cpp Qwen4 change](https://github.com/ggml-org/llama.cpp/commit/74e7f44650e264c311e777cd894e24f9847dc050)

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
