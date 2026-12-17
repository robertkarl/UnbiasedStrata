# NemoChonk measurements

The checkpoint is the [AtomicChat Nano Preview IQ2_S GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/e3cf896f7168b65f16151c622fb47fcee80fac7b/NemoChonk-Nano-95B-A7B-Preview-IQ2_S), 28,788,947,456 bytes. SHA-256 is `e7e61446d8c4819950355ad1edbdb040c9d1d54baf913d3bd15a564032bc43e0`. This quantization is smaller than the original MXFP4 checkpoint. Check the [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) before redistributing.

## Reproduce

Run from the project root. The server listens only on loopback and exits after each run. The benchmark uses one 8,192-token slot, the pinned v15 template, a short completion and arithmetic chat check, then three greedy requests with the same 327-token prompt, no prefix reuse and 64 generated tokens. It prints the server's prompt and decode rates separately and a digest of generated token IDs. `--long` adds a 2,421-token passkey retrieval test that exercises sparse attention.

```sh
make nemochonk CHONK_GPU=3090ti HOSTCXX=/usr/bin/g++-13
python3 bench/nemochonk/run.py --long "$MODEL" --fit on --fit-target 1536
CHONK_GDP=32 python3 bench/nemochonk/run.py "$MODEL" --fit on --fit-target 1536
```

### Metal

The Apple M3 Ultra (96 GiB) offloaded 41/41 layers. At a 1,536 MiB fit margin the median was **594.27 prompt tokens/s and 58.21 decode tokens/s**. All three runs produced the same token IDs. The long request retrieved the passkey.

### Recurrent kernel

`make test-nemochonk-gdp CHONK_GPU=3090ti HOSTCXX=/usr/bin/g++-13` builds the comparison on Linux with CUDA and GCC. The test evaluates a single expanded token (three updates, 24 heads, 128 × 64 active state). It compares all output and state elements, including padding, against a scalar CPU implementation. Each measurement times 20 replays of a 100-launch CUDA graph after warmup. Inputs are reused and cache-hot. These numbers measure the kernel in isolation.

| Implementation | Lanes per column | Threads per block | Median µs per token per layer |
|---|---:|---:|---:|
| Pinned ggml | 8 | 128 | 3.871 |
| GDP3 | 8 | 64 | 2.971 |
| GDP3 | 16 | 64 | 2.781 |
| GDP3 | 32 | 128 | 2.617 |

Medians of five runs on the 3090 Ti. Maximum absolute error was 4.48e-8 or less. The first implementation unrolled three updates for every column and lost to the baseline. Skipping padded queries and decay steps, assigning work only to the 64 live columns and clearing the corresponding padded outputs reduced work. Widening the reduction to 32 lanes reduced latency further. It changes the floating-point summation order. Use `CHONK_GDP=8` to retain the original lane grouping. Leave the variable unset for the pinned kernel.

The custom path checks the three padding operations, scalar gate, single sequence, F32 layout and absence of replay or snapshots. It leaves prefill and other shapes on the generic path. Set `CHONK_GDP_TRACE=1` to log the first custom dispatch. The isolated savings across 32 GDP layers amount to about 40 microseconds per decoded token at these timings. Host expert work and transfers can dominate generation.

### RTX 3090 Ti

The Linux VM had 31 GiB of RAM, 12 virtual CPUs on a Ryzen 7 1700, PCIe 3.0 ×16 and a 300 W GPU power limit. The build used CUDA 12.4, driver 550.163.01 and GCC 13. The verified GGUF was split at tensor boundaries across three filesystems and tmpfs. The four shards together represent the same model. Every run generated the same 64-token digest as Metal (`48d193ab8037`) on the fixed prompt and passed the Paris and arithmetic checks. These tests do not establish general output equivalence. In particular, the 32-lane variant changed the wording after “Paris” in one warmup.

| Configuration | GDP | Runs | Prompt tok/s | Decode tok/s | Free MiB at exit |
|---|---|---:|---:|---:|---:|
| Fit, 1536 MiB | ggml | 3 | 743.86 | 48.11 | 1755 |
| Fit, 1536 MiB | 32 | 3 | 718.83 | 45.37 | 1739 |
| Fit, 512 MiB | ggml | 3 | 821.26 | 49.13 | 425 |
| Fit, 512 MiB, batch 512, microbatch 128 | 8 | 3 | 541.27 | 47.88 | 605 |
| Fit, 512 MiB, 6 decode threads | ggml | 3 | 782.88 | 47.72 | 425 |
| Fixed placement | ggml | 5 | 676.52 | 50.81 | 191 |
| Fixed placement | 8 | 5 | 701.90 | 51.13 | 159 |
| Fixed placement | 32 | 5 | 702.80 | 51.27 | 191 |
| 3090 Ti preset | ggml | 5 | 798.29 | 51.17 | 911 |
| 3090 Ti preset | 8 | 5 | 786.85 | 51.32 | 903 |
| 3090 Ti preset | 16 | 5 | 752.27 | 50.33 | 911 |
| 3090 Ti preset | 32 | 5 | 745.13 | 48.48 | 903 |

Fixed placement used `--fit off -ngl all --n-cpu-moe 9 -t 10 -tb 12`. It left very little room for other processes. The **3090 Ti preset** uses `--fit on --fit-target 768 -t 10 -tb 12 -ub 384`. It placed 22,219 MiB of model weights on the GPU and 5,217 MiB on the host. The automatic fitter can change that split when available memory changes. The 8- and 32-lane variants both passed the long retrieval test under this preset.

The preset retained the original ggml kernel by default. The 8-lane result differed by less than 1% from it, well within run-to-run variation. The 32-lane kernel won the isolated test but did not consistently speed up generation. The larger change came from adjusting placement, thread count and microbatch size together. This is a single-machine measurement with one quantization and prompt.

```sh
make run-nemochonk CHONK_GPU=3090ti MODEL="$MODEL"
python3 bench/nemochonk/run.py --repeat 5 "$MODEL" --fit on --fit-target 768 -t 10 -tb 12 -ub 384
```

### RTX A6000 and RTX 4090

We ran the same SM 86 server binary on a second Linux VM, exposing one GPU at a time with CUDA device order set to PCI bus ID. Both runs used the default ggml kernel, automatic threads and a 1,536 MiB fit margin. Each passed the arithmetic and long retrieval checks. All six generated sequences matched the digest above.

| GPU | GPU model buffer (MiB) | Median prompt tok/s | Median decode tok/s | Decode range (3 runs) |
|---|---:|---:|---:|---:|
| RTX A6000 | 27,107 | 1,305.69 | 99.17 | 98.93–99.73 |
| RTX 4090 | 20,878 | 703.97 | 41.16 | 27.98–44.38 |

Both logs reported 41/41 layers offloaded. The 4090 still used host memory for expert tensors. Its wide timing range and the different host and placement settings limit comparisons with the tuned 3090 Ti. The 4090 run verifies Ada execution with the portable build. We did not measure a native SM 89 build or test Blackwell hardware.
