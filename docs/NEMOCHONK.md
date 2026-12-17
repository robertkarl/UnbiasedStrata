# NemoChonk Nano 95B A7B Preview

## Experimental server

Run from the repository root with a local GGUF. The optional target builds the regular launcher and a separate server beside it. The server comes from [eauchs/llama.cpp at ea376968](https://github.com/eauchs/llama.cpp/tree/ea376968dc58bfe2b75dfb53be22d14506896392) ([PR 35025](https://github.com/ggml-org/llama.cpp/pull/35025), based on [PR 35028](https://github.com/ggml-org/llama.cpp/pull/35028)). Its MIT license is in `third_party/nemochonk/LICENSE`.

```sh
git submodule update --init third_party/llama.cpp third_party/nemochonk
make run-nemochonk CHONK_GPU=4090 MODEL=/path/to/nano.gguf
```

The launcher replaces itself with the pinned server before loading a vocabulary. That server handles tokenization, inference, sampling, HTTP and streaming. Pass llama-server options directly. Omit the usual Strata `--` separator and second model path. The server has its own HTTP surface and cache policies. Poly expert residency, scheduling and protocol extensions do not apply. The run target uses the pinned v15 chat template and one 8,192-token slot on loopback port 8080. Override these defaults with `CHONK_CTX` and `CHONK_PORT`.

### GPU targets

| CHONK_GPU | Hardware | Build target |
|---|---|---|
| `3090ti`, `a6000` | RTX 3090 Ti, RTX A6000 (Ampere) | SM 86 |
| `4090`, `ada` | RTX 4090, RTX 6000 Ada | SM 89 |
| `ampere-ada` | One binary for either generation | SM 86 and 89 |
| `blackwell` | RTX 50 series, RTX PRO 6000 Blackwell | SM 120, CUDA 12.8 or newer |
| `metal` | Apple Silicon | Metal |
| `cpu` | CPU only | No CUDA or Metal |
| `auto` | Default | CUDA when nvcc is present, Metal on Darwin |

These targets follow [NVIDIA's compute capability table](https://developer.nvidia.com/cuda/gpus). The Blackwell preset is for RTX cards. B200 and GB10 have different targets. Use `make check-nemochonk CHONK_GPU=4090` to check the compiler, or `make nemochonk CHONK_GPU=ampere-ada` to build without launching. On a multi-GPU machine, set `CUDA_VISIBLE_DEVICES` to the desired GPU UUID from `nvidia-smi -L` before launching. To choose the host compiler on Linux, use e.g. `HOSTCXX=/usr/bin/g++-13`.

By default the run target leaves layer placement to the pinned server's `--fit on` with a target of 1,536 MiB of headroom, adjustable with `CHONK_MARGIN`. The `3090ti` preset uses a 768 MiB target, 10 decode threads, 12 prompt threads and a microbatch of 384 based on the [12-vCPU benchmark](../bench/nemochonk/README.md). Set `CHONK_THREADS=` to restore the server's thread and batch defaults. The custom CUDA kernel is opt-in via `CHONK_GDP=8`, `16` or `32`. The fitter estimates available device memory, can place experts on the CPU and may reduce GPU layers. Actual host and device memory depend on the quantization, context size and other workloads. A 24 GiB card needs host memory for the tested IQ2_S file. A 48 GiB A6000 has room for that file, but the original MXFP4 weights can still require offloading.

For a dedicated RTX 3090 Ti with the tested **IQ2_S** quantization, use the [expert cache preset](../bench/nemochonk/README.md#expert-cache-on-the-3090-ti) for decode-heavy work.

```sh
make run-nemochonk CHONK_GPU=3090ti CHONK_PLACEMENT=cache MODEL="$MODEL"
```

This disables automatic fitting and ignores `CHONK_MARGIN`. It puts the first 13 layers' routed experts on the host and uses 2 GiB of GPU memory to cache their weights. The GPU runs all selected experts, uploading weights on misses. It left about 811 MiB free on the test card. Use the default `CHONK_PLACEMENT=fit` for a shared card, other quantizations or long prefill workloads.

### Weights

Use GGUF architecture `nemochonk` with `tekken-num3` and the v15 template. To convert the official local source directory in a Python environment with the fork's converter requirements and a v15-capable `mistral-common[image,audio]` installed, use the pinned converter. This example omits the draft head.

```sh
python3 third_party/nemochonk/convert_hf_to_gguf.py /path/to/checkpoint \
    --mistral-format --no-mtp --outtype bf16 --outfile nano.gguf
```

Run `make test-nemochonk` with NumPy and the Python dependencies of the fork's gguf-py installed. Set `CHONK_TEST_NGL=99` to request GPU offload. The test builds a two-block synthetic GGUF locally, runs the real decoder with MXFP4 experts, checks digit grouping and the default reasoning template, and sends completions on both sides of a reduced sparse selection window. It checks integration only. See [hardware measurements](../bench/nemochonk/README.md) for the full IQ2_S model. Original checkpoint conversion, reference-logit parity, vision, MTP and million-token context remain unverified.

## Future native strata-poly port

The estimates below apply only to a native implementation of the model inside Poly. The experimental server above is independent of that work.

## Evidence and memory budget

Reviewed the [model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [parameters](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/params.json), [tensor index](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/consolidated.safetensors.index.json) and [tokenizer](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/9cd610c3f4de49ebdaed5ca745acee74757713d6/tekken.json). The four shards contain 60,861 indexed tensors totaling 63,283,851,710 bytes (58.94 GiB), including vision and multi-token prediction (MTP). The 6.7B active parameter count describes compute per token. It cannot be used to size resident weights.

* The [pattern parser](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/common/layer_pattern.py) groups 72 sublayers into 40 blocks. There are 32 Gated DeltaProduct (GDP) mixers and 8 sparse attention mixers. Of those 40 blocks, 28 have MoE, 4 have dense FFNs and 8 have no FFN. Preserve the source indices. For instance, layer 5 owns the shortcut experts associated with the following E symbol.
* Routed weights alone cost **44.625 GiB** assuming 28 × 512 × 2 × 768 × 4096 values at 17 bytes per 32 values in GGML MXFP4. A 24 GB card must offload. With zero cache hits, streaming all selected weights costs about 893 MiB per generated token (10/512 of that pool). Benchmark CPU computation against transfer before tuning cache policy.
* The pinned backend pads the state to 128 × 128 (48 MiB per sequence). Unpadded FP32 recurrent matrices would cost 24 MiB per sequence (32 × 24 × 128 × 64 floats) plus convolution history. Eight FP16 MQA caches with one 256-wide K and V per layer cost 8 KiB/token, or 256 MiB at 32,768 tokens and 8 GiB at 1,048,576. Index keys, scales, scratch, snapshots and allocator overhead are additional. Top-k bounds attention work after selection, while the indexer still needs history.
* Measure the converted file and peak allocation before committing to a device floor. Budget roughly 120 GiB of disk for source and converted weights together, plus temporary space. Keep the [model license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) with any distribution plan. No weights need to ship in this repo.

## Implementation and acceptance gates

Estimates are engineer-weeks for one developer familiar with CUDA and this codebase, with access to the checkpoint and reference hardware. They include tests. Re-estimate after the first gate.

| Work | Estimate | Exit condition |
|---|---:|---|
| Reference and format spike | 0.5–1 | Reproduce prompt IDs and reference logits. Compare a real routed expert and a three-update GDP step with independent CPU calculations. |
| Offline conversion and frontend | 1–2 | Load a validated text GGUF, match exact chat token IDs, decode special tokens and stop correctly. |
| Block execution and state | 2–3 | Match intermediate streams, recurrent state and short causal attention across token and chunk boundaries. |
| Latent experts and end-to-end integration | 1.5–3 | Match routing and logits on real prompts. Serve single-sequence text through the existing API. |
| Host experts and partial residency | 1–2 | Run on a 24 GB card with sufficient RAM. Compare all-resident, partial and forced-miss paths. |
| Sparse selection and longer context | 1–3 | Match reference selection and logits across the 2,048 boundary and at 32K. Verify cache restore. |

**Total** about 5–9 weeks for short-context text and 7–14 weeks through the 24 GB and 32K gates. These are planning ranges. They exclude throughput targets, vision, MTP, multi-GPU, parallel slots, tool calling, selectable effort, non-CUDA backends and million-token qualification.

### 1. Establish the oracle and file contract

Pin the [reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia) and record its precision settings. Capture token IDs, block reads and writes, recurrent state, selected experts, weights and top logits for fixed inputs. Use teacher forcing to locate the first divergence. Set error budgets per operation from measurements against the reference and an FP32 baseline. Require exact IDs on tokenizer fixtures and exact routing on non-tied fixtures. Record near ties separately.

Add a streaming converter under `tools/`. Validate shard headers, shapes and scales before writing. Preserve two packed matrices per expert, verify nibble order and exponent interpretation against unpacked samples, and test both 768 and 4096 input widths in `src/poly/mxfp4_test.cu`. Reconstruct non-expert weights using the reference loader's BF16 and qscale rules. Start with BF16 or FP16 where supported and measure drift from MXFP8 activation rounding. Add explicit emulation if required. Skip vision and MTP by validated name groups and fail on unaccounted tensors.

Use a versioned architecture identifier and explicit block map. Check upstream GGUF support again before fixing names. Register dispatch in `src/poly/engine.cpp`, wire sources in CMake and test the vocabulary-only load in `frontend/strata_context.cpp`. The checked-out llama.cpp revision f456bd43a has a Tekken pre-tokenizer that splits single digits. This checkpoint's v15 config groups digits from the right. Give it a distinct pre-tokenizer or a frontend adapter. Test long numbers, Unicode, whitespace, reserved IDs, system messages, multi-turn reasoning delimiters and EOS against Mistral's tokenizer. Keep the existing `frontend/engine.hpp` child protocol.

### 2. Implement the decoder

Add `src/poly/nemochonk.{hpp,cpp}` and CUDA kernels. Use the Engine hooks for three residual streams, learned reads, retention and writes, final readout, and state allocation. Preserve the normalized pre-mixer shortcut for routing independently of the post-mixer shared FFN input. Check every block type against [model.py](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/model.py).

* GDP needs width-4 causal convolution, 24 heads, rectangular 128 × 64 state, decay, gate and output normalization. Follow [gdp.py](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/gdp.py) for three sequential updates per token. Apply decay once and read only after the third update. Test a scalar implementation before adapting existing delta kernels.
* Use causal multi-query attention with 16 query heads, one KV head, width 256 and no RoPE. Through 2,048 visible tokens all causal positions fit the selection budget. Verify this shortcut against the reference including cache precision. Reject requests exceeding the combined limit until the four-head, 128-wide indexer and sparse gather work. Test lengths 2,047, 2,048 and 2,049, including chunks that straddle the limit.
* Implement [routing](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/moe.py) by ranking sigmoid scores plus bias, normalizing the ten selected unbiased sigmoid values and scaling by 3.16. Project to 768, apply latent RMSNorm, evaluate two-matrix clamped squared-ReLU experts, project the sum back to 3072 and combine with the shared branch. Verify clamp placement and scaling independently.

### 3. Protect shared paths

Poly already permits ten selections and has MXFP4 matrix kernels. Its Layer storage, slot sizing, uploads and CPU workers assume gate, up and down matrices and usually model-width inputs. Introduce explicit expert layout and input/output dimensions in `src/poly/engine.hpp`. Audit `engine.cpp`, `cpu_experts.cpp`, `kernels.cu` and `mmq.cu` for those assumptions, including prefill, eviction and staged copies. Start with a simple resident path. Avoid allocating a dummy third matrix. Keep existing models on their current layout and run routing, expert parity and frontend regression tests.

Compare full prefill, chunked prefill and token-by-token decoding. Until restore is verified, disable prefix reuse for this model and reset state on cancellation. Test resumed generation against cold replay with recurrent matrices, convolution history, KV and indexer rows restored together. Run `make test` plus real GPU streaming, stop, cancellation and second-request tests. Report prompt and decode rates separately with GPU, RAM, VRAM, cache hit rate and context length. The fake engine alone cannot validate inference.
