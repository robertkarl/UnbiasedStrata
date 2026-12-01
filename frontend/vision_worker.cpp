// strata-vision-worker: the image encoder on the GPU, in a process of its own (--mmproj-swap).
//
// The front end's own encoder (mtmd, in its process) is the CPU one: the engine's ggml is built without CUDA. This
// worker is the same encoder linked against a CUDA build of llama.cpp. The front end starts it when a picture
// arrives, after the engine has given back part of its expert cache (CACHE <MiB>), and stops it when no picture
// has come for a while; its exit returns all of its VRAM, the CUDA context included, and the cache grows back.
//
// Build (not part of the CMake build: it needs a llama.cpp build with GGML_CUDA=ON and shared libraries):
//   L=/path/to/llama.cpp
//   g++ -O2 -std=c++17 frontend/vision_worker.cpp -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//       -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o strata-vision-worker
//
// Protocol, lines on stdin and stdout:
//   start    -> READY <row width>            (or FATAL <why>, then exit)
//   ENC <picture file> <rows file>
//            -> OK <rows> <ms>               the rows file holds rows x width float32
//            -> ERR <why>
//   QUIT     -> exit
// The picture file is the request's image as sent (PNG, JPEG ...). Stdout carries the protocol only; logs go to stderr.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static void say(const std::string & s) {
    std::fputs((s + "\n").c_str(), stdout);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    std::string mmproj, model_path;
    int max_tokens = 0, min_tokens = 0, threads = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model_path = next();
        else if (a == "--image-max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--image-min-tokens") min_tokens = std::atoi(next().c_str());
        else if (a == "--threads") threads = std::atoi(next().c_str());
    }
    if (mmproj.empty() || model_path.empty()) {
        say("FATAL usage: strata-vision-worker --mmproj FILE --model VOCAB.gguf [--image-max-tokens N]");
        return 2;
    }
    // stdout is the protocol's: llama.cpp's and mtmd's logs to stderr
    auto to_stderr = [](ggml_log_level, const char * text, void *) { std::fputs(text, stderr); };
    llama_log_set(to_stderr, nullptr);
    mtmd_helper_log_set(to_stderr, nullptr);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true; // the marker's text tokens only; the rows come from the projector
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (model == nullptr) {
        say("FATAL cannot read the vocabulary of " + model_path);
        return 1;
    }
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu       = true;
    cp.print_timings = false;
    cp.warmup        = true; // the work buffers now: the first picture's VRAM is known before it is encoded
    cp.n_threads     = threads;
    if (max_tokens > 0) cp.image_max_tokens = max_tokens;
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;
    mtmd_context * ctx = mtmd_init_from_file(mmproj.c_str(), model, cp);
    if (ctx == nullptr || !mtmd_support_vision(ctx)) {
        say("FATAL cannot load the vision encoder " + mmproj);
        return 1;
    }
    int width = 0;
    {
        gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
        gguf_context * gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) width = (int) gguf_get_val_u32(gg, k);
        if (gg) gguf_free(gg);
    }
    if (width <= 0) {
        say("FATAL the projector file has no clip.vision.projection_dim");
        return 1;
    }
    say("READY " + std::to_string(width));

    const std::string marker = mtmd_default_marker();
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd, src, dst;
        in >> cmd >> src >> dst;
        if (cmd == "QUIT") break;
        if (cmd != "ENC" || src.empty() || dst.empty()) {
            say("ERR unknown command");
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(ctx, src.c_str(), false, opt);
        if (bw.bitmap == nullptr) {
            say("ERR cannot read the picture");
            continue;
        }
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        mtmd_input_text text = { marker.data(), marker.size(), /* add_special */ false, /* parse_special */ true };
        const mtmd_bitmap * bitmaps[1] = { bw.bitmap };
        std::string err;
        const mtmd_input_chunk * img = nullptr;
        if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
            err = "cannot prepare the picture";
        } else {
            for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
                const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    if (img != nullptr) err = "the picture became several chunks (a tiled encoder)";
                    img = ch;
                }
            }
            if (img == nullptr && err.empty()) err = "no picture chunk";
        }
        size_t n_tok = 0;
        if (err.empty()) {
            n_tok = mtmd_input_chunk_get_n_tokens(img);
            if (mtmd_encode_chunk(ctx, img) != 0) err = "the vision encoder failed";
        }
        if (err.empty()) {
            const float * embd = mtmd_get_output_embd(ctx);
            std::ofstream out(dst, std::ios::binary | std::ios::trunc);
            if (embd == nullptr || n_tok == 0) err = "the vision encoder returned nothing";
            else if (!out.write((const char *) embd, (std::streamsize) (n_tok * (size_t) width * sizeof(float))) || !out.flush())
                err = "cannot write the rows file";
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bw.bitmap);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!err.empty()) say("ERR " + err);
        else say("OK " + std::to_string(n_tok) + " " + std::to_string((long) ms));
    }
    mtmd_free(ctx);
    llama_model_free(model);
    return 0;
}
