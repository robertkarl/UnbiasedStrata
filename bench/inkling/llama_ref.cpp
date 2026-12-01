// bench/inkling/llama_ref.cpp - mainline llama.cpp as the reference of strata-ik2 on a GGUF it reads (unsloth's
// `inkling2_loop` files): token ids in, greedy ids or teacher-forced logits out.  Built against a llama.cpp checkout:
//   g++ -O2 -std=c++17 -I $LLAMA/include -I $LLAMA/ggml/include bench/inkling/llama_ref.cpp \
//       -L $LLAMA/build/bin -lllama -Wl,-rpath,$LLAMA/build/bin -o llama_ref
//   llama_ref MODEL.gguf PROMPT.ids --gen N                       greedy: prints the N ids, comma-separated
//   llama_ref MODEL.gguf PROMPT.ids --force TARGETS.ids --logits OUT.f32
//       one pass over prompt + targets; row i of OUT (n_vocab F32, printed) is the logits that predict target i
// --ngl N: layers on the GPU (default 0: the CPU's arithmetic).  Id files: comma-separated integers.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<llama_token> read_ids(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path);
        std::exit(1);
    }
    std::vector<llama_token> v;
    int x;
    while (std::fscanf(f, "%d,", &x) == 1) v.push_back(x);
    std::fclose(f);
    return v;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: llama_ref MODEL PROMPT.ids (--gen N | --force IDS --logits OUT) [--ngl N]\n");
        return 1;
    }
    int gen = 0, ngl = 0;
    const char *force_path = nullptr, *out_path = nullptr;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gen" && i + 1 < argc) gen = std::atoi(argv[++i]);
        else if (a == "--ngl" && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (a == "--force" && i + 1 < argc) force_path = argv[++i];
        else if (a == "--logits" && i + 1 < argc) out_path = argv[++i];
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 1;
        }
    }
    const std::vector<llama_token> prompt = read_ids(argv[2]);
    std::vector<llama_token> targets;
    if (force_path) targets = read_ids(force_path);
    if (prompt.empty() || (!gen && (targets.empty() || !out_path))) {
        std::fprintf(stderr, "nothing to do\n");
        return 1;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_all = (int) (prompt.size() + targets.size()) + gen;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max(512, n_all + 16);
    cp.n_batch = cp.n_ubatch = cp.n_ctx;
    cp.no_perf = true;
    if (!ngl) cp.offload_kqv = false, cp.op_offload = false;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::fprintf(stderr, "llama_ref: vocab %d, %zu prompt tokens, %zu targets, gen %d, ngl %d\n", n_vocab,
                 prompt.size(), targets.size(), gen, ngl);

    auto decode = [&](const std::vector<llama_token>& toks, int pos0, int logits_from) {
        llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
        b.n_tokens = (int32_t) toks.size();
        for (int i = 0; i < b.n_tokens; ++i) {
            b.token[i] = toks[i];
            b.pos[i] = pos0 + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i >= logits_from;
        }
        if (llama_decode(ctx, b)) {
            std::fprintf(stderr, "llama_decode failed\n");
            std::exit(1);
        }
        llama_batch_free(b);
    };
    if (gen) {
        std::vector<llama_token> one = prompt;
        int pos = 0;
        for (int i = 0; i < gen; ++i) {
            decode(one, pos, (int) one.size() - 1);
            pos += (int) one.size();
            const float* lg = llama_get_logits_ith(ctx, -1);
            const llama_token best = (llama_token) (std::max_element(lg, lg + n_vocab) - lg);
            std::printf("%d%s", best, i + 1 < gen ? "," : "\n");
            std::fflush(stdout);
            one.assign(1, best);
        }
    } else {
        std::vector<llama_token> all = prompt;
        all.insert(all.end(), targets.begin(), targets.end() - 1);
        const int from = (int) prompt.size() - 1;
        decode(all, 0, from);
        FILE* f = std::fopen(out_path, "wb");
        if (!f) return 1;
        for (size_t i = 0; i < targets.size(); ++i)
            std::fwrite(llama_get_logits_ith(ctx, from + (int) i), sizeof(float), (size_t) n_vocab, f);
        std::fclose(f);
        std::printf("%zu rows of %d logits in %s\n", targets.size(), n_vocab, out_path);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
