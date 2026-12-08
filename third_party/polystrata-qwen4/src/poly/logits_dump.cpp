// src/poly/logits_dump.cpp - streaming sparse Top-K ("STPK" v1), JSONL, and legacy dense .f32 logit dumper.
#include "engine.hpp"
#include "sparse_logits.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* const kUsage =
    "usage: poly_logits_dump MODEL.gguf --tokens ID,ID,...|@FILE [options]\n"
    "  --tokens ID,ID,...       prompt token ids; @FILE reads comma/whitespace/JSON ids\n"
    "  --tokens-file FILE       same as --tokens @FILE\n"
    "  --tokens-bin FILE        read little-endian int32 token ids from binary file\n"
    "  --decode ID,ID,...|@FILE tokens fed one at a time after the prompt\n"
    "  --greedy N               N greedy decode tokens fed after --decode\n"
    "  --out PATH               output file path (bin/jsonl) or directory (raw or dir/logits.stpk; default .)\n"
    "  --format bin|jsonl|raw   output format: STPK v1 binary (default), jsonl, or legacy dense .f32\n"
    "  --top-k N                sparse Top-K entries per position (default 128)\n"
    "  --vocab N                vocab width to evaluate (default: model unpadded vocab)\n"
    "  --max-context N          engine max context (default 4096)\n"
    "  --prompt-batch N         engine prompt batch capacity (default 1024)\n"
    "  --chunk-size N           eval chunk size for eval_all_logits (default min(prompt_batch, 512))\n"
    "  --eval-from N            feed [0, N) via read() without logits, evaluate starting at position N (default 0)\n"
    "  --eval-count N           number of positions to evaluate from --eval-from (default: all remaining)\n"
    "  --kv FMT                 fp16|fp8|q8_0|q4_0|int8|int8k|auto\n"
    "  --tail-skip N            skip cold experts ranked >= N (requires --chunk-size < 32)\n"
    "  --skip-weight F          skip cold experts below router weight share F (requires --chunk-size < 32)\n"
    "  --route-top N            drop routed experts from rank N onward (requires --chunk-size < 32)\n"
    "  --cold-lut               repack RAM-resident cold experts to T-MAC LUT\n"
    "  --cold-q2-lut            quantize & repack RAM-resident cold experts to 2-bit T-MAC LUT\n"
    "  --defer-rank N|off       defer cold experts ranked >= N (requires --chunk-size 1)\n"
    "  --attn-requant FMT       Inkling 2 attention requant: q4_0|q5_0|q5_k|q6_k|iq4_nl|off\n"
    "  --loop-bf16              Inkling 2 loop controllers in BF16\n"
    "  --no-loop-bf16           Inkling 2 loop controllers in F32\n"
    "  --loopcd-hidden F        Inkling 2 LoopCD-Hidden extrapolation weight in [0, 1]\n"
    "  --prompt-int8            enable Turing int8 prompt GEMM\n"
    "  --no-prompt-int8         disable int8 prompt GEMM\n"
    "  --cache-bias F           add F to VRAM-cached expert router scores\n"
    "  --vram-reserve-mib N     VRAM reserve left free after expert cache fill\n"
    "  --gpu-experts N          cap resident GPU experts via STRATA_GPU_EXPERTS=N\n"
    "  --freeze-experts         freeze expert cache split for entire run\n"
    "  --ram-experts-mib N      RAM budget in MiB for cold experts (-1 = all)\n"
    "  --lock-experts           lock cold experts in RAM\n"
    "  --no-gpu-experts         keep all routed experts on CPU\n"
    "  --expert-gpu ID          secondary CUDA device for overflow routed experts\n"
    "  --layer-split SPEC       multi-GPU layer split specification\n"
    "  --stage-ahead N          stage-ahead token threshold (default 1024)\n"
    "  --threads N              CPU expert worker threads\n"
    "  --no-graphs              disable CUDA graph replay\n"
    "  --expert-profile FILE    read-only expert profile path\n"
    "  --env K=V                set environment variable before Engine::open (repeatable)\n"
    "  --allow-prefill-bypass   allow chunk sizes that bypass tail-skip/defer-rank/cold-lut paths\n";

void set_env_var(const std::string& key, const std::string& val, bool overwrite) {
#ifdef _WIN32
    if (!overwrite && std::getenv(key.c_str()) != nullptr) return;
    if (_putenv_s(key.c_str(), val.c_str()) != 0)
        throw std::runtime_error("failed to set env var " + key);
#else
    if (setenv(key.c_str(), val.c_str(), overwrite ? 1 : 0) != 0)
        throw std::runtime_error("failed to set env var " + key);
#endif
}

std::vector<int32_t> ids(const std::string& s) {
    std::vector<int32_t> out;
    for (const char* p = s.c_str(); *p;) {
        char* end = nullptr;
        errno = 0;
        const long id = std::strtol(p, &end, 10);
        if (end == p || errno == ERANGE || id < 0 || id > INT32_MAX || (*end && *end != ','))
            throw std::runtime_error("not a list of token ids: " + s.substr(0, 80));
        out.push_back((int32_t) id);
        p = *end == ',' ? end + 1 : end;
    }
    return out;
}

std::vector<int32_t> ids_in_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string t = ss.str(), u;
    u.reserve(t.size());
    for (char& c : t)
        if (c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '[' || c == ']') c = ',';
    for (char c : t)
        if (!(c == ',' && (u.empty() || u.back() == ','))) u += c;
    while (!u.empty() && u.back() == ',') u.pop_back();
    return ids(u);
}

std::vector<int32_t> ids_in_bin(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot read binary tokens " + path);
    const std::streamsize bytes = in.tellg();
    if (bytes < 0 || (bytes % 4) != 0)
        throw std::runtime_error("binary token file size must be a multiple of 4 bytes: " + path);
    in.seekg(0, std::ios::beg);
    const size_t count = (size_t) bytes / 4;
    std::vector<int32_t> out(count);
    if (bytes > 0 && !in.read(reinterpret_cast<char*>(out.data()), bytes))
        throw std::runtime_error("failed reading binary tokens from " + path);
    return out;
}

std::vector<int32_t> ids_arg(const std::string& s) {
    return !s.empty() && s[0] == '@' ? ids_in_file(s.substr(1)) : ids(s);
}

int likeliest(const float* l, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (l[i] > l[best]) best = i;
    return best;
}

void top(const std::string& what, const float* l, int n) {
    std::vector<int> o((size_t) n);
    std::iota(o.begin(), o.end(), 0);
    const int k = std::min(5, n);
    std::partial_sort(o.begin(), o.begin() + k, o.end(),
                      [l](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    std::printf("%s:", what.c_str());
    for (int i = 0; i < k; ++i) std::printf(" %d(%.4f)", o[(size_t) i], l[o[(size_t) i]]);
    std::printf("\n");
}

FILE* create(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    return f;
}

void put(FILE* f, const float* row, size_t n, const std::string& path) {
    if (std::fwrite(row, sizeof(float), n, f) != n) throw std::runtime_error("cannot write " + path);
}

void finish(FILE* f, const std::string& path) {
    if (std::fclose(f) != 0) throw std::runtime_error("cannot write " + path);
}

int number(const std::string& opt, const char* v, long lo) {
    char* end = nullptr;
    errno = 0;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end || errno == ERANGE || n < lo || n > INT32_MAX)
        throw std::runtime_error(opt + " needs a whole number of at least " + std::to_string(lo) + ", not \"" + v +
                                 "\"");
    return (int) n;
}

int64_t number64(const std::string& opt, const char* v, int64_t lo) {
    char* end = nullptr;
    errno = 0;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || *end || errno == ERANGE || n < lo)
        throw std::runtime_error(opt + " needs an integer >= " + std::to_string(lo) + ", not \"" + v + "\"");
    return (int64_t) n;
}

float real_num(const std::string& opt, const char* v, float lo, float hi) {
    char* end = nullptr;
    errno = 0;
    const float x = std::strtof(v, &end);
    if (end == v || *end || errno == ERANGE || !std::isfinite(x) || x < lo || x > hi)
        throw std::runtime_error(opt + " needs a finite float in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                                 "], not \"" + v + "\"");
    return x;
}

std::string resolve_out_file(const std::string& out_arg, const std::string& default_name) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(out_arg);
    const bool ends_sep = !out_arg.empty() && (out_arg.back() == '/' || out_arg.back() == '\\');
    if (out_arg == "." || ends_sep || fs::is_directory(p, ec) || !p.has_extension()) {
        fs::create_directories(p, ec);
        return (p / default_name).string();
    }
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    return out_arg;
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP)
    if (!std::getenv("STRATA_SLOTS_WARP")) set_env_var("STRATA_SLOTS_WARP", "1", false);
#endif
    try {
        if (argc < 2) throw std::runtime_error(kUsage);
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
                std::printf("%s", kUsage);
                return 0;
            }
        }
        strata::poly::Options o;
        o.model = argv[1];
        o.max_context = 4096;
        o.draft = false;

        std::vector<int32_t> prompt, decode;
        std::string out = ".", format = "bin";
        int vocab = 0, greedy = 0, top_k = 128;
        int chunk_size = 0;
        bool chunk_size_set = false;
        int64_t eval_from = 0, eval_count = -1;
        bool allow_prefill_bypass = false;
        int gpu_experts = -1;

        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> const char* {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "--tokens") prompt = ids_arg(val());
            else if (a == "--tokens-file") prompt = ids_in_file(val());
            else if (a == "--tokens-bin") prompt = ids_in_bin(val());
            else if (a == "--decode") decode = ids_arg(val());
            else if (a == "--greedy") greedy = number(a, val(), 0);
            else if (a == "--out") out = val();
            else if (a == "--format") {
                format = val();
                if (format != "bin" && format != "jsonl" && format != "raw")
                    throw std::runtime_error("--format must be bin, jsonl, or raw");
            }
            else if (a == "--top-k") top_k = number(a, val(), 1);
            else if (a == "--vocab") vocab = number(a, val(), 0);
            else if (a == "--max-context") o.max_context = number(a, val(), 1);
            else if (a == "--prompt-batch") o.prompt_batch = number(a, val(), 1);
            else if (a == "--chunk-size") {
                chunk_size = number(a, val(), 1);
                chunk_size_set = true;
            }
            else if (a == "--eval-from") eval_from = number64(a, val(), 0);
            else if (a == "--eval-count") eval_count = number64(a, val(), 0);
            else if (a == "--kv") {
                const std::string f = val();
                if (f == "fp16") o.kv_format = strata::poly::KvFmt::kFp16;
                else if (f == "fp8") o.kv_format = strata::poly::KvFmt::kFp8;
                else if (f == "q8_0") o.kv_format = strata::poly::KvFmt::kQ8_0;
                else if (f == "q4_0") o.kv_format = strata::poly::KvFmt::kQ4_0;
                else if (f == "nvfp4" || f == "fp4") o.kv_format = strata::poly::KvFmt::kNvfp4;
                else if (f == "int8") o.kv_format = strata::poly::KvFmt::kInt8;
                else if (f == "int8k") o.kv_format = strata::poly::KvFmt::kInt8K;
                else if (f == "auto") o.kv_format = strata::poly::KvFmt::kAuto;
                else throw std::runtime_error("--kv must be fp16, fp8, q8_0, q4_0, nvfp4, int8, int8k, or auto");
            }
            else if (a == "--tail-skip") o.tail_skip = number(a, val(), 0);
            else if (a == "--skip-weight") o.skip_weight = real_num(a, val(), 0.f, 1.f);
            else if (a == "--route-top") o.route_top = number(a, val(), 0);
            else if (a == "--cold-lut") o.cold_lut = true;
            else if (a == "--cold-q2-lut") o.cold_q2_lut = true;
            else if (a == "--defer-rank") {
                const std::string v = val();
                o.defer_rank = (v == "off" || v == "none") ? -1 : number(a, v.c_str(), -1);
            }
            else if (a == "--attn-requant") {
                std::string t = val(), low = t;
                for (char& c : low) c = (char) std::tolower((unsigned char) c);
                o.attn_requant = (low == "off" || low == "none") ? std::string() : t;
            }
            else if (a == "--loop-bf16") o.loop_bf16 = true;
            else if (a == "--no-loop-bf16") o.loop_bf16 = false;
            else if (a == "--loopcd-hidden") o.loopcd_hidden = real_num(a, val(), 0.f, 1.f);
            else if (a == "--prompt-int8") o.prompt_int8 = 1;
            else if (a == "--no-prompt-int8") o.prompt_int8 = 0;
            else if (a == "--cache-bias") o.cache_bias = real_num(a, val(), 0.f, 1e6f);
            else if (a == "--threads") o.threads = number(a, val(), 0);
            else if (a == "--no-graphs") o.graphs = false;
            else if (a == "--no-gpu-experts") o.gpu_experts = false;
            else if (a == "--vram-reserve-mib") o.vram_reserve_mib = number(a, val(), 0);
            else if (a == "--gpu-experts") gpu_experts = number(a, val(), 0);
            else if (a == "--freeze-experts") {
                o.freeze_experts = true;
                set_env_var("STRATA_FREEZE_EXPERTS", "1", true);
            }
            else if (a == "--ram-experts-mib") o.ram_experts_mib = number64(a, val(), -2);
            else if (a == "--lock-experts") o.lock_experts = true;
            else if (a == "--expert-gpu") o.expert_gpu = number(a, val(), -1);
            else if (a == "--layer-split") o.layer_split = val();
            else if (a == "--stage-ahead") o.stage_ahead = number(a, val(), 0);
            else if (a == "--expert-profile") o.profile = val();
            else if (a == "--env") {
                const std::string kv = val();
                const size_t eq = kv.find('=');
                if (eq == std::string::npos || eq == 0)
                    throw std::runtime_error("--env requires KEY=VALUE, not \"" + kv + "\"");
                set_env_var(kv.substr(0, eq), kv.substr(eq + 1), true);
            }
            else if (a == "--allow-prefill-bypass") allow_prefill_bypass = true;
            else throw std::runtime_error("unknown option " + a + "\n" + kUsage);
        }

        if (prompt.empty()) throw std::runtime_error(std::string("no prompt tokens\n") + kUsage);
        if ((int64_t) (prompt.size() + decode.size()) + greedy > o.max_context)
            throw std::runtime_error("the prompt and the decode tokens exceed --max-context");
        if (eval_from >= (int64_t) prompt.size())
            throw std::runtime_error("--eval-from (" + std::to_string(eval_from) + ") >= prompt length (" +
                                     std::to_string(prompt.size()) + ")");

        if (gpu_experts >= 0) set_env_var("STRATA_GPU_EXPERTS", std::to_string(gpu_experts), true);
        if (const char* v = std::getenv("STRATA_ROUTE_TAIL_SKIP")) o.tail_skip = std::atoi(v);
        if (const char* v = std::getenv("STRATA_DEFER_RANK"); v && *v) {
            const std::string s(v);
            o.defer_rank = (s == "off" || s == "none") ? -1 : std::atoi(v);
        }

        if (!chunk_size_set) chunk_size = std::min(o.prompt_batch, 512);
        if (chunk_size > o.prompt_batch)
            throw std::runtime_error("--chunk-size (" + std::to_string(chunk_size) + ") exceeds --prompt-batch (" +
                                     std::to_string(o.prompt_batch) + ")");

        const bool legacy_raw = (format == "raw" && !chunk_size_set && eval_from == 0 && eval_count < 0);
        o.all_logits = !legacy_raw;

        if (!legacy_raw) {
            auto check_trap = [&](const std::string& reason) {
                if (allow_prefill_bypass) {
                    std::fprintf(stderr, "[WARNING] prefill bypass allowed: %s\n", reason.c_str());
                } else {
                    throw std::runtime_error("prefill bypass guard: " + reason +
                                             " (pass --allow-prefill-bypass to override)");
                }
            };
            if ((o.tail_skip > 0 || o.skip_weight > 0.f || o.route_top > 0) && chunk_size >= 32)
                check_trap("--tail-skip/--skip-weight/--route-top is bypassed by moe_rows() when --chunk-size (" +
                           std::to_string(chunk_size) + ") >= 32; pass --chunk-size 16 or 1");
            if (o.defer_rank >= 0 && chunk_size != 1)
                check_trap("--defer-rank requires single-token decode path (--chunk-size 1), got --chunk-size " +
                           std::to_string(chunk_size));
            if ((o.cold_lut || o.cold_q2_lut) && o.stage_ahead > 0 && chunk_size >= o.stage_ahead)
                check_trap("--cold-lut/--cold-q2-lut skips CPU spare path in moe_rows() when --chunk-size (" +
                           std::to_string(chunk_size) + ") >= --stage-ahead (" + std::to_string(o.stage_ahead) + ")");
        }

        const auto t_start = std::chrono::steady_clock::now();
        auto e = strata::poly::Engine::open(o);
        const int cached = e->cached_experts(), total = e->total_experts();
        const bool all_cached = total > 0 && cached == total;
        const int nv_full = e->n_vocab();
        const int nv_unpadded = e->unpadded_vocab();
        const int nw = vocab > 0 ? std::min(vocab, nv_full) : nv_unpadded;

        std::fprintf(stderr,
                     "loaded: %lld MiB VRAM free, %d of %d experts cached (all_cached=%s, %.2f GiB), "
                     "unpadded_vocab=%d, n_vocab=%d\n",
                     (long long) e->vram_free_mib(), cached, total, all_cached ? "true" : "false", e->cached_gib(),
                     nv_unpadded, nv_full);
        if (e->cold_lut_active()) {
            std::fprintf(stderr, "cold T-MAC LUT (%s): %d experts repacked in %.2f s (%.2f GiB -> %.2f GiB)\n",
                         e->cold_lut_q2() ? "q2" : "native", e->cold_lut_experts(), e->cold_lut_repack_s(),
                         e->cold_lut_orig_gib(), e->cold_lut_gib());
        }
        if (all_cached && (o.tail_skip > 0 || o.skip_weight > 0.f || o.cold_lut || o.cold_q2_lut || o.defer_rank >= 0)) {
            std::fprintf(stderr,
                         "[WARNING] all_cached=true (%d/%d experts in VRAM): cold-expert/offload flags have 0 cold "
                         "experts to act on; pass --vram-reserve-mib or --gpu-experts to force partial offload\n",
                         cached, total);
        }

        if (legacy_raw) {
            for (size_t i = 0; i + 1 < prompt.size();) {
                const int m = (int) std::min(prompt.size() - 1 - i, (size_t) e->max_read());
                e->read(prompt.data() + i, m);
                i += (size_t) m;
            }
            e->end_read();
            e->eval(&prompt.back(), 1, true);
            const std::string prompt_path = out + "/prompt_logits.f32", decode_path = out + "/decode_logits.f32";
            FILE* f = create(prompt_path);
            put(f, e->logits(), (size_t) nw, prompt_path);
            finish(f, prompt_path);
            top("prompt", e->logits(), nw);
            f = create(decode_path);
            std::vector<int32_t> fed;
            int32_t next = likeliest(e->logits(), nw);
            for (size_t k = 0; k < decode.size() + (size_t) greedy; ++k) {
                const int32_t t = k < decode.size() ? decode[k] : next;
                fed.push_back(t);
                e->eval(&t, 1, true);
                put(f, e->logits(), (size_t) nw, decode_path);
                top("decode " + std::to_string(k), e->logits(), nw);
                next = likeliest(e->logits(), nw);
            }
            finish(f, decode_path);
            std::printf("fed:");
            for (const int32_t t : fed) std::printf(" %d", t);
            std::printf("\n");
        } else {
            const int eff_top_k = std::min(top_k, nw);
            size_t eval_end = prompt.size();
            if (eval_count >= 0) {
                eval_end = std::min<size_t>(prompt.size(), (size_t) eval_from + (size_t) eval_count);
            } else if (decode.empty() && greedy == 0 && prompt.size() >= 2) {
                eval_end = prompt.size() - 1;
            }
            if ((size_t) eval_from >= eval_end)
                throw std::runtime_error("empty evaluation range: eval_from=" + std::to_string(eval_from) +
                                         " eval_end=" + std::to_string(eval_end));

            // 1. Stream prefix [0, eval_from) without computing logits
            for (size_t i = 0; i < (size_t) eval_from;) {
                const int m = (int) std::min((size_t) eval_from - i, (size_t) e->max_read());
                e->read(prompt.data() + i, m);
                i += (size_t) m;
            }
            e->end_read();

            strata::poly::SparseWriter sw;
            FILE* jf = nullptr;
            FILE* rf = nullptr;
            std::string out_path;
            if (format == "bin") {
                out_path = resolve_out_file(out, "logits.stpk");
                sw.open(out_path, (uint32_t) eff_top_k, (uint32_t) nw, (uint64_t) eval_from);
            } else if (format == "jsonl") {
                out_path = resolve_out_file(out, "logits.jsonl");
                jf = create(out_path);
            } else {
                out_path = resolve_out_file(out, "prompt_logits.f32");
                rf = create(out_path);
            }

            strata::poly::SparseScratch scratch;
            strata::poly::SparseRecord rec;
            std::string jline;
            int32_t last_greedy = 0;
            size_t records_written = 0;

            auto emit_row = [&](uint32_t pos, int32_t token_id, int32_t target_id, const float* row_logits) {
                if (format == "raw") {
                    put(rf, row_logits, (size_t) nw, out_path);
                    last_greedy = likeliest(row_logits, nw);
                    ++records_written;
                    return;
                }
                strata::poly::summarize_sparse_logits(row_logits, nw, eff_top_k, pos, token_id, target_id, scratch, rec);
                last_greedy = rec.topk_ids.empty() ? 0 : rec.topk_ids[0];
                if (format == "bin") {
                    sw.write(rec);
                } else {
                    strata::poly::format_sparse_record_jsonl(rec, jline);
                    if (std::fwrite(jline.data(), 1, jline.size(), jf) != jline.size())
                        throw std::runtime_error("cannot write " + out_path);
                }
                ++records_written;
            };

            // 2. Chunked eval_all_logits across [eval_from, eval_end)
            const int eval_step = std::min(chunk_size, e->max_rows());
            for (size_t p = (size_t) eval_from; p < eval_end;) {
                const int m = (int) std::min(eval_end - p, (size_t) eval_step);
                e->eval_all_logits(prompt.data() + p, m, [&](int off, int count, const float* block) {
                    for (int r = 0; r < count; ++r) {
                        const size_t pos = p + (size_t) off + (size_t) r;
                        const int32_t tok = prompt[pos];
                        const int32_t target = (pos + 1 < prompt.size()) ? prompt[pos + 1] : -1;
                        emit_row((uint32_t) pos, tok, target, block + (size_t) r * (size_t) nv_full);
                    }
                });
                p += (size_t) m;
            }

            // 3. Optional decode / greedy tail
            if (!decode.empty() || greedy > 0) {
                if (eval_end < prompt.size()) {
                    const size_t read_end = greedy > 0 ? prompt.size() - 1 : prompt.size();
                    if (eval_end < read_end) {
                        for (size_t i = eval_end; i < read_end;) {
                            const int m = (int) std::min(read_end - i, (size_t) e->max_read());
                            e->read(prompt.data() + i, m);
                            i += (size_t) m;
                        }
                        e->end_read();
                    }
                    if (greedy > 0) {
                        e->eval(&prompt.back(), 1, true);
                        last_greedy = likeliest(e->logits(), nw);
                    }
                }
                for (size_t k = 0; k < decode.size() + (size_t) greedy; ++k) {
                    const int32_t t = k < decode.size() ? decode[k] : last_greedy;
                    const uint32_t pos = (uint32_t) (prompt.size() + k);
                    e->eval_all_logits(&t, 1, [&](int, int, const float* block) {
                        emit_row(pos, t, -1, block);
                    });
                }
            }

            if (format == "bin") sw.close();
            if (jf) finish(jf, out_path);
            if (rf) finish(rf, out_path);

            const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::fprintf(stderr, "wrote %zu records to %s in %.2f s (%.1f tok/s, top_k=%d, vocab=%d)\n",
                         records_written, out_path.c_str(), elapsed_s,
                         elapsed_s > 0.0 ? (double) records_written / elapsed_s : 0.0, eff_top_k, nw);
        }

        const strata::poly::Stats& st = e->stats();
        std::fprintf(stderr,
                     "experts from VRAM %lld (%.1f%%), CPU %lld (tmac %lld), tail_skip %lld, deferred %lld; "
                     "%d of %d experts cached (all_cached=%s, %.2f GiB)\n",
                     (long long) st.gpu_experts,
                     100.0 * (double) st.gpu_experts / (double) std::max<int64_t>(1, st.gpu_experts + st.cpu_experts),
                     (long long) st.cpu_experts, (long long) st.tmac_cpu_experts, (long long) st.tail_experts,
                     (long long) st.deferred_experts, e->cached_experts(), e->total_experts(),
                     (e->total_experts() > 0 && e->cached_experts() == e->total_experts()) ? "true" : "false",
                     e->cached_gib());
        return 0;
    } catch (const std::exception& x) {
        std::fprintf(stderr, "poly_logits_dump: %s\n", x.what());
        return 1;
    }
}
