// src/poly/qwen4_loop.hpp - Zero-dependency loader for Looped Qwen4 pre-folded sidecar adapters
// (`loop_adapter_mlx.json` + `loop_adapter_mlx.safetensors`, MIT-licensed public format).
//
// Supports both Open-Channel v4 (`mlx/default_t*`, `delta_rms_match: true`, `*_tanh` keys) and
// sushi-compatible bundles (`sushi/default_t*`, `sushi_compat: true`, tanh pre-folded into base keys),
// as well as v3 (`delta_rms_match: false`, `s_hat_mode: "mul_ref_rms"`).
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {

struct Qwen4LoopConfig {
    std::string format;
    int num_passes = 3;
    int core_start = 12;
    int core_end = 28;
    int hc_count = 4;
    int hidden_size = 2048;
    int entry_rank = 0;
    int mixer_rank = 0;
    std::vector<int> mixer_layers;
    bool mixer_core_exit = true;       ///< true: "core_exit" (s_prev), false: "layer_tap"
    bool s_hat_mul_ref_rms = false;    ///< false: "rms_match", true: "mul_ref_rms"
    bool delta_rms_match = false;      ///< Open-Channel v4 per-stream RMS matching on low-rank deltas
    bool sushi_compat = false;         ///< true: tanh already folded into gm / gamma / one_plus_dkappa
    int coda_lora_layers = 0;
    float loop_cd_omega = 0.0f;
    bool loop_cd_ref_first = true;     ///< true: "first" (s_0), false: "prev" (s_{T-2})
    bool loop_cd_per_stream = true;    ///< true: "per_stream", false: "global"
};

struct Qwen4LoopHostWeights {
    Qwen4LoopConfig cfg;

    // Shared across extra passes (norms pre-folded with +1.0f; BF16 matrices transposed to [n_out, n_in] row-major).
    std::vector<float> entry_norm_s;       ///< [hc * D]
    std::vector<float> entry_norm_a;       ///< [hc * D]
    std::vector<uint16_t> entry_a_bf16;    ///< [entry_rank, 2 * hc * D]
    std::vector<uint16_t> entry_b_bf16;    ///< [hc * D, entry_rank]

    struct MixerShared {
        int layer_id = -1;
        std::vector<float> norm;           ///< [hc * D]
        std::vector<uint16_t> mix_a_bf16;  ///< [mixer_rank, hc * D]
        std::vector<uint16_t> mix_b_bf16;  ///< [hc * D, mixer_rank]
    };
    std::vector<MixerShared> mixers;       ///< indexed by mixer slot 0..M-1 (matches cfg.mixer_layers order)

    struct PassGates {
        std::vector<float> gs_tanh;        ///< [hc * D]
        std::vector<float> gm_eff;         ///< [hc * D] (pre-tanhed when delta_rms_match)
        struct MixerGate {
            std::vector<float> gamma_eff;            ///< [hc * D] (pre-tanhed when delta_rms_match)
            std::vector<float> one_plus_dkappa_eff;  ///< [hc * D] (1 + tanh(dk) when delta_rms_match)
        };
        std::vector<MixerGate> mixer_gates;          ///< size == mixers.size()
    };
    // Index 0 corresponds to extra pass p = 1; size == effective_passes - 1.
    std::vector<PassGates> passes;
};

namespace qwen4_loop_detail {

struct JsonVal {
    enum Kind { kNull, kBool, kNum, kStr, kArr, kObj } kind = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (kind != kObj) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    JsonVal parse() {
        skip();
        JsonVal v = value();
        skip();
        if (p_ != s_.size()) throw std::runtime_error("loop adapter JSON: trailing characters");
        return v;
    }

private:
    void skip() {
        while (p_ < s_.size() && std::isspace((unsigned char) s_[p_])) ++p_;
    }

    char peek() const { return p_ < s_.size() ? s_[p_] : '\0'; }
    char take() {
        if (p_ >= s_.size()) throw std::runtime_error("loop adapter JSON: unexpected end");
        return s_[p_++];
    }

    JsonVal value() {
        skip();
        const char c = peek();
        if (c == '{') return obj();
        if (c == '[') return arr();
        if (c == '"') {
            JsonVal v;
            v.kind = JsonVal::kStr;
            v.str = str();
            return v;
        }
        if (c == 't' && s_.compare(p_, 4, "true") == 0) {
            p_ += 4;
            JsonVal v;
            v.kind = JsonVal::kBool;
            v.b = true;
            return v;
        }
        if (c == 'f' && s_.compare(p_, 5, "false") == 0) {
            p_ += 5;
            JsonVal v;
            v.kind = JsonVal::kBool;
            v.b = false;
            return v;
        }
        if (c == 'n' && s_.compare(p_, 4, "null") == 0) {
            p_ += 4;
            return JsonVal{};
        }
        if (c == '-' || std::isdigit((unsigned char) c)) return num();
        throw std::runtime_error(std::string("loop adapter JSON: unexpected token at ") + std::to_string(p_));
    }

    std::string str() {
        if (take() != '"') throw std::runtime_error("loop adapter JSON: expected '\"'");
        std::string out;
        while (p_ < s_.size()) {
            const char c = take();
            if (c == '"') return out;
            if (c == '\\') {
                const char e = take();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) throw std::runtime_error("loop adapter JSON: bad \\u escape");
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[p_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') code |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= (unsigned) (h - 'A' + 10);
                            else throw std::runtime_error("loop adapter JSON: bad hex digit");
                        }
                        if (code < 0x80) out.push_back((char) code);
                        else out.push_back('?');
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("loop adapter JSON: unterminated string");
    }

    JsonVal num() {
        const size_t start = p_;
        if (peek() == '-') ++p_;
        const size_t digits_start = p_;
        while (p_ < s_.size() && std::isdigit((unsigned char) s_[p_])) ++p_;
        if (p_ == digits_start) throw std::runtime_error("loop adapter JSON: invalid number");
        if (peek() == '.') {
            ++p_;
            const size_t frac_start = p_;
            while (p_ < s_.size() && std::isdigit((unsigned char) s_[p_])) ++p_;
            if (p_ == frac_start) throw std::runtime_error("loop adapter JSON: invalid fraction");
        }
        if (peek() == 'e' || peek() == 'E') {
            ++p_;
            if (peek() == '+' || peek() == '-') ++p_;
            const size_t exp_start = p_;
            while (p_ < s_.size() && std::isdigit((unsigned char) s_[p_])) ++p_;
            if (p_ == exp_start) throw std::runtime_error("loop adapter JSON: invalid exponent");
        }
        JsonVal v;
        v.kind = JsonVal::kNum;
        v.num = std::stod(s_.substr(start, p_ - start));
        if (!std::isfinite(v.num)) throw std::runtime_error("loop adapter JSON: non-finite number");
        return v;
    }

    JsonVal arr() {
        if (++depth_ > kMaxDepth) throw std::runtime_error("loop adapter JSON: nesting too deep");
        struct DepthGuard {
            int& d;
            ~DepthGuard() { --d; }
        } dg{depth_};
        take();  // '['
        JsonVal v;
        v.kind = JsonVal::kArr;
        skip();
        if (peek() == ']') {
            ++p_;
            return v;
        }
        for (;;) {
            v.arr.push_back(value());
            skip();
            const char c = take();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("loop adapter JSON: expected ',' or ']'");
        }
        return v;
    }

    JsonVal obj() {
        if (++depth_ > kMaxDepth) throw std::runtime_error("loop adapter JSON: nesting too deep");
        struct DepthGuard {
            int& d;
            ~DepthGuard() { --d; }
        } dg{depth_};
        take();  // '{'
        JsonVal v;
        v.kind = JsonVal::kObj;
        skip();
        if (peek() == '}') {
            ++p_;
            return v;
        }
        for (;;) {
            skip();
            std::string k = str();
            skip();
            if (take() != ':') throw std::runtime_error("loop adapter JSON: expected ':'");
            v.obj[std::move(k)] = value();
            skip();
            const char c = take();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("loop adapter JSON: expected ',' or '}'");
        }
        return v;
    }

    static constexpr int kMaxDepth = 64;
    const std::string& s_;
    size_t p_ = 0;
    int depth_ = 0;
};

inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);  // NaN
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

inline float f16_to_f32_scalar(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (frac == 0) {
            u = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03ffu;
            u = sign | ((uint32_t) (e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (frac << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

struct StEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

inline std::string read_text_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open loop adapter file: " + p.string());
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

}  // namespace qwen4_loop_detail

/// Resolves a `--loop-adapter` path (directory, `.safetensors`, or `.json`) to `(safetensors_path, json_path)`.
inline std::pair<std::filesystem::path, std::filesystem::path> resolve_qwen4_loop_paths(const std::string& raw) {
    namespace fs = std::filesystem;
    const fs::path p(raw);
    fs::path st, js;
    if (fs::is_directory(p)) {
        st = p / "loop_adapter_mlx.safetensors";
        js = p / "loop_adapter_mlx.json";
        if (!fs::is_regular_file(st) || !fs::is_regular_file(js)) {
            throw std::runtime_error("loop adapter directory '" + raw +
                                     "' must contain loop_adapter_mlx.safetensors and loop_adapter_mlx.json");
        }
    } else if (fs::is_regular_file(p)) {
        if (p.extension() == ".json") {
            js = p;
            st = p;
            st.replace_extension(".safetensors");
        } else {
            st = p;
            js = p;
            js.replace_extension(".json");
        }
        if (!fs::is_regular_file(st))
            throw std::runtime_error("missing loop adapter weights file: " + st.string());
        if (!fs::is_regular_file(js))
            throw std::runtime_error("missing loop adapter manifest JSON: " + js.string());
    } else {
        throw std::runtime_error("loop adapter path does not exist: " + raw);
    }
    return {st, js};
}

/// Parses only the JSON manifest (fast, used in `Engine::open()` for `--layer-split` planning and config checks).
inline Qwen4LoopConfig load_qwen4_loop_config(const std::string& path) {
    using namespace qwen4_loop_detail;
    const auto [st_path, js_path] = resolve_qwen4_loop_paths(path);
    (void) st_path;
    const std::string text = read_text_file(js_path);
    const JsonVal root = JsonParser(text).parse();
    const JsonVal* lc = root.get("loop_config");
    const JsonVal& m = (lc && lc->kind == JsonVal::kObj) ? *lc : root;

    auto get_i = [&](const char* k, int def) -> int {
        if (const JsonVal* v = m.get(k); v && v->kind == JsonVal::kNum) return (int) std::llround(v->num);
        if (const JsonVal* v = root.get(k); v && v->kind == JsonVal::kNum) return (int) std::llround(v->num);
        return def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        if (const JsonVal* v = m.get(k); v && v->kind == JsonVal::kNum) return (float) v->num;
        if (const JsonVal* v = root.get(k); v && v->kind == JsonVal::kNum) return (float) v->num;
        return def;
    };
    auto get_b = [&](const char* k, bool def) -> bool {
        if (const JsonVal* v = m.get(k); v && v->kind == JsonVal::kBool) return v->b;
        if (const JsonVal* v = root.get(k); v && v->kind == JsonVal::kBool) return v->b;
        return def;
    };
    auto get_s = [&](const char* k, const char* def) -> std::string {
        if (const JsonVal* v = m.get(k); v && v->kind == JsonVal::kStr) return v->str;
        if (const JsonVal* v = root.get(k); v && v->kind == JsonVal::kStr) return v->str;
        return std::string(def);
    };

    Qwen4LoopConfig cfg;
    cfg.format = get_s("format", "");
    cfg.num_passes = get_i("num_passes", 3);
    cfg.core_start = get_i("core_start", 12);
    cfg.core_end = get_i("core_end", 28);
    cfg.hc_count = get_i("hc_count", 4);
    cfg.hidden_size = get_i("hidden_size", 2048);
    cfg.coda_lora_layers = get_i("coda_lora_layers", 0);
    cfg.delta_rms_match = get_b("delta_rms_match", false);
    cfg.sushi_compat = get_b("sushi_compat", false);
    cfg.loop_cd_omega = get_f("loop_cd_omega", 0.0f);

    const std::string msrc = get_s("mixer_source", "core_exit");
    if (msrc == "core_exit") cfg.mixer_core_exit = true;
    else if (msrc == "layer_tap") cfg.mixer_core_exit = false;
    else throw std::runtime_error("unsupported loop adapter mixer_source: " + msrc);

    const std::string shat = get_s("s_hat_mode", "rms_match");
    if (shat == "rms_match") cfg.s_hat_mul_ref_rms = false;
    else if (shat == "mul_ref_rms") cfg.s_hat_mul_ref_rms = true;
    else throw std::runtime_error("unsupported loop adapter s_hat_mode: " + shat);

    const std::string cdref = get_s("loop_cd_ref", "first");
    if (cdref == "first") cfg.loop_cd_ref_first = true;
    else if (cdref == "prev") cfg.loop_cd_ref_first = false;
    else throw std::runtime_error("unsupported loop adapter loop_cd_ref: " + cdref);

    const std::string cdrms = get_s("loop_cd_rms_mode", "per_stream");
    if (cdrms == "per_stream") cfg.loop_cd_per_stream = true;
    else if (cdrms == "global") cfg.loop_cd_per_stream = false;
    else throw std::runtime_error("unsupported loop adapter loop_cd_rms_mode: " + cdrms);

    if (const JsonVal* ml = m.get("mixer_layers"); ml && ml->kind == JsonVal::kArr) {
        for (const JsonVal& item : ml->arr) {
            if (item.kind != JsonVal::kNum) throw std::runtime_error("loop adapter mixer_layers must be integers");
            cfg.mixer_layers.push_back((int) std::llround(item.num));
        }
    }
    std::sort(cfg.mixer_layers.begin(), cfg.mixer_layers.end());
    cfg.mixer_layers.erase(std::unique(cfg.mixer_layers.begin(), cfg.mixer_layers.end()), cfg.mixer_layers.end());

    if (cfg.num_passes < 1) throw std::runtime_error("loop adapter num_passes must be >= 1");
    if (cfg.core_start <= 0 || cfg.core_start >= cfg.core_end)
        throw std::runtime_error("loop adapter requires 0 < core_start < core_end");
    if (cfg.hc_count < 1 || cfg.hc_count > 8 || cfg.hidden_size <= 0)
        throw std::runtime_error("loop adapter has invalid hc_count or hidden_size");
    for (int lid : cfg.mixer_layers) {
        if (lid < cfg.core_start || lid >= cfg.core_end)
            throw std::runtime_error("loop adapter mixer layer " + std::to_string(lid) + " outside core range");
    }
    return cfg;
}

/// Loads the full sidecar adapter into host memory, folding `+1` RMSNorm weights, optional `tanh` gates,
/// and transposing `[n_in, n_out]` BF16 weight matrices into `[n_out, n_in]` for `Engine::lin()`.
inline Qwen4LoopHostWeights load_qwen4_loop_adapter(const std::string& path, int override_passes = 0) {
    using namespace qwen4_loop_detail;
    const auto [st_path, js_path] = resolve_qwen4_loop_paths(path);
    Qwen4LoopHostWeights out;
    out.cfg = load_qwen4_loop_config(path);

    if (override_passes > 0) {
        if (override_passes > out.cfg.num_passes) {
            throw std::runtime_error("--loop-passes " + std::to_string(override_passes) +
                                     " exceeds adapter num_passes (" + std::to_string(out.cfg.num_passes) + ")");
        }
        out.cfg.num_passes = override_passes;
    }

    // Open safetensors and parse header.
    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) throw std::runtime_error("cannot open loop adapter safetensors: " + st_path.string());
    sf.seekg(0, std::ios::end);
    const std::streampos end_pos = sf.tellg();
    if (!sf || end_pos < 0)
        throw std::runtime_error("cannot determine loop adapter safetensors size: " + st_path.string());
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    sf.seekg(0, std::ios::beg);
    if (file_size < 8) throw std::runtime_error("loop adapter safetensors file is truncated");

    uint64_t header_len = 0;
    sf.read(reinterpret_cast<char*>(&header_len), 8);
    if (!sf || header_len == 0 || header_len > (64ull << 20) || header_len > file_size - 8)
        throw std::runtime_error("invalid safetensors header length in " + st_path.string());

    std::string hdr_str((size_t) header_len, '\0');
    sf.read(hdr_str.data(), (std::streamsize) header_len);
    if (!sf) throw std::runtime_error("failed reading safetensors header in " + st_path.string());

    const uint64_t data_base = 8 + header_len;
    const uint64_t payload_size = file_size - data_base;
    const JsonVal hdr = JsonParser(hdr_str).parse();
    if (hdr.kind != JsonVal::kObj) throw std::runtime_error("safetensors header is not a JSON object");

    auto parse_nonneg_u64 = [](const JsonVal& v, const char* what, const std::string& name) -> uint64_t {
        if (v.kind != JsonVal::kNum || !std::isfinite(v.num) || v.num < 0.0 ||
            v.num > 9007199254740991.0 || std::floor(v.num) != v.num) {
            throw std::runtime_error(std::string("malformed safetensors ") + what + " for: " + name);
        }
        return static_cast<uint64_t>(v.num);
    };

    std::map<std::string, StEntry> entries;
    for (const auto& [name, val] : hdr.obj) {
        if (name == "__metadata__") continue;
        if (val.kind != JsonVal::kObj) continue;
        // Reject adapters with active Core/Coda layer LoRAs (unsupported in pure-recurrence zero-LoRA path).
        if ((name.rfind("coda.layers.", 0) == 0) ||
            (name.rfind("pass.", 0) == 0 && name.find(".layers.") != std::string::npos)) {
            throw std::runtime_error(
                "loop adapter contains layer LoRA tensor '" + name +
                "'; strata-poly supports pure-recurrence zero-LoRA sidecars (export with --strip-zero-loras, "
                "e.g. sliderforthewin/Looped-Qwen4-35B-A3B mlx/default_t3 or sushi/default_t3)");
        }
        StEntry e;
        const JsonVal* dt = val.get("dtype");
        const JsonVal* sh = val.get("shape");
        const JsonVal* offs = val.get("data_offsets");
        if (!dt || dt->kind != JsonVal::kStr || !sh || sh->kind != JsonVal::kArr ||
            !offs || offs->kind != JsonVal::kArr || offs->arr.size() != 2)
            throw std::runtime_error("malformed safetensors entry: " + name);
        e.dtype = dt->str;
        for (const JsonVal& d : sh->arr) {
            const uint64_t dim = parse_nonneg_u64(d, "shape", name);
            if (dim == 0 || dim > static_cast<uint64_t>(INT64_MAX))
                throw std::runtime_error("invalid safetensors shape dimension for: " + name);
            e.shape.push_back(static_cast<int64_t>(dim));
        }
        e.off0 = parse_nonneg_u64(offs->arr[0], "data_offsets[0]", name);
        e.off1 = parse_nonneg_u64(offs->arr[1], "data_offsets[1]", name);
        if (e.off1 < e.off0 || e.off1 > payload_size)
            throw std::runtime_error("out-of-bounds safetensors offsets for: " + name);
        entries[name] = std::move(e);
    }

    auto has = [&](const std::string& k) { return entries.find(k) != entries.end(); };
    auto read_raw = [&](const StEntry& e, size_t expected_bytes, const std::string& k) -> std::vector<uint8_t> {
        const uint64_t nb = e.off1 - e.off0;
        if (nb != static_cast<uint64_t>(expected_bytes))
            throw std::runtime_error("bad " + e.dtype + " byte size: " + k);
        std::vector<uint8_t> buf(expected_bytes);
        sf.seekg((std::streamoff) (data_base + e.off0), std::ios::beg);
        sf.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) expected_bytes);
        if (!sf) throw std::runtime_error("failed reading safetensors payload");
        return buf;
    };

    const int64_t hc_dim = (int64_t) out.cfg.hc_count * out.cfg.hidden_size;

    auto read_f32 = [&](const std::string& k, int64_t expected_elems) -> std::vector<float> {
        auto it = entries.find(k);
        if (it == entries.end()) throw std::runtime_error("missing required loop adapter tensor: " + k);
        const StEntry& e = it->second;
        if (e.shape.empty()) throw std::runtime_error("empty shape for tensor: " + k);
        int64_t ne = 1;
        for (int64_t d : e.shape) {
            if (d <= 0 || ne > INT64_MAX / d)
                throw std::runtime_error("overflow or invalid shape for tensor: " + k);
            ne *= d;
        }
        if (ne != expected_elems)
            throw std::runtime_error("tensor '" + k + "' element count mismatch: expected " +
                                     std::to_string(expected_elems) + ", got " + std::to_string(ne));
        std::vector<float> v((size_t) ne);
        if (e.dtype == "F32") {
            const auto raw = read_raw(e, (size_t) ne * 4, k);
            std::memcpy(v.data(), raw.data(), raw.size());
        } else if (e.dtype == "BF16") {
            const auto raw = read_raw(e, (size_t) ne * 2, k);
            for (int64_t i = 0; i < ne; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, raw.data() + (size_t) i * 2, 2);
                v[(size_t) i] = bf16_to_f32_scalar(b);
            }
        } else if (e.dtype == "F16") {
            const auto raw = read_raw(e, (size_t) ne * 2, k);
            for (int64_t i = 0; i < ne; ++i) {
                uint16_t h = 0;
                std::memcpy(&h, raw.data() + (size_t) i * 2, 2);
                v[(size_t) i] = f16_to_f32_scalar(h);
            }
        } else {
            throw std::runtime_error("unsupported dtype '" + e.dtype + "' for tensor: " + k);
        }
        return v;
    };

    // Reads a 2D tensor [rows_file, cols_file] and returns transposed [cols_file, rows_file] in BF16.
    auto read_bf16_t = [&](const std::string& k, int64_t rows_file, int64_t cols_file) -> std::vector<uint16_t> {
        auto it = entries.find(k);
        if (it == entries.end()) throw std::runtime_error("missing required loop adapter tensor: " + k);
        const StEntry& e = it->second;
        if (rows_file <= 0 || cols_file <= 0 || rows_file > INT64_MAX / cols_file)
            throw std::runtime_error("invalid matrix dimensions for tensor: " + k);
        if (e.shape.size() != 2 || e.shape[0] != rows_file || e.shape[1] != cols_file) {
            throw std::runtime_error("tensor '" + k + "' shape mismatch: expected [" + std::to_string(rows_file) +
                                     ", " + std::to_string(cols_file) + "]");
        }
        const int64_t ne = rows_file * cols_file;
        std::vector<uint16_t> dst((size_t) ne);
        if (e.dtype == "BF16") {
            const auto raw = read_raw(e, (size_t) ne * 2, k);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t r = 0; r < rows_file; ++r) {
                for (int64_t c = 0; c < cols_file; ++c) {
                    dst[(size_t) (c * rows_file + r)] = src[(size_t) (r * cols_file + c)];
                }
            }
        } else if (e.dtype == "F32") {
            const auto raw = read_raw(e, (size_t) ne * 4, k);
            const float* src = reinterpret_cast<const float*>(raw.data());
            for (int64_t r = 0; r < rows_file; ++r) {
                for (int64_t c = 0; c < cols_file; ++c) {
                    dst[(size_t) (c * rows_file + r)] = f32_to_bf16_rne(src[(size_t) (r * cols_file + c)]);
                }
            }
        } else if (e.dtype == "F16") {
            const auto raw = read_raw(e, (size_t) ne * 2, k);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (int64_t r = 0; r < rows_file; ++r) {
                for (int64_t c = 0; c < cols_file; ++c) {
                    dst[(size_t) (c * rows_file + r)] = f32_to_bf16_rne(f16_to_f32_scalar(src[(size_t) (r * cols_file + c)]));
                }
            }
        } else {
            throw std::runtime_error("unsupported matrix dtype '" + e.dtype + "' for tensor: " + k);
        }
        return dst;
    };

    if (out.cfg.num_passes <= 1) {
        // T=1 stock control: still validate entry_a_t shape so a corrupt file fails loudly.
        if (auto it = entries.find("workspace_entry.entry_a_t"); it != entries.end() && it->second.shape.size() == 2) {
            out.cfg.entry_rank = (int) it->second.shape[1];
        }
        return out;
    }

    // Infer entry_rank from workspace_entry.entry_a_t [2 * S, entry_rank].
    {
        auto it = entries.find("workspace_entry.entry_a_t");
        if (it == entries.end() || it->second.shape.size() != 2 || it->second.shape[0] != 2 * hc_dim)
            throw std::runtime_error("missing or bad workspace_entry.entry_a_t (expected [2*hc*D, rank])");
        const int64_t er = it->second.shape[1];
        if (er <= 0 || er > 65536) throw std::runtime_error("invalid workspace_entry rank");
        out.cfg.entry_rank = (int) er;
    }

    out.entry_norm_s = read_f32("workspace_entry.norm_s.weight", hc_dim);
    out.entry_norm_a = read_f32("workspace_entry.norm_a.weight", hc_dim);
    for (float& x : out.entry_norm_s) x = 1.0f + x;
    for (float& x : out.entry_norm_a) x = 1.0f + x;
    out.entry_a_bf16 = read_bf16_t("workspace_entry.entry_a_t", 2 * hc_dim, out.cfg.entry_rank);
    out.entry_b_bf16 = read_bf16_t("workspace_entry.entry_b_t", out.cfg.entry_rank, hc_dim);

    // Load shared mixer weights for each mixer layer.
    out.mixers.resize(out.cfg.mixer_layers.size());
    for (size_t mi = 0; mi < out.cfg.mixer_layers.size(); ++mi) {
        const int lid = out.cfg.mixer_layers[mi];
        const std::string pfx = "mixer." + std::to_string(lid) + ".";
        auto it = entries.find(pfx + "mix_a_t");
        if (it == entries.end() || it->second.shape.size() != 2 || it->second.shape[0] != hc_dim)
            throw std::runtime_error("missing or bad " + pfx + "mix_a_t (expected [hc*D, rank])");
        const int64_t r64 = it->second.shape[1];
        if (r64 <= 0 || r64 > 65536) throw std::runtime_error("invalid mixer rank at layer " + std::to_string(lid));
        const int r = (int) r64;
        if (out.cfg.mixer_rank == 0) out.cfg.mixer_rank = r;
        else if (out.cfg.mixer_rank != r)
            throw std::runtime_error("inconsistent mixer ranks across layers");

        auto& M = out.mixers[mi];
        M.layer_id = lid;
        M.norm = read_f32(pfx + "norm.weight", hc_dim);
        for (float& x : M.norm) x = 1.0f + x;
        M.mix_a_bf16 = read_bf16_t(pfx + "mix_a_t", hc_dim, r);
        M.mix_b_bf16 = read_bf16_t(pfx + "mix_b_t", r, hc_dim);
    }

    // Load per-pass gates for extra passes p = 1 .. num_passes - 1.
    out.passes.resize((size_t) (out.cfg.num_passes - 1));
    for (int p = 1; p < out.cfg.num_passes; ++p) {
        auto& PG = out.passes[(size_t) (p - 1)];
        const std::string pp = "pass." + std::to_string(p) + ".";
        PG.gs_tanh = read_f32(pp + "workspace_entry.gs_tanh", hc_dim);
        if (out.cfg.delta_rms_match) {
            if (has(pp + "workspace_entry.gm_tanh")) {
                PG.gm_eff = read_f32(pp + "workspace_entry.gm_tanh", hc_dim);
            } else if (out.cfg.sushi_compat) {
                PG.gm_eff = read_f32(pp + "workspace_entry.gm", hc_dim);
            } else {
                PG.gm_eff = read_f32(pp + "workspace_entry.gm", hc_dim);
                for (float& x : PG.gm_eff) x = std::tanh(x);
            }
        } else {
            PG.gm_eff = read_f32(pp + "workspace_entry.gm", hc_dim);
        }

        PG.mixer_gates.resize(out.cfg.mixer_layers.size());
        for (size_t mi = 0; mi < out.cfg.mixer_layers.size(); ++mi) {
            const int lid = out.cfg.mixer_layers[mi];
            const std::string mp = pp + "mixer." + std::to_string(lid) + ".";
            auto& MG = PG.mixer_gates[mi];
            if (out.cfg.delta_rms_match) {
                if (has(mp + "gamma_tanh")) {
                    MG.gamma_eff = read_f32(mp + "gamma_tanh", hc_dim);
                } else if (out.cfg.sushi_compat) {
                    MG.gamma_eff = read_f32(mp + "gamma", hc_dim);
                } else {
                    MG.gamma_eff = read_f32(mp + "gamma", hc_dim);
                    for (float& x : MG.gamma_eff) x = std::tanh(x);
                }
                if (has(mp + "one_plus_dkappa_tanh")) {
                    MG.one_plus_dkappa_eff = read_f32(mp + "one_plus_dkappa_tanh", hc_dim);
                } else if (out.cfg.sushi_compat) {
                    MG.one_plus_dkappa_eff = read_f32(mp + "one_plus_dkappa", hc_dim);
                } else {
                    MG.one_plus_dkappa_eff = read_f32(mp + "one_plus_dkappa", hc_dim);
                    for (float& x : MG.one_plus_dkappa_eff) x = 1.0f + std::tanh(x - 1.0f);
                }
            } else {
                MG.gamma_eff = read_f32(mp + "gamma", hc_dim);
                MG.one_plus_dkappa_eff = read_f32(mp + "one_plus_dkappa", hc_dim);
            }
        }
    }

    return out;
}

}  // namespace strata::poly
