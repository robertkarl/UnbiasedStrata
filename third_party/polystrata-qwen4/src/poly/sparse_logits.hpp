// src/poly/sparse_logits.hpp - streaming compact sparse Top-K ("STPK" v1) logit trace writer, reader,
// and double-precision logsumexp / tail_mass summarizer (pure C++20, zero GPU dependencies).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

inline constexpr char kSparseMagic[4] = {'S', 'T', 'P', 'K'};
inline constexpr uint32_t kSparseVersion = 1;
inline constexpr uint32_t kSparseHeaderBytes = 64;
inline constexpr uint32_t kSparseFlagSortedLogps = 1u << 0;
inline constexpr uint32_t kSparseFlagTargetStats = 1u << 1;

struct SparseHeader {
    char magic[4] = {'S', 'T', 'P', 'K'};
    uint32_t version = kSparseVersion;
    uint32_t header_bytes = kSparseHeaderBytes;
    uint32_t top_k = 128;
    uint32_t n_vocab = 0;
    uint32_t n_records = 0;
    uint32_t flags = kSparseFlagSortedLogps | kSparseFlagTargetStats;
    uint32_t record_bytes = 0;
    uint64_t eval_start_pos = 0;
    uint8_t reserved[24] = {};
};

struct SparseRecord {
    uint32_t pos = 0;
    int32_t token_id = -1;
    int32_t target_token_id = -1;
    float target_logp = -std::numeric_limits<float>::infinity();
    float logsumexp = -std::numeric_limits<float>::infinity();
    float tail_mass = 0.0f;
    std::vector<int32_t> topk_ids;
    std::vector<float> topk_logps;
};

struct SparseScratch {
    std::vector<int32_t> finite_ids;
};

inline uint32_t sparse_record_bytes(uint32_t top_k) {
    return 24u + 8u * top_k;
}

namespace detail {

inline void put_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = (uint8_t) (v & 0xFFu);
    dst[1] = (uint8_t) ((v >> 8) & 0xFFu);
    dst[2] = (uint8_t) ((v >> 16) & 0xFFu);
    dst[3] = (uint8_t) ((v >> 24) & 0xFFu);
}

inline void put_i32_le(uint8_t* dst, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32_le(dst, u);
}

inline void put_u64_le(uint8_t* dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) dst[i] = (uint8_t) ((v >> (8 * i)) & 0xFFu);
}

inline void put_f32_le(uint8_t* dst, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    put_u32_le(dst, u);
}

inline uint32_t get_u32_le(const uint8_t* src) {
    return (uint32_t) src[0] | ((uint32_t) src[1] << 8) | ((uint32_t) src[2] << 16) | ((uint32_t) src[3] << 24);
}

inline int32_t get_i32_le(const uint8_t* src) {
    const uint32_t u = get_u32_le(src);
    int32_t v = 0;
    std::memcpy(&v, &u, 4);
    return v;
}

inline uint64_t get_u64_le(const uint8_t* src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) src[i] << (8 * i);
    return v;
}

inline float get_f32_le(const uint8_t* src) {
    const uint32_t u = get_u32_le(src);
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

inline void append_json_float(std::string& out, float v) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    char buf[48];
    const int n = std::snprintf(buf, sizeof(buf), "%.9g", (double) v);
    if (n > 0) out.append(buf, (size_t) n);
    else out += "0";
}

}  // namespace detail

/// Summarize one position's logits [0, n_vocab) into `out` in double precision (skipping -INFINITY/NaN slots).
/// Reuses `scratch` and `out`'s vectors so zero heap allocations happen per token after warmup.
inline void summarize_sparse_logits(const float* logits,
                                    int n_vocab,
                                    int top_k,
                                    uint32_t pos,
                                    int32_t token_id,
                                    int32_t target_token_id,
                                    SparseScratch& scratch,
                                    SparseRecord& out) {
    if (!logits || n_vocab <= 0 || top_k <= 0)
        throw std::invalid_argument("summarize_sparse_logits: invalid logits, n_vocab, or top_k");

    out.pos = pos;
    out.token_id = token_id;
    out.target_token_id = target_token_id;
    out.topk_ids.resize((size_t) top_k);
    out.topk_logps.resize((size_t) top_k);

    if (scratch.finite_ids.capacity() < (size_t) n_vocab) scratch.finite_ids.reserve((size_t) n_vocab);
    scratch.finite_ids.clear();

    double max_z = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_vocab; ++i) {
        const float z = logits[i];
        if (!std::isfinite(z)) continue;
        scratch.finite_ids.push_back((int32_t) i);
        if ((double) z > max_z) max_z = (double) z;
    }

    if (scratch.finite_ids.empty()) {
        out.logsumexp = -std::numeric_limits<float>::infinity();
        out.target_logp = -std::numeric_limits<float>::infinity();
        out.tail_mass = 0.0f;
        std::fill(out.topk_ids.begin(), out.topk_ids.end(), -1);
        std::fill(out.topk_logps.begin(), out.topk_logps.end(), -std::numeric_limits<float>::infinity());
        return;
    }

    double sum_exp = 0.0;
    for (const int32_t id : scratch.finite_ids) sum_exp += std::exp((double) logits[id] - max_z);
    const double lse = max_z + std::log(sum_exp);
    out.logsumexp = (float) lse;

    if (target_token_id >= 0 && target_token_id < n_vocab && std::isfinite(logits[target_token_id]))
        out.target_logp = (float) ((double) logits[target_token_id] - lse);
    else
        out.target_logp = -std::numeric_limits<float>::infinity();

    const size_t n_fin = scratch.finite_ids.size();
    const size_t keep = std::min<size_t>((size_t) top_k, n_fin);
    const auto cmp = [logits](int32_t a, int32_t b) {
        const float la = logits[a], lb = logits[b];
        return la > lb || (la == lb && a < b);
    };
    if (keep < n_fin) {
        std::nth_element(scratch.finite_ids.begin(), scratch.finite_ids.begin() + (ptrdiff_t) keep,
                         scratch.finite_ids.end(), cmp);
    }
    std::sort(scratch.finite_ids.begin(), scratch.finite_ids.begin() + (ptrdiff_t) keep, cmp);

    double sum_topk = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const int32_t id = scratch.finite_ids[i];
        const double lp = (double) logits[id] - lse;
        out.topk_ids[i] = id;
        out.topk_logps[i] = (float) lp;
        sum_topk += std::exp(lp);
    }
    for (size_t i = keep; i < (size_t) top_k; ++i) {
        out.topk_ids[i] = -1;
        out.topk_logps[i] = -std::numeric_limits<float>::infinity();
    }
    const double rem = 1.0 - sum_topk;
    out.tail_mass = (float) (rem > 0.0 ? rem : 0.0);
}

inline void format_sparse_record_jsonl(const SparseRecord& rec, std::string& out) {
    out.clear();
    out.reserve(128 + rec.topk_ids.size() * 20);
    out += "{\"pos\":";
    out += std::to_string(rec.pos);
    out += ",\"token_id\":";
    out += std::to_string(rec.token_id);
    out += ",\"target_token_id\":";
    out += std::to_string(rec.target_token_id);
    out += ",\"target_logp\":";
    detail::append_json_float(out, rec.target_logp);
    out += ",\"logsumexp\":";
    detail::append_json_float(out, rec.logsumexp);
    out += ",\"tail_mass\":";
    detail::append_json_float(out, rec.tail_mass);
    out += ",\"topk_ids\":[";
    for (size_t i = 0; i < rec.topk_ids.size(); ++i) {
        if (i) out += ',';
        out += std::to_string(rec.topk_ids[i]);
    }
    out += "],\"topk_logps\":[";
    for (size_t i = 0; i < rec.topk_logps.size(); ++i) {
        if (i) out += ',';
        detail::append_json_float(out, rec.topk_logps[i]);
    }
    out += "]}\n";
}

inline std::string format_sparse_record_jsonl(const SparseRecord& rec) {
    std::string s;
    format_sparse_record_jsonl(rec, s);
    return s;
}

class SparseWriter {
public:
    SparseWriter() = default;
    ~SparseWriter() {
        if (f_) {
            try {
                close();
            } catch (...) {
                std::fclose(f_);
                f_ = nullptr;
            }
        }
    }
    SparseWriter(const SparseWriter&) = delete;
    SparseWriter& operator=(const SparseWriter&) = delete;

    void open(const std::string& path,
              uint32_t top_k,
              uint32_t n_vocab,
              uint64_t eval_start_pos = 0,
              uint32_t flags = kSparseFlagSortedLogps | kSparseFlagTargetStats) {
        close();
        if (top_k == 0 || n_vocab == 0)
            throw std::invalid_argument("SparseWriter::open: top_k and n_vocab must be > 0");
        path_ = path;
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) throw std::runtime_error("cannot write " + path);

        header_ = SparseHeader{};
        header_.top_k = top_k;
        header_.n_vocab = n_vocab;
        header_.n_records = 0;
        header_.flags = flags;
        header_.record_bytes = sparse_record_bytes(top_k);
        header_.eval_start_pos = eval_start_pos;

        uint8_t hbuf[kSparseHeaderBytes] = {};
        std::memcpy(hbuf, kSparseMagic, 4);
        detail::put_u32_le(hbuf + 4, header_.version);
        detail::put_u32_le(hbuf + 8, header_.header_bytes);
        detail::put_u32_le(hbuf + 12, header_.top_k);
        detail::put_u32_le(hbuf + 16, header_.n_vocab);
        detail::put_u32_le(hbuf + 20, header_.n_records);
        detail::put_u32_le(hbuf + 24, header_.flags);
        detail::put_u32_le(hbuf + 28, header_.record_bytes);
        detail::put_u64_le(hbuf + 32, header_.eval_start_pos);
        if (std::fwrite(hbuf, 1, kSparseHeaderBytes, f_) != kSparseHeaderBytes) {
            std::fclose(f_);
            f_ = nullptr;
            throw std::runtime_error("cannot write header to " + path_);
        }
        row_buf_.resize(header_.record_bytes);
    }

    void write(const SparseRecord& rec) {
        if (!f_) throw std::logic_error("SparseWriter::write: file not open");
        if (rec.topk_ids.size() != header_.top_k || rec.topk_logps.size() != header_.top_k)
            throw std::invalid_argument("SparseWriter::write: top_k mismatch");
        uint8_t* p = row_buf_.data();
        detail::put_u32_le(p + 0, rec.pos);
        detail::put_i32_le(p + 4, rec.token_id);
        detail::put_i32_le(p + 8, rec.target_token_id);
        detail::put_f32_le(p + 12, rec.target_logp);
        detail::put_f32_le(p + 16, rec.logsumexp);
        detail::put_f32_le(p + 20, rec.tail_mass);
        uint8_t* ids_p = p + 24;
        uint8_t* logps_p = ids_p + (size_t) header_.top_k * 4;
        for (uint32_t k = 0; k < header_.top_k; ++k) {
            detail::put_i32_le(ids_p + (size_t) k * 4, rec.topk_ids[k]);
            detail::put_f32_le(logps_p + (size_t) k * 4, rec.topk_logps[k]);
        }
        if (std::fwrite(p, 1, row_buf_.size(), f_) != row_buf_.size())
            throw std::runtime_error("cannot write record to " + path_);
        ++header_.n_records;
    }

    void close() {
        if (!f_) return;
        FILE* f = f_;
        f_ = nullptr;
        if (std::fflush(f) != 0) {
            std::fclose(f);
            throw std::runtime_error("cannot flush " + path_);
        }
        if (std::fseek(f, 20, SEEK_SET) == 0) {
            uint8_t nbuf[4];
            detail::put_u32_le(nbuf, header_.n_records);
            if (std::fwrite(nbuf, 1, 4, f) != 4) {
                std::fclose(f);
                throw std::runtime_error("cannot patch n_records in " + path_);
            }
        }
        if (std::fclose(f) != 0) throw std::runtime_error("cannot close " + path_);
    }

    const SparseHeader& header() const { return header_; }

private:
    FILE* f_ = nullptr;
    std::string path_;
    SparseHeader header_{};
    std::vector<uint8_t> row_buf_;
};

class SparseReader {
public:
    SparseReader() = default;
    ~SparseReader() { close(); }
    SparseReader(const SparseReader&) = delete;
    SparseReader& operator=(const SparseReader&) = delete;

    void open(const std::string& path) {
        close();
        path_ = path;
        f_ = std::fopen(path.c_str(), "rb");
        if (!f_) throw std::runtime_error("cannot read " + path);
        uint8_t hbuf[kSparseHeaderBytes];
        if (std::fread(hbuf, 1, kSparseHeaderBytes, f_) != kSparseHeaderBytes) {
            close();
            throw std::runtime_error("truncated STPK header in " + path);
        }
        if (std::memcmp(hbuf, kSparseMagic, 4) != 0) {
            close();
            throw std::runtime_error("invalid STPK magic in " + path);
        }
        std::memcpy(header_.magic, hbuf, 4);
        header_.version = detail::get_u32_le(hbuf + 4);
        header_.header_bytes = detail::get_u32_le(hbuf + 8);
        header_.top_k = detail::get_u32_le(hbuf + 12);
        header_.n_vocab = detail::get_u32_le(hbuf + 16);
        header_.n_records = detail::get_u32_le(hbuf + 20);
        header_.flags = detail::get_u32_le(hbuf + 24);
        header_.record_bytes = detail::get_u32_le(hbuf + 28);
        header_.eval_start_pos = detail::get_u64_le(hbuf + 32);
        std::memcpy(header_.reserved, hbuf + 40, 24);

        if (header_.version != kSparseVersion || header_.header_bytes < kSparseHeaderBytes ||
            header_.top_k == 0 || header_.n_vocab == 0 ||
            header_.record_bytes != sparse_record_bytes(header_.top_k)) {
            close();
            throw std::runtime_error("invalid STPK header fields in " + path);
        }
        if (header_.header_bytes > kSparseHeaderBytes) {
            if (std::fseek(f_, (long) header_.header_bytes, SEEK_SET) != 0) {
                close();
                throw std::runtime_error("cannot seek past STPK header in " + path);
            }
        }
        row_buf_.resize(header_.record_bytes);
    }

    bool read_next(SparseRecord& out) {
        if (!f_) return false;
        const size_t n = std::fread(row_buf_.data(), 1, row_buf_.size(), f_);
        if (n == 0) return false;
        if (n != row_buf_.size()) throw std::runtime_error("truncated STPK record in " + path_);

        const uint8_t* p = row_buf_.data();
        out.pos = detail::get_u32_le(p + 0);
        out.token_id = detail::get_i32_le(p + 4);
        out.target_token_id = detail::get_i32_le(p + 8);
        out.target_logp = detail::get_f32_le(p + 12);
        out.logsumexp = detail::get_f32_le(p + 16);
        out.tail_mass = detail::get_f32_le(p + 20);
        out.topk_ids.resize(header_.top_k);
        out.topk_logps.resize(header_.top_k);
        const uint8_t* ids_p = p + 24;
        const uint8_t* logps_p = ids_p + (size_t) header_.top_k * 4;
        for (uint32_t k = 0; k < header_.top_k; ++k) {
            out.topk_ids[k] = detail::get_i32_le(ids_p + (size_t) k * 4);
            out.topk_logps[k] = detail::get_f32_le(logps_p + (size_t) k * 4);
        }
        return true;
    }

    void close() {
        if (f_) {
            std::fclose(f_);
            f_ = nullptr;
        }
    }

    const SparseHeader& header() const { return header_; }

private:
    FILE* f_ = nullptr;
    std::string path_;
    SparseHeader header_{};
    std::vector<uint8_t> row_buf_;
};

}  // namespace strata::poly
