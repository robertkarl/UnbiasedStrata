// src/poly/inkling2_kvq4_test.cu - Inkling 2's Q4_0 attention caches (--kv q4_0): the stores' codes and scales
// against the host's rule (a block's scale its largest magnitude over 8, a code round(x / scale) + 8 clamped to
// 0..15, byte j of a block value j's code in its low nibble and value j + 16's in its high, as ggml's block_q4_0),
// and every reader of them against a double attention over the dequantized rows on the host: ink_attend() (a decoded
// token and a window's few) and ink_attend_batch() (the flash kernel, Ampere on), full and windowed with a ring.
// attend_batch() has no Q4_0 reader: the engine sends a Q4_0 cache's prompt batches to ink_attend_batch() only.
//
// usage: poly_inkling2_kvq4_test   (exit 0: codes equal, readers within their tolerances)
#include "inkling2_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

constexpr int kHead = 24, kKv = 8, kDim = 128, kRel = 16, kExtent = 96, kKeys = 2304, kWindow = 512;
constexpr int kRing = kWindow + 512;   // the engine's ring: the window and a batch's rows
constexpr float kEps = 1e-6f;

int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

template <typename T> std::vector<T> download(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

float half_f(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}

uint16_t f_half(float f) {
    const __half x = __float2half(f);
    uint16_t h;
    std::memcpy(&h, &x, 2);
    return h;
}

const size_t kRow = ink_kvq4_row(kKv, kDim), kCodes = (size_t) kKv * kDim, kCodeBytes = kCodes / 2;

// A cache of `cells` rows: rows of raw values through ink_clips()' head RMS (so as V is stored), into cells
// pos + t (mod ring).  Returns the normed values the store read, as the card left them.
std::vector<float> store(uint8_t* cache, const std::vector<float>& raw, long long pos, int rows, int ring) {
    float* x = upload(raw);
    InkClips c;
    c.x[2] = x;
    c.dim[2] = kDim;
    c.heads[2] = kKv;
    c.rms[2] = true;
    c.eps = kEps;
    c.pos = pos;
    c.rows = rows;
    c.cache[2] = (uint16_t*) cache;
    c.ring = ring;
    c.kvq4 = true;
    ink_clips(c, nullptr);
    ck(cudaDeviceSynchronize(), "ink_clips");
    std::vector<float> normed = download(x, raw.size());
    (void) cudaFree(x);
    return normed;
}

// The host's Q4_0 rule for a row: 16 code bytes a block of 32, then a half scale a block
void quantize_row(const float* x, uint8_t* codes, uint16_t* scales) {
    for (size_t b = 0; b < kCodes / 32; ++b) {
        float a = 0.0f;
        for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(x[b * 32 + i]));
        const float d = a / 8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        int q[32];
        for (int i = 0; i < 32; ++i) q[i] = std::min(15, std::max(0, (int) std::roundf(x[b * 32 + i] * id) + 8));
        for (int j = 0; j < 16; ++j) codes[b * 16 + j] = (uint8_t) (q[j] | (q[j + 16] << 4));
        scales[b] = f_half(d);
    }
}

float code_of(const uint8_t* blk, int p) {
    const int b = blk[p & 15];
    return (float) ((p < 16 ? b & 15 : b >> 4) - 8);
}

// The cache's rows as the host makes them from `normed` (row t to cell (pos + t) mod ring), compared byte for byte;
// returns the dequantized floats a cell.
std::vector<float> check_store(const char* name, const uint8_t* dcache, const std::vector<float>& normed,
                               long long pos, int rows, int cells, int ring) {
    const std::vector<uint8_t> got = download(dcache, (size_t) cells * kRow);
    std::vector<uint8_t> want(got.size(), 0);
    for (int t = 0; t < rows; ++t) {
        const long long cell = ring > 0 ? (pos + t) % ring : pos + t;
        uint8_t* r = want.data() + (size_t) cell * kRow;
        quantize_row(normed.data() + (size_t) t * kCodes, r, (uint16_t*) (r + kCodeBytes));
    }
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
    std::printf("%-34s %zu of %zu bytes differ  %s\n", name, bad, got.size(), bad ? "FAIL" : "ok");
    failures += bad != 0;
    std::vector<float> deq((size_t) cells * kCodes);
    for (int cell = 0; cell < cells; ++cell) {
        const uint8_t* r = got.data() + (size_t) cell * kRow;
        const uint16_t* sc = (const uint16_t*) (r + kCodeBytes);
        for (size_t i = 0; i < kCodes; ++i)
            deq[(size_t) cell * kCodes + i] = code_of(r + (i >> 5 << 4), (int) (i & 31)) * half_f(sc[i / 32]);
    }
    return deq;
}

// How far the Q4_0 rows are from the values stored: a sanity bound on the format itself, not a reader's error
void check_rounding(const char* name, const std::vector<float>& normed, const std::vector<float>& deq) {
    double se = 0.0, sw = 0.0;
    for (size_t i = 0; i < normed.size(); ++i) {
        const double e = (double) deq[i] - normed[i];
        se += e * e;
        sw += (double) normed[i] * normed[i];
    }
    const double rel = std::sqrt(se / std::max(sw, 1e-30));
    const bool ok = rel < 0.15 && std::isfinite(rel);
    std::printf("%-34s rel rms %.3e (under 0.15)  %s\n", name, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}

struct Case {
    std::vector<float> q, r, sink, bias;
    float scale = 1.0f / std::sqrt((float) kDim);
};

// The attention of `rows` tokens from pos in double over the dequantized cells (key cell p or p mod ring).
std::vector<float> reference(const Case& c, const std::vector<float>& k, const std::vector<float>& v, long long pos,
                             int rows, int window, int ring) {
    std::vector<float> out((size_t) rows * kHead * kDim);
    const int per = kHead / kKv;
    std::vector<double> s, acc(kDim);
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < kHead; ++h) {
            const long long p = pos + t, lo = window > 0 ? std::max(0LL, p - window + 1) : 0;
            const float* q = c.q.data() + ((size_t) t * kHead + h) * kDim;
            const float* r = c.r.data() + ((size_t) t * kHead + h) * kRel;
            s.assign((size_t) (p - lo + 1), 0.0);
            double m = 0.0;
            for (long long j = lo; j <= p; ++j) {
                const long long cell = ring > 0 ? j % ring : j;
                const float* key = k.data() + (size_t) cell * kCodes + (size_t) (h / per) * kDim;
                double d = 0.0;
                for (int i = 0; i < kDim; ++i) d += (double) q[i] * c.scale * key[i];
                if (p - j < kExtent)
                    for (int i = 0; i < kRel; ++i) d += (double) r[i] * c.bias[(size_t) (p - j) * kRel + i];
                d -= c.sink[(size_t) t * kHead + h];
                s[(size_t) (j - lo)] = d;
                m = std::max(m, d);
            }
            double sum = std::exp(-m);
            std::fill(acc.begin(), acc.end(), 0.0);
            for (long long j = lo; j <= p; ++j) {
                const long long cell = ring > 0 ? j % ring : j;
                const float* val = v.data() + (size_t) cell * kCodes + (size_t) (h / per) * kDim;
                const double w = std::exp(s[(size_t) (j - lo)] - m);
                sum += w;
                for (int i = 0; i < kDim; ++i) acc[i] += w * val[i];
            }
            for (int i = 0; i < kDim; ++i) out[((size_t) t * kHead + h) * kDim + i] = (float) (acc[i] / sum);
        }
    return out;
}

void compare(const char* name, const std::vector<float>& got, const std::vector<float>& want, double tol) {
    double se = 0.0, sw = 0.0, worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = (double) got[i] - want[i];
        se += e * e;
        sw += (double) want[i] * want[i];
        worst = std::max(worst, std::fabs(e));
    }
    const double rel = std::sqrt(se / std::max(sw, 1e-30));
    const bool ok = rel <= tol && std::isfinite(rel);
    std::printf("%-34s rel rms %.3e (tol %.0e), max abs %.3e  %s\n", name, rel, tol, worst, ok ? "ok" : "FAIL");
    failures += !ok;
}

struct Dev {
    float *q, *r, *sink, *bias, *out, *score;
    size_t score_n;
};

InkAttn attn_of(const Dev& d, const uint8_t* keys, const uint8_t* vals, long long pos, int rows, int window, int ring,
                const Case& c) {
    InkAttn a;
    a.q = d.q;
    a.r = d.r;
    a.sink = d.sink;
    a.keys = (const uint16_t*) keys;
    a.vals = (const uint16_t*) vals;
    a.rel_bias = d.bias;
    a.out = d.out;
    a.score = d.score;
    a.score_n = d.score_n;
    a.pos = pos;
    a.rows = rows;
    a.n_head = kHead;
    a.n_kv = kKv;
    a.dim = kDim;
    a.n_rel = kRel;
    a.extent = kExtent;
    a.window = window;
    a.ring = ring;
    a.scale = c.scale;
    a.kvq4 = true;
    return a;
}

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.05f, 4.0f);
    // raw rows whose 32-value blocks differ in size, a few with one large value, so that the scales spread
    const auto raw_rows = [&](int rows) {
        std::vector<float> x((size_t) rows * kCodes);
        for (size_t b = 0; b < x.size() / 32; ++b) {
            const float s = ud(rng);
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = s * nd(rng);
            if (b % 7 == 0) x[b * 32 + b % 32] *= 9.0f;
        }
        return x;
    };

    // full caches: every cell; window caches: a ring of kRing cells holding the last kRing positions
    uint8_t *kf, *vf, *kr, *vr;
    ck(cudaMalloc(&kf, (size_t) kKeys * kRow), "cudaMalloc");
    ck(cudaMalloc(&vf, (size_t) kKeys * kRow), "cudaMalloc");
    ck(cudaMalloc(&kr, (size_t) kRing * kRow), "cudaMalloc");
    ck(cudaMalloc(&vr, (size_t) kRing * kRow), "cudaMalloc");
    const std::vector<float> nk = store(kf, raw_rows(kKeys), 0, kKeys, 0);
    const std::vector<float> nv = store(vf, raw_rows(kKeys), 0, kKeys, 0);
    const std::vector<float> dk = check_store("store, full", kf, nk, 0, kKeys, kKeys, 0);
    const std::vector<float> dv = check_store("store, full (values)", vf, nv, 0, kKeys, kKeys, 0);
    check_rounding("q4_0 rounding of the rows", nk, dk);
    const long long rpos = kKeys - kRing;
    const std::vector<float> nkr = store(kr, raw_rows(kRing), rpos, kRing, kRing);
    const std::vector<float> nvr = store(vr, raw_rows(kRing), rpos, kRing, kRing);
    const std::vector<float> dkr = check_store("store, ring", kr, nkr, rpos, kRing, kRing, kRing);
    const std::vector<float> dvr = check_store("store, ring (values)", vr, nvr, rpos, kRing, kRing, kRing);

    constexpr int kRows = 512;   // a prompt batch's tokens, the last kRows positions
    Case c;
    c.q.resize((size_t) kRows * kHead * kDim);
    c.r.resize((size_t) kRows * kHead * kRel);
    c.sink.resize((size_t) kRows * kHead);
    c.bias.resize((size_t) kExtent * kRel);
    for (float& x : c.q) x = 1.5f * nd(rng);
    for (float& x : c.r) x = nd(rng);
    for (float& x : c.sink) x = 0.5f * nd(rng);
    for (float& x : c.bias) x = 0.3f * nd(rng);
    Dev d;
    d.q = upload(c.q);
    d.r = upload(c.r);
    d.sink = upload(c.sink);
    d.bias = upload(c.bias);
    ck(cudaMalloc(&d.out, c.q.size() * sizeof(float)), "cudaMalloc");
    d.score_n = std::max(size_t(16) << 20, ink_attend_floats(kHead, kKv, kDim, kKeys));
    ck(cudaMalloc(&d.score, d.score_n * sizeof(float)), "cudaMalloc");
    const size_t heads = (size_t) kRows * kHead * kDim;

    // a decoded token and a window's few: ink_attend()
    for (int rows : {1, 4}) {
        const long long pos = kKeys - rows;
        const size_t q0 = (size_t) (kRows - rows);   // the case's last `rows` tokens
        Dev dt = d;
        dt.q = d.q + q0 * kHead * kDim, dt.r = d.r + q0 * kHead * kRel, dt.sink = d.sink + q0 * kHead;
        Case ct;
        ct.q.assign(c.q.begin() + (long) (q0 * kHead * kDim), c.q.end());
        ct.r.assign(c.r.begin() + (long) (q0 * kHead * kRel), c.r.end());
        ct.sink.assign(c.sink.begin() + (long) (q0 * kHead), c.sink.end());
        ct.bias = c.bias;
        char name[64];
        ink_attend(attn_of(dt, kf, vf, pos, rows, 0, 0, ct), nullptr);
        ck(cudaDeviceSynchronize(), "ink_attend");
        std::snprintf(name, sizeof name, "ink_attend, full, %d rows", rows);
        compare(name, download(d.out, (size_t) rows * kHead * kDim), reference(ct, dk, dv, pos, rows, 0, 0), 1e-5);
        ink_attend(attn_of(dt, kr, vr, pos, rows, kWindow, kRing, ct), nullptr);
        ck(cudaDeviceSynchronize(), "ink_attend");
        std::snprintf(name, sizeof name, "ink_attend, window, %d rows", rows);
        compare(name, download(d.out, (size_t) rows * kHead * kDim),
                reference(ct, dkr, dvr, pos, rows, kWindow, kRing), 1e-5);
    }

    // a prompt batch: the flash kernel (queries and weights as halves), where it runs
    const long long pos = kKeys - kRows;
    if (ink_attend_batch(attn_of(d, kf, vf, pos, kRows, 0, 0, c), nullptr)) {
        ck(cudaDeviceSynchronize(), "ink_attend_batch");
        compare("ink_attend_batch, full", download(d.out, heads), reference(c, dk, dv, pos, kRows, 0, 0), 1e-2);
        ink_attend_batch(attn_of(d, kr, vr, pos, kRows, kWindow, kRing, c), nullptr);
        ck(cudaDeviceSynchronize(), "ink_attend_batch");
        compare("ink_attend_batch, window", download(d.out, heads),
                reference(c, dkr, dvr, pos, kRows, kWindow, kRing), 1e-2);
    } else {
        std::printf("%-34s not on this card (Ampere on)\n", "ink_attend_batch");
    }
    std::printf("%s: %d failed\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
