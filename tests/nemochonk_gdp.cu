// nvcc -std=c++17 -O3 -use_fast_math -arch=sm_86 tests/nemochonk_gdp.cu -o gdp-test
#include "../src/nemochonk/gdp.cuh"
#ifdef CHONK_COMPARE_GGML
#include "ggml-cuda/gated_delta_net.cu"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int D = 128, H = 24, N = 3*D*H, S = D*D*H;
using Vec = std::vector<float>;

static float * upload(const Vec & x) {
    float * p;
    CHECK(cudaMalloc(&p, x.size()*sizeof(float)));
    CHECK(cudaMemcpy(p, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice));
    return p;
}

template<int threads, int lanes = 8>
static void run(const Vec & q, const Vec & k, const Vec & v, const Vec & g,
                const Vec & beta, const Vec & initial, const Vec & expected) {
    float * dq = upload(q), * dk = upload(k), * dv = upload(v), * dg = upload(g);
    float * db = upload(beta), * ds = upload(initial), * result = upload(Vec(N+S, NAN));
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&]() {
#ifdef CHONK_COMPARE_GGML
        if constexpr (threads == 0) {
            // Same launch geometry as the generic 128-wide F32 kernel on a 3090 Ti.
            gated_delta_net_cuda<float,128,false,false><<<dim3(H,1,8),dim3(32,4),0,stream>>>(
                dq, dk, dv, dg, db, ds, result, result+N, H, 3, 1,
                D, H*D, N, D, H*D, N, 1, H, 3*H, init_fastdiv_values(H),
                init_fastdiv_values(1), 1.0f/sqrtf(128.0f), S, 1, {});
        } else
#endif
        chonk::gdp3<threads,lanes><<<64*H*lanes/threads,threads,0,stream>>>(dq, dk, dv, dg, db, ds, result, result+N);
    };
    launch();
    CHECK(cudaStreamSynchronize(stream));
    Vec actual(N+S);
    CHECK(cudaMemcpy(actual.data(), result, actual.size()*sizeof(float), cudaMemcpyDeviceToHost));
    float error = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) exit(2);
        error = std::max(error, std::abs(actual[i] - expected[i]));
    }
    if (error > 2e-5f) { fprintf(stderr, "max error %g\n", error); exit(3); }
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    // Replay groups of launches to avoid timing host scheduling gaps on a VM.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 100; ++i) launch();
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < 20; ++i) CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaEventRecord(stop, stream));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    if (threads == 0) printf("ggml baseline");
    else printf("%d lanes %d threads", lanes, threads);
    printf(", max absolute error %g, %.3f us/call\n", error, ms/2);
    for (auto p : {dq,dk,dv,dg,db,ds,result}) CHECK(cudaFree(p));
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
}

int main() {
    Vec q(N), k(N), v(N), g(3*H), beta(3*H), state(S), expected(N+S);
    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dist(-.15f, .15f);
    for (Vec * x : {&q,&k,&v,&state}) for (float & f : *x) f = dist(gen);
    for (float & f : g) f = -std::abs(dist(gen));
    for (float & f : beta) f = 0.5f + dist(gen);
    std::fill_n(q.begin(), 2*D*H, 0);
    std::fill(g.begin()+H, g.end(), 0);
    for (int h = 0; h < H; ++h) {
        std::fill_n(state.begin()+(h*D+64)*D, 64*D, 0);
        for (int t = 0; t < 3; ++t) std::fill_n(v.begin()+(t*H+h)*D+64, 64, 0);
    }
    std::copy(state.begin(), state.end(), expected.begin()+N);
    for (int t = 0; t < 3; ++t) for (int h = 0; h < H; ++h) {
        const int j = t*H + h;
        const double decay = std::exp(double(g[j]));
        for (int c = 0; c < D; ++c) {
            float * col = expected.data()+N+(h*D+c)*D;
            double kv = 0, dot = 0;
            for (int i = 0; i < D; ++i) kv += double(col[i])*k[j*D+i];
            const double delta = (v[j*D+c] - decay*kv)*beta[j];
            for (int i = 0; i < D; ++i) {
                col[i] = decay*col[i] + delta*k[j*D+i];
                dot += double(col[i])*q[j*D+i];
            }
            expected[j*D+c] = dot/std::sqrt(double(D));
        }
    }
#ifdef CHONK_COMPARE_GGML
    run<0>(q,k,v,g,beta,state,expected);
#endif
    run<64>(q,k,v,g,beta,state,expected);
    run<128>(q,k,v,g,beta,state,expected);
    run<64,16>(q,k,v,g,beta,state,expected);
    run<128,16>(q,k,v,g,beta,state,expected);
    run<128,32>(q,k,v,g,beta,state,expected);
    run<256,32>(q,k,v,g,beta,state,expected);
}
