// ballast: hold VRAM so the rest of the card looks like a smaller one.
//   ballast <MiB to leave for everyone else> [device]
// It takes (total - leave) MiB including its own context, prints what is left, and sleeps until killed.
// cudaMemGetInfo in any other process then reports the smaller card's free memory, and an allocation past it
// fails with out-of-memory exactly as it would on that card.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: ballast <MiB left for others> [device]\n"), 2;
    const size_t leave = (size_t) std::atol(argv[1]) << 20;
    if (argc > 2 && cudaSetDevice(std::atoi(argv[2])) != cudaSuccess) return std::fprintf(stderr, "no such device\n"), 1;
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return std::fprintf(stderr, "cudaMemGetInfo failed\n"), 1;
    if (fr <= leave) return std::fprintf(stderr, "only %zu MiB free: nothing to hold\n", fr >> 20), 1;
    size_t want = fr - leave;
    void* p = nullptr;
    // (in pieces: one allocation of the whole size can fail on a fragmented card)
    const size_t piece = (size_t) 256 << 20;
    size_t held = 0;
    while (held < want) {
        const size_t n = want - held < piece ? want - held : piece;
        if (cudaMalloc(&p, n) != cudaSuccess) break;
        cudaMemset(p, 0, n);
        held += n;
    }
    cudaDeviceSynchronize();
    cudaMemGetInfo(&fr, &tot);
    std::printf("ballast: holding %zu MiB, %zu MiB of %zu MiB left free\n", held >> 20, fr >> 20, tot >> 20);
    std::fflush(stdout);
    for (;;) pause();
}
