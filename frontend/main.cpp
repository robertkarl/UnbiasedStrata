// UnbiasedStrata: the front end's program. Mirrors llama.cpp's tools/server/server.cpp without router mode, MCP,
// server-side tools, the web UI and model downloads.
//
//   unbiased-strata --engine build/bin/strata-poly -m model.gguf [llama-server options] -- <engine options>
//
// Options before `--` are llama-server's (common_params_parse): -m/--model gives the GGUF the vocabulary and chat
// template are read from, --host/--port/--api-key/--threads-http the listener, --temp/--top-k/... the sampling
// defaults, --reasoning-format/--chat-template-kwargs/--jinja the chat handling. Options after `--` go to the engine
// as they are; `--serve` is added. The engine's READY line gives the context size.

#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <filesystem>
#endif

#include "strata_context.hpp"

#include "arg.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "server-common.h"
#include "server-stream.h"

#include <atomic>
#include <clocale>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

std::atomic<bool> shutdown_requested{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void signal_handler(int) {
    if (shutdown_requested.exchange(true)) {
        std::_Exit(1);
    }
}

void usage() {
    std::fprintf(stderr,
        "usage: unbiased-strata --engine <strata|strata-poly|strata-poly-qwen4|strata-hy4|strata-ik2|strata-inkling|path> -m <model> [llama-server options] -- <engine options>\n"
        "\n"
        "  --engine PATH          the engine binary; a bare name is looked up beside this program\n"
        "  -m, --model FILE       vocabulary and chat template from a GGUF or a Hy4 or Inkling .strata text checkpoint\n"
        "  --host, --port, --api-key, --threads-http, --temp, --top-k, --top-p, --min-p, --reasoning-format,\n"
        "  --chat-template-kwargs, --alias ...   llama-server options (see llama-server --help)\n"
        "  --mmproj FILE          the model's vision projector: image_url parts are encoded in this process and\n"
        "                         handed to the engine (Qwen or Inkling); on the CPU (--threads N) unless --mmproj-gpu\n"
        "  --mmproj-gpu           encode on the card: about 1 GB of VRAM plus work buffers, taken before the engine\n"
        "                         sizes its expert cache only if the encoder loads first; for cards with room\n"
        "  --mmproj-swap WORKER   encode pictures on the card only while they arrive: the engine's expert cache gives up\n"
        "                         VRAM for WORKER (strata-vision-worker, frontend/vision_worker.cpp) and takes it back\n"
        "                         when no picture has come for a while. Needs --mmproj and --mmproj-swap-vocab\n"
        "  --mmproj-swap-vocab F  a GGUF of the model whose vocabulary the worker's llama.cpp reads\n"
        "  --mmproj-swap-mib N    the VRAM the cache gives up (default 1280)\n"
        "  --mmproj-swap-idle S   seconds without a picture before the cache takes it back (default 120)\n"
        "  --image-max-tokens N   the most rows a picture becomes (default 4096 on the CPU, 1024 with --mmproj-gpu,\n"
        "                         300 with --mmproj-swap); fewer encode faster and lose small text\n"
        "  --picture-cache N      keep the encoded rows of the last N pictures (default 64, up to 1 GiB) so a chat\n"
        "                         that resends its pictures every turn encodes each once; 0 turns it off\n"
        "  --                     everything after it is passed to the engine; --serve is added\n"
        "\n"
        "example (Qwen3.6-35B-A3B from its GGUF):\n"
        "  unbiased-strata --engine strata-poly -m Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --port 8080 \\\n"
        "      -- --model Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 32768\n");
}

#ifdef _WIN32
std::wstring widen_utf8(const std::string & s) {
    if (s.empty()) return std::wstring();
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w((size_t) n, L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &w[0], n);
    return w;
}

std::string self_dir() {
    std::vector<wchar_t> wbuf(32768);
    const DWORD n = ::GetModuleFileNameW(nullptr, wbuf.data(), (DWORD) wbuf.size());
    if (n == 0 || n >= wbuf.size()) {
        return ".";
    }
    const int m = ::WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), (int) n, nullptr, 0, nullptr, nullptr);
    if (m <= 0) {
        return ".";
    }
    std::string p((size_t) m, '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, wbuf.data(), (int) n, &p[0], m, nullptr, nullptr);
    const size_t slash = p.find_last_of("\\/");
    return slash == std::string::npos ? "." : p.substr(0, slash);
}

bool file_exists(const std::string & p) {
    const std::wstring w = widen_utf8(p);
    if (w.empty()) return false;
    const DWORD attr = ::GetFileAttributesW(w.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

bool file_readable(const std::string & p) {
    const std::wstring w = widen_utf8(p);
    return !w.empty() && ::_waccess(w.c_str(), 4) == 0;
}

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            signal_handler(SIGINT);
            return TRUE;
        default:
            return FALSE;
    }
}
#else
std::string self_dir() {
#ifdef __APPLE__
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size) != 0) return ".";
    return std::filesystem::canonical(path.data()).parent_path().string();
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) {
        return ".";
    }
    buf[n] = 0;
    std::string p(buf);
    const size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? "." : p.substr(0, slash);
#endif
}

bool file_exists(const std::string & p) {
    return ::access(p.c_str(), X_OK) == 0;
}

bool file_readable(const std::string & p) {
    return ::access(p.c_str(), R_OK) == 0;
}
#endif

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif

    // split: ours (--engine), llama-server's, and after `--` the engine's
    std::string engine_exe;
    std::vector<std::string> engine_args;
    std::vector<char *> llama_argv;
    bool mmproj_gpu = false; // the vision encoder on the card: only where the engine leaves room (a 48 GB card)
    long picture_cache = 64; // --picture-cache N: encoded pictures kept for the turns that resend them
    std::string swap_worker, swap_vocab; // --mmproj-swap: the GPU encoder in a worker, in VRAM the expert cache lends
    long swap_mib = 1280, swap_idle = 120;
    llama_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--") {
            for (++i; i < argc; ++i) {
                engine_args.push_back(argv[i]);
            }
            break;
        }
        if (a == "--engine") {
            if (i + 1 >= argc) { usage(); return 2; }
            engine_exe = argv[++i];
            continue;
        }
        if (a.rfind("--engine=", 0) == 0) {
            engine_exe = a.substr(9);
            continue;
        }
        if (a == "--mmproj-gpu") {
            mmproj_gpu = true;
            continue;
        }
        if (a == "--mmproj-swap" || a == "--mmproj-swap-vocab" || a == "--mmproj-swap-mib" || a == "--mmproj-swap-idle") {
            if (i + 1 >= argc) { usage(); return 2; }
            const std::string v = argv[++i];
            if (a == "--mmproj-swap") swap_worker = v;
            else if (a == "--mmproj-swap-vocab") swap_vocab = v;
            else if (a == "--mmproj-swap-mib") swap_mib = std::strtol(v.c_str(), nullptr, 10);
            else swap_idle = std::strtol(v.c_str(), nullptr, 10);
            continue;
        }
        if (a == "--picture-cache") {
            if (i + 1 >= argc) { usage(); return 2; }
            picture_cache = std::strtol(argv[++i], nullptr, 10);
            if (picture_cache < 0) { usage(); return 2; }
            continue;
        }
        llama_argv.push_back(argv[i]);
    }
    if (engine_exe.empty()) {
        usage();
        return 2;
    }
    if (engine_exe.find_first_of("/\\:") == std::string::npos) {
        const std::string sep =
#ifdef _WIN32
            "\\";
#else
            "/";
#endif
        const std::string beside = self_dir() + sep + engine_exe;
        if (file_exists(beside)) {
            engine_exe = beside;
        }
#ifdef _WIN32
        else if (file_exists(beside + ".exe")) {
            engine_exe = beside + ".exe";
        }
#endif
    }
#ifdef _WIN32
    if (!file_exists(engine_exe) && file_exists(engine_exe + ".exe")) {
        engine_exe += ".exe";
    }
#endif
    if (!file_exists(engine_exe)) {
        std::fprintf(stderr, "unbiased-strata: engine not found or not executable: %s\n", engine_exe.c_str());
        return 2;
    }

    common_params params;
    common_init();
    server_stream_session_manager_start();

    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    // llama-server encodes images on the GPU unless --no-mmproj-offload; here the card is the engine's, so the
    // encoder runs on the CPU unless --mmproj-gpu asks for the card (upstream PolyStrata's choice as well)
    params.mmproj_use_gpu = mmproj_gpu;
    if (params.model.path.empty()) {
        std::fprintf(stderr, "unbiased-strata: -m <model> is required (the vocabulary and chat template come from it)\n");
        return 2;
    }
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    strata_context ctx_server;
    ctx_server.set_picture_cache((size_t) picture_cache, (size_t) 1 << 30);
    if (!swap_worker.empty()) {
        if (params.mmproj.path.empty() || swap_vocab.empty() || !file_exists(swap_worker) || !file_readable(swap_vocab) ||
            swap_mib < 256 || swap_idle < 1) {
            std::fprintf(stderr, "unbiased-strata: --mmproj-swap needs --mmproj, an executable worker, --mmproj-swap-vocab FILE, "
                                 "--mmproj-swap-mib >= 256 and --mmproj-swap-idle >= 1\n");
            return 2;
        }
        ctx_server.set_mmproj_swap(swap_worker, swap_vocab, (int) swap_mib, (int) swap_idle);
    }
    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // routes first (handlers are not called until is_ready), then the engine (forked before any thread exists),
    // then the HTTP thread, which answers /health with 503 while the engine loads
    ctx_server.init_routes(ctx_http);

    std::string err;
    if (!ctx_server.start_engine(params, engine_exe, engine_args, err)) {
        SRV_ERR("could not start the engine: %s\n", err.c_str());
        return 1;
    }

    auto clean_up = [&]() {
        SRV_INF("%s", "cleaning up before exit...\n");
        server_stream_session_manager_stop();
        ctx_http.stop();
        ctx_server.stop_loop();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        ctx_server.terminate();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    if (!ctx_server.load(params, err)) {
        SRV_ERR("%s\n", err.c_str());
        clean_up();
        return 1;
    }
    ctx_http.is_ready.store(true);
    SRV_INF("listening on %s, context %lld tokens\n", ctx_http.listening_address.c_str(), ctx_server.n_ctx());

#ifdef _WIN32
    std::signal(SIGINT,  signal_handler);
    std::signal(SIGTERM, signal_handler);
    ::SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT,  &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#endif

    // the engine's exit ends this process too, with a non-zero code, so a unit with Restart=on-failure brings both
    // back. A replacement engine is not forked from this multithreaded process (UnbiasedStrata 1 main.cpp:873).
    std::atomic<bool> engine_died{false};
    std::atomic<bool> stop_supervisor{false};
    std::thread supervisor([&]() {
        std::string why;
        while (!stop_supervisor) {
            if (shutdown_requested.load()) {
                ctx_server.stop_loop();
            } else if (ctx_server.engine_exited(why)) {
                SRV_ERR("%s; shutting down so the service manager can restart\n", why.c_str());
                engine_died = true;
                shutdown_requested = true;
                ctx_server.stop_loop();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    ctx_server.start_loop(); // blocks until stop_loop()

    stop_supervisor = true;
    supervisor.join();
    clean_up();
    return engine_died ? 1 : 0;
}
