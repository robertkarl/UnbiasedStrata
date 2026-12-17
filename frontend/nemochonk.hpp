#pragma once

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <filesystem>
#endif

namespace strata_frontend {

// This backend owns HTTP as well as inference. Both must use the same Tekken
// pre-tokenizer and chat parser. Replace the launcher before starting threads.
inline int launch_nemochonk(std::string directory, std::vector<char *> args) {
#ifdef __APPLE__
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> path(size);
    if (_NSGetExecutablePath(path.data(), &size) != 0) return 1;
    directory = std::filesystem::canonical(path.data()).parent_path().string();
#endif
    bool local_model = false;
    for (size_t i = 1; i + 1 < args.size(); ++i) {
        if (!std::strcmp(args[i], "-m") || !std::strcmp(args[i], "--model")) {
            local_model = true;
        }
    }
    if (!local_model) {
        std::fprintf(stderr, "strata-nemochonk requires -m FILE and accepts llama-server options before --\n");
        return 2;
    }
    std::string server = directory + "/strata-nemochonk";
    args[0] = server.data();
    args.push_back(nullptr);
    execv(server.c_str(), args.data());
    std::fprintf(stderr, "cannot launch %s (%s). Build with make nemochonk\n", server.c_str(), std::strerror(errno));
    return 1;
}

} // namespace strata_frontend
