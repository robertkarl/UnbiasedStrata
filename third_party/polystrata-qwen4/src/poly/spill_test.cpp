// src/poly/spill_test.cpp - tests for Spill's temporary file fallback and heap/file lifecycle.
//
//   c++ -std=c++20 src/poly/spill_test.cpp src/poly/spill.cpp -o spill_test && ./spill_test
#include "spill.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    check(_putenv_s(key, value ? value : "") == 0, "set environment variable");
#else
    check((value ? setenv(key, value, 1) : unsetenv(key)) == 0, "set environment variable");
#endif
}

struct ScopedEnv {
    const char* key;
    std::optional<std::string> saved;

    ScopedEnv(const char* k, const char* value) : key(k) {
        if (const char* cur = std::getenv(key)) saved = cur;
        set_env(key, value);
    }
    ~ScopedEnv() { set_env(key, saved ? saved->c_str() : nullptr); }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

template <typename Pred>
bool wait_until(Pred&& pred, std::chrono::milliseconds timeout = std::chrono::milliseconds(2000)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

void fill_pattern(uint8_t* dst, size_t n, uint8_t seed) {
    for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t) ((i * 131u + (i >> 7) + seed) & 0xffu);
}

#ifndef _WIN32

struct ScopedTempDir {
    std::string path;

    ScopedTempDir() {
        for (const char* base : {"/var/tmp", "/tmp"}) {
            std::string tmpl = std::string(base) + "/strata-poly-spill-test-XXXXXX";
            if (mkdtemp(tmpl.data()) != nullptr) {
                path = std::move(tmpl);
                break;
            }
        }
        check(!path.empty(), "create isolated temporary directory");
    }

    void cleanup() {
        if (!path.empty()) {
            const int rc = rmdir(path.c_str());
            path.clear();
            check(rc == 0, "remove isolated temporary directory");
        }
    }

    ~ScopedTempDir() {
        if (!path.empty()) rmdir(path.c_str());
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;
};

size_t count_dir_entries(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    check(d != nullptr, "open temporary directory");
    size_t count = 0;
    while (struct dirent* ent = readdir(d)) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) continue;
        ++count;
    }
    closedir(d);
    return count;
}

bool pwrite_all(int fd, const uint8_t* data, size_t n) {
    for (size_t done = 0; done < n;) {
        const ssize_t got = pwrite(fd, data + done, n - done, (off_t) done);
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return false;
        done += (size_t) got;
    }
    return true;
}

bool pread_all(int fd, uint8_t* data, size_t n) {
    for (size_t done = 0; done < n;) {
        const ssize_t got = pread(fd, data + done, n - done, (off_t) done);
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return false;
        done += (size_t) got;
    }
    return true;
}

int g_mock_errno = 0;
int g_otmpfile_calls = 0;
int g_unlinked_calls = 0;
int g_fast_fd = -1;

int mock_otmpfile_fail(const char*) {
    ++g_otmpfile_calls;
    errno = g_mock_errno;
    return -1;
}

int mock_otmpfile_success(const char* dir) {
    ++g_otmpfile_calls;
    g_fast_fd = strata::poly::detail::open_unlinked_spill_file(dir);
    return g_fast_fd;
}

int mock_unlinked_unexpected(const char*) {
    ++g_unlinked_calls;
    return -1;
}

void test_make_spill_template() {
    using strata::poly::detail::make_spill_template;
    check(make_spill_template(nullptr).empty(), "make_spill_template(nullptr) returns empty");
    check(make_spill_template("").empty(), "make_spill_template(\"\") returns empty");
    check(make_spill_template("/var/tmp") == "/var/tmp/strata-poly-XXXXXX",
          "make_spill_template normal path");
    check(make_spill_template("/var/tmp/") == "/var/tmp/strata-poly-XXXXXX",
          "make_spill_template trims single trailing slash");
    check(make_spill_template("/var/tmp///") == "/var/tmp/strata-poly-XXXXXX",
          "make_spill_template trims multiple trailing slashes");
    check(make_spill_template("/") == "/strata-poly-XXXXXX", "make_spill_template root directory");
    check(make_spill_template("///") == "/strata-poly-XXXXXX", "make_spill_template all-slashes directory");
}

void test_open_spill_file_with_fallback(const std::string& temp_dir) {
    using strata::poly::detail::open_spill_file_with_fallback;
    using strata::poly::detail::open_unlinked_spill_file;
    using strata::poly::detail::otmpfile_unsupported_errno;

    const std::vector<int> unsupported_errnos = {
        EOPNOTSUPP,
#if defined(ENOTSUP) && (ENOTSUP != EOPNOTSUPP)
        ENOTSUP,
#endif
        EISDIR,
        EINVAL,
        ENOSYS,
        ENOENT,
    };

    for (size_t idx = 0; idx < unsupported_errnos.size(); ++idx) {
        const int err = unsupported_errnos[idx];
        check(otmpfile_unsupported_errno(err), "otmpfile_unsupported_errno recognizes unsupported errno");
        g_mock_errno = err;
        g_otmpfile_calls = 0;

        const int fd = open_spill_file_with_fallback(temp_dir.c_str(), mock_otmpfile_fail, open_unlinked_spill_file);
        check(g_otmpfile_calls == 1, "try_otmpfile called once before fallback");
        check(fd >= 0, "fallback opens valid file descriptor on unsupported errno");

        const int flags = fcntl(fd, F_GETFD);
        check(flags >= 0 && (flags & FD_CLOEXEC) != 0, "fallback descriptor has FD_CLOEXEC set");
        check(count_dir_entries(temp_dir) == 0, "fallback immediately unlinks temporary file");

        constexpr size_t kLen = 4096;
        std::vector<uint8_t> written(kLen);
        std::vector<uint8_t> readback(kLen, 0);
        fill_pattern(written.data(), kLen, (uint8_t) (0x30 + idx));
        check(pwrite_all(fd, written.data(), kLen), "pwrite succeeds on unlinked fallback descriptor");
        check(pread_all(fd, readback.data(), kLen), "pread succeeds on unlinked fallback descriptor");
        check(std::memcmp(written.data(), readback.data(), kLen) == 0, "fallback descriptor round-trips payload");
        check(close(fd) == 0, "close fallback descriptor");
    }

    for (const int err : {EACCES, EROFS, ENOSPC}) {
        check(!otmpfile_unsupported_errno(err), "otmpfile_unsupported_errno rejects fatal errno");
        g_mock_errno = err;
        g_otmpfile_calls = 0;
        g_unlinked_calls = 0;

        const int fd = open_spill_file_with_fallback(temp_dir.c_str(), mock_otmpfile_fail, mock_unlinked_unexpected);
        check(fd == -1, "fatal errno does not fall back and returns -1");
        check(g_otmpfile_calls == 1, "try_otmpfile called once on fatal errno");
        check(g_unlinked_calls == 0, "try_unlinked is not called on fatal errno");
    }

    for (const int err : {EMFILE, ENFILE, ENOTDIR}) {
        check(!otmpfile_unsupported_errno(err), "otmpfile_unsupported_errno rejects non-fallback errno");
    }

    // Success fast-path: returns try_otmpfile fd directly without invoking fallback.
    g_otmpfile_calls = 0;
    g_unlinked_calls = 0;
    g_fast_fd = -1;
    const int fast_fd =
        open_spill_file_with_fallback(temp_dir.c_str(), mock_otmpfile_success, mock_unlinked_unexpected);
    check(g_otmpfile_calls == 1, "try_otmpfile called once on fast-path");
    check(g_unlinked_calls == 0, "try_unlinked is not called on fast-path");
    check(fast_fd >= 0 && fast_fd == g_fast_fd, "fast-path returns exact fd from try_otmpfile");
    check(count_dir_entries(temp_dir) == 0, "fast-path leaves no directory entries");
    check(close(fast_fd) == 0, "close fast-path descriptor");

    // Null or empty dir returns -1 without invoking either callback.
    for (const char* bad_dir : {static_cast<const char*>(nullptr), ""}) {
        g_otmpfile_calls = 0;
        g_unlinked_calls = 0;
        const int fd = open_spill_file_with_fallback(bad_dir, mock_otmpfile_success, mock_unlinked_unexpected);
        check(fd == -1, "null or empty dir returns -1");
        check(g_otmpfile_calls == 0 && g_unlinked_calls == 0, "null or empty dir invokes neither callback");
    }
}

#endif  // !_WIN32

void verify_spill_roundtrip(size_t n, uint8_t seed) {
    auto s = std::make_shared<const strata::poly::Spill>(n);
    uint8_t* heap = s->data();
    check(heap != nullptr && s->bytes() == n && s->has_heap(), "Spill allocates heap storage");
    fill_pattern(heap, n, seed);
    std::vector<uint8_t> expected(heap, heap + n);

    s->release();
    const bool spilled = wait_until([&] { return !s->has_heap() && s.use_count() == 1; });
    check(spilled && !s->has_heap(), "background writer spills to file and frees heap");

    const uint8_t* mapped = s->data();
    check(mapped != nullptr && !s->has_heap(), "data() maps spilled file after heap is freed");
    check(std::memcmp(mapped, expected.data(), n) == 0, "mapped file contents match original bytes");

    s->release();   // drops mapped pages from the working set
    const uint8_t* reloaded = s->data();
    check(reloaded != nullptr, "data() succeeds after second release() drop");
    check(std::memcmp(reloaded, expected.data(), n) == 0, "re-brought-in bytes match original payload");
}

void test_spill_pin_ram() {
    constexpr size_t kSize = 64 * 1024;
    auto s = std::make_shared<const strata::poly::Spill>(kSize);
    uint8_t* heap = s->data();
    check(heap != nullptr && s->has_heap(), "pinned Spill allocates heap");
    fill_pattern(heap, kSize, 0x55);
    std::vector<uint8_t> expected(heap, heap + kSize);

    check(s->pin_ram() && s->is_pinned_ram(), "pin_ram marks Spill resident");
    for (int i = 0; i < 10; ++i) {
        s->release();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    check(s->has_heap() && s.use_count() == 1, "pin_ram prevents release() from dropping heap");
    check(s->data() == heap && std::memcmp(s->data(), expected.data(), kSize) == 0,
          "pinned Spill retains identical heap data");
    s->unpin_ram();
    check(!s->is_pinned_ram(), "unpin_ram clears pinned state");
}

void test_spill_no_spill_env() {
    ScopedEnv no_spill("STRATA_NO_SPILL", "1");
    constexpr size_t kSize = 64 * 1024;
    auto s = std::make_shared<const strata::poly::Spill>(kSize);
    uint8_t* heap = s->data();
    check(heap != nullptr && s->has_heap(), "STRATA_NO_SPILL Spill allocates heap");
    fill_pattern(heap, kSize, 0x77);
    std::vector<uint8_t> expected(heap, heap + kSize);

    s->release();
    // Wait until the background writer finishes its job before restoring STRATA_NO_SPILL.
    const bool done = wait_until([&] { return s.use_count() == 1; });
    check(done, "background writer finishes STRATA_NO_SPILL job");
    check(s->has_heap(), "STRATA_NO_SPILL=1 keeps heap resident after release()");
    check(s->data() == heap && std::memcmp(s->data(), expected.data(), kSize) == 0,
          "STRATA_NO_SPILL=1 returns identical heap data");
}

}  // namespace

int main() {
#ifndef _WIN32
    ScopedTempDir temp_dir;
    test_make_spill_template();
    test_open_spill_file_with_fallback(temp_dir.path);
#endif

    {
        ScopedEnv clear_no_spill("STRATA_NO_SPILL", nullptr);
#ifndef _WIN32
        {
            ScopedEnv custom_tmp("TMPDIR", temp_dir.path.c_str());
            verify_spill_roundtrip(64 * 1024, 0x11);
            check(count_dir_entries(temp_dir.path) == 0, "Spill leaves no files in TMPDIR");
            test_spill_pin_ram();
        }
        {
            ScopedEnv empty_tmp("TMPDIR", "");
            verify_spill_roundtrip(64 * 1024, 0x22);
        }
#else
        verify_spill_roundtrip(64 * 1024, 0x11);
        test_spill_pin_ram();
#endif
    }

    test_spill_no_spill_env();

#ifndef _WIN32
    check(count_dir_entries(temp_dir.path) == 0, "temporary directory is empty before cleanup");
    temp_dir.cleanup();
#endif

    std::printf("spill_test: %d checks passed\n", checks);
    return 0;
}
