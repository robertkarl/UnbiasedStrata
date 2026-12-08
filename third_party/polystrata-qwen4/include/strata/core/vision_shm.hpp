// include/strata/core/vision_shm.hpp - cross-platform shared-memory transport for vision embeddings (SVE1) and input images.
//
// Windows: named pagefile-backed section (CreateFileMappingW / OpenFileMappingW). Creator holds HANDLE until consumer opens it (REL).
// POSIX (Linux / macOS): shm_open(O_CREAT|O_RDWR, 0600) in the C++ creator only; consumers open O_RDONLY (two-arg safe) and close fd after mmap.
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#ifdef OUT
#undef OUT
#endif
#ifdef IN
#undef IN
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::vision_shm {

inline bool is_valid_shm_name(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (unsigned char c : name) {
        if (c <= ' ' || c == ':' || c == ',') return false;
    }
#if defined(_WIN32)
    if (name.rfind("Local\\", 0) != 0) return false;
    for (size_t i = 6; i < name.size(); ++i) {
        const unsigned char c = (unsigned char) name[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) return false;
    }
    return name.size() > 6;
#else
    // macOS PSHMNAMLEN is 31 bytes (including leading '/' and null terminator -> <= 30 chars)
    if (name.size() > 30 || name[0] != '/' || name.size() < 2) return false;
    for (size_t i = 1; i < name.size(); ++i) {
        const unsigned char c = (unsigned char) name[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
#endif
}

#if defined(_WIN32)
inline std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}
#endif

struct ShmRegion {
    std::string name;
    void* ptr = nullptr;
    size_t size = 0;
    bool unlink_on_close = false;
#if defined(_WIN32)
    HANDLE handle = nullptr;
#else
    int fd = -1;
#endif

    ShmRegion() = default;
    ShmRegion(const ShmRegion&) = delete;
    ShmRegion& operator=(const ShmRegion&) = delete;

    ShmRegion(ShmRegion&& o) noexcept
        : name(std::move(o.name)), ptr(o.ptr), size(o.size), unlink_on_close(o.unlink_on_close)
#if defined(_WIN32)
          , handle(o.handle)
#else
          , fd(o.fd)
#endif
    {
        o.ptr = nullptr;
        o.size = 0;
        o.unlink_on_close = false;
#if defined(_WIN32)
        o.handle = nullptr;
#else
        o.fd = -1;
#endif
    }

    ShmRegion& operator=(ShmRegion&& o) noexcept {
        if (this != &o) {
            close();
            name = std::move(o.name);
            ptr = o.ptr;
            size = o.size;
            unlink_on_close = o.unlink_on_close;
            o.ptr = nullptr;
            o.size = 0;
            o.unlink_on_close = false;
#if defined(_WIN32)
            handle = o.handle;
            o.handle = nullptr;
#else
            fd = o.fd;
            o.fd = -1;
#endif
        }
        return *this;
    }

    ~ShmRegion() { close(); }

    void unmap_view() {
#if defined(_WIN32)
        if (ptr) {
            UnmapViewOfFile(ptr);
            ptr = nullptr;
        }
#else
        if (ptr) {
            munmap(ptr, size);
            ptr = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
    }

    void close() {
        unmap_view();
#if defined(_WIN32)
        if (handle) {
            CloseHandle(handle);
            handle = nullptr;
        }
#else
        if (unlink_on_close && !name.empty()) {
            shm_unlink(name.c_str());
        }
#endif
        name.clear();
        size = 0;
        unlink_on_close = false;
    }

    bool create(const std::string& shm_name, size_t nbytes, bool unlink_when_closed, std::string& err) {
        close();
        if (!is_valid_shm_name(shm_name)) {
            err = "invalid shared memory name: " + shm_name;
            return false;
        }
        if (nbytes == 0 || nbytes > (size_t) (1ULL << 31)) {
            err = "invalid shared memory size";
            return false;
        }
#if defined(_WIN32)
        const std::wstring wname = utf8_to_wide(shm_name);
        if (wname.empty()) {
            err = "cannot convert shared memory name to UTF-16";
            return false;
        }
        const DWORD hi = (DWORD) (((uint64_t) nbytes) >> 32);
        const DWORD lo = (DWORD) (((uint64_t) nbytes) & 0xFFFFFFFFull);
        HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, hi, lo, wname.c_str());
        const DWORD create_err = GetLastError();
        if (!h) {
            err = "CreateFileMappingW failed (error " + std::to_string(create_err) + ")";
            return false;
        }
        if (create_err == ERROR_ALREADY_EXISTS) {
            CloseHandle(h);
            err = "shared memory segment already exists: " + shm_name;
            return false;
        }
        void* p = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, nbytes);
        if (!p) {
            const DWORD gle = GetLastError();
            CloseHandle(h);
            err = "MapViewOfFile failed (error " + std::to_string(gle) + ")";
            return false;
        }
        name = shm_name;
        handle = h;
        ptr = p;
        size = nbytes;
        unlink_on_close = unlink_when_closed;
        return true;
#else
        shm_unlink(shm_name.c_str());
        int f = shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (f < 0) {
            err = "shm_open failed (" + std::string(std::strerror(errno)) + ")";
            return false;
        }
        int tr = -1;
        do {
            tr = ftruncate(f, (off_t) nbytes);
        } while (tr < 0 && errno == EINTR);
        if (tr < 0) {
            const int e = errno;
            ::close(f);
            shm_unlink(shm_name.c_str());
            err = "ftruncate failed (" + std::string(std::strerror(e)) + ")";
            return false;
        }
        void* p = mmap(nullptr, nbytes, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
        if (p == MAP_FAILED) {
            const int e = errno;
            ::close(f);
            shm_unlink(shm_name.c_str());
            err = "mmap failed (" + std::string(std::strerror(e)) + ")";
            return false;
        }
        name = shm_name;
        fd = f;
        ptr = p;
        size = nbytes;
        unlink_on_close = unlink_when_closed;
        return true;
#endif
    }
};

struct ShmView {
    const void* ptr = nullptr;
    size_t size = 0;
#if defined(_WIN32)
    HANDLE handle = nullptr;
#endif

    ShmView() = default;
    ShmView(const ShmView&) = delete;
    ShmView& operator=(const ShmView&) = delete;

    ShmView(ShmView&& o) noexcept : ptr(o.ptr), size(o.size)
#if defined(_WIN32)
          , handle(o.handle)
#endif
    {
        o.ptr = nullptr;
        o.size = 0;
#if defined(_WIN32)
        o.handle = nullptr;
#endif
    }

    ShmView& operator=(ShmView&& o) noexcept {
        if (this != &o) {
            close();
            ptr = o.ptr;
            size = o.size;
            o.ptr = nullptr;
            o.size = 0;
#if defined(_WIN32)
            handle = o.handle;
            o.handle = nullptr;
#endif
        }
        return *this;
    }

    ~ShmView() { close(); }

    void close() {
#if defined(_WIN32)
        if (ptr) {
            UnmapViewOfFile(ptr);
            ptr = nullptr;
        }
        if (handle) {
            CloseHandle(handle);
            handle = nullptr;
        }
#else
        if (ptr && size > 0) {
            munmap(const_cast<void*>(ptr), size);
            ptr = nullptr;
        }
#endif
        size = 0;
    }

    static bool open(const std::string& shm_name, size_t min_bytes, ShmView& out, std::string& err) {
        out.close();
        if (!is_valid_shm_name(shm_name)) {
            err = "invalid shared memory name: " + shm_name;
            return false;
        }
        if (min_bytes == 0 || min_bytes > (size_t) (1ULL << 31)) {
            err = "invalid shared memory byte count";
            return false;
        }
#if defined(_WIN32)
        const std::wstring wname = utf8_to_wide(shm_name);
        if (wname.empty()) {
            err = "cannot convert shared memory name to UTF-16";
            return false;
        }
        HANDLE h = OpenFileMappingW(FILE_MAP_READ, FALSE, wname.c_str());
        if (!h) {
            err = "OpenFileMappingW(" + shm_name + ") failed (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        void* p = MapViewOfFile(h, FILE_MAP_READ, 0, 0, min_bytes);
        if (!p) {
            const DWORD gle = GetLastError();
            CloseHandle(h);
            err = "MapViewOfFile(" + shm_name + ") failed (error " + std::to_string(gle) + ")";
            return false;
        }
        out.handle = h;
        out.ptr = p;
        out.size = min_bytes;
        return true;
#else
        const int f = shm_open(shm_name.c_str(), O_RDONLY, 0);
        if (f < 0) {
            err = "shm_open(" + shm_name + ") failed (" + std::string(std::strerror(errno)) + ")";
            return false;
        }
        struct stat st{};
        if (fstat(f, &st) != 0) {
            const int e = errno;
            ::close(f);
            err = "fstat(" + shm_name + ") failed (" + std::string(std::strerror(e)) + ")";
            return false;
        }
        if (st.st_size < 0 || (uint64_t) st.st_size < (uint64_t) min_bytes) {
            ::close(f);
            err = "shared memory " + shm_name + " smaller than expected";
            return false;
        }
        void* p = mmap(nullptr, min_bytes, PROT_READ, MAP_SHARED, f, 0);
        const int mmap_err = errno;
        ::close(f);
        if (p == MAP_FAILED) {
            err = "mmap(" + shm_name + ") failed (" + std::string(std::strerror(mmap_err)) + ")";
            return false;
        }
        out.ptr = p;
        out.size = min_bytes;
        return true;
#endif
    }
};

}  // namespace strata::vision_shm
