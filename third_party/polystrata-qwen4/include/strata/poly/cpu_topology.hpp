#pragma once

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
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
#endif

namespace strata::poly {

struct CpuCoreDesc {
    uint8_t efficiency_class = 0;
    int logical_threads = 0;
    bool smt = false;
};

struct CpuTopologySummary {
    int total_logical = 0;
    int physical_cores = 0;
    int p_cores = 0;
    int p_threads = 0;
    int e_cores = 0;
    int e_threads = 0;
    bool is_hybrid = false;
};

inline CpuTopologySummary summarize_cpu_topology(const std::vector<CpuCoreDesc>& cores) {
    CpuTopologySummary out{};
    if (cores.empty()) return out;

    uint8_t min_eff = 255;
    uint8_t max_eff = 0;
    int valid_cores = 0;
    for (const CpuCoreDesc& c : cores) {
        if (c.logical_threads <= 0) continue;
        ++valid_cores;
        min_eff = std::min(min_eff, c.efficiency_class);
        max_eff = std::max(max_eff, c.efficiency_class);
        out.total_logical += c.logical_threads;
        ++out.physical_cores;
    }
    if (valid_cores == 0) return out;

    out.is_hybrid = (max_eff > min_eff);
    for (const CpuCoreDesc& c : cores) {
        if (c.logical_threads <= 0) continue;
        if (!out.is_hybrid || c.efficiency_class == max_eff) {
            ++out.p_cores;
            out.p_threads += c.logical_threads;
        } else {
            ++out.e_cores;
            out.e_threads += c.logical_threads;
        }
    }
    return out;
}

inline int recommend_poly_threads(const CpuTopologySummary& topo, bool quota_set = false, int quota_cpus = 0) {
    if (quota_set && quota_cpus > 0) return quota_cpus;
    if (topo.total_logical <= 0) return 1;

    const int base_70 = std::max(1, (topo.total_logical * 7 + 5) / 10);
    if (!topo.is_hybrid) return base_70;

    if (topo.e_cores > topo.p_cores) {
        const int hybrid_cap = std::max(1, topo.p_cores - 1 + topo.e_cores / 2);
        return std::min(base_70, hybrid_cap);
    }
    return std::min(base_70, std::max(topo.p_cores, topo.p_threads));
}

inline int recommend_linux_default_threads(int usable_cpus, bool quota_set, int single_node_cpus, bool stay_near) {
    const int n = std::max(1, usable_cpus);
    if (!stay_near || single_node_cpus <= 0 || single_node_cpus >= n) {
        return quota_set ? n : std::max(1, (n * 7 + 5) / 10);
    }
    if (quota_set) return std::min(n, single_node_cpus);
    return std::max(1, (single_node_cpus * 7 + 5) / 10);
}

inline std::vector<int> parse_linux_cpulist(const char* text) {
    std::vector<int> out;
    if (!text) return out;

    constexpr int kMaxCpuId = 1048576;
    constexpr size_t kMaxRangeLen = 65536;
    constexpr size_t kMaxTotalCpus = 65536;

    auto parse_nonneg = [](const char* s, const char* e, int& value) -> bool {
        if (s >= e) return false;
        long long v = 0;
        for (const char* p = s; p < e; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
            v = v * 10 + (*p - '0');
            if (v >= kMaxCpuId) return false;
        }
        value = static_cast<int>(v);
        return true;
    };

    const char* p = text;
    while (*p != '\0') {
        const char* tok_start = p;
        while (*p != '\0' && *p != ',') ++p;
        const char* tok_end = p;
        if (*p == ',') ++p;

        while (tok_start < tok_end && std::isspace(static_cast<unsigned char>(*tok_start))) ++tok_start;
        while (tok_end > tok_start && std::isspace(static_cast<unsigned char>(*(tok_end - 1)))) --tok_end;
        if (tok_start == tok_end) continue;

        const char* dash = nullptr;
        for (const char* q = tok_start; q < tok_end; ++q) {
            if (*q == '-') {
                dash = q;
                break;
            }
        }

        if (!dash) {
            int cpu = 0;
            if (parse_nonneg(tok_start, tok_end, cpu) && out.size() < kMaxTotalCpus) {
                out.push_back(cpu);
            }
        } else {
            int a = 0;
            int b = 0;
            if (parse_nonneg(tok_start, dash, a) && parse_nonneg(dash + 1, tok_end, b) && a <= b &&
                static_cast<size_t>(b - a) < kMaxRangeLen) {
                for (int cpu = a; cpu <= b && out.size() < kMaxTotalCpus; ++cpu) {
                    out.push_back(cpu);
                }
            }
        }
    }
    return out;
}

#if defined(_WIN32)
inline CpuTopologySummary parse_win32_processor_info_ex(const void* buf, size_t bytes,
                                                        uint64_t single_group_affinity_mask = 0) {
    if (!buf || bytes < sizeof(DWORD) * 2) return {};
    const auto* raw = static_cast<const uint8_t*>(buf);
    std::vector<CpuCoreDesc> cores;
    const size_t proc_off = offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    const size_t min_core_rec = proc_off + offsetof(PROCESSOR_RELATIONSHIP, GroupMask);

    for (size_t off = 0; off + sizeof(DWORD) * 2 <= bytes;) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(raw + off);
        if (info->Size < sizeof(DWORD) * 2 || off + info->Size > bytes) break;
        if (info->Relationship == RelationProcessorCore && info->Size >= min_core_rec) {
            const WORD group_count = info->Processor.GroupCount;
            const size_t needed = min_core_rec + (size_t) group_count * sizeof(GROUP_AFFINITY);
            if (group_count > 0 && needed <= info->Size) {
                int logical = 0;
                for (WORD g = 0; g < group_count; ++g) {
                    uint64_t mask = (uint64_t) info->Processor.GroupMask[g].Mask;
                    if (group_count == 1 && info->Processor.GroupMask[g].Group == 0 && single_group_affinity_mask != 0) {
                        mask &= single_group_affinity_mask;
                    }
                    logical += std::popcount(mask);
                }
                if (logical > 0) {
                    const bool smt = (info->Processor.Flags & LTP_PC_SMT) != 0 || logical > 1;
                    cores.push_back(CpuCoreDesc{info->Processor.EfficiencyClass, logical, smt});
                }
            }
        }
        off += info->Size;
    }
    return summarize_cpu_topology(cores);
}

inline CpuTopologySummary detect_win32_cpu_topology() {
    DWORD needed = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &needed) &&
        GetLastError() == ERROR_INSUFFICIENT_BUFFER && needed > 0) {
        std::vector<uint8_t> buf(needed);
        auto* ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, ptr, &needed)) {
            uint64_t aff_mask = 0;
            if (GetActiveProcessorGroupCount() == 1) {
                DWORD_PTR proc_mask = 0, sys_mask = 0;
                if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) && proc_mask != 0) {
                    aff_mask = (uint64_t) proc_mask;
                }
            }
            const CpuTopologySummary topo = parse_win32_processor_info_ex(buf.data(), (size_t) needed, aff_mask);
            if (topo.total_logical > 0) return topo;
        }
    }
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    return summarize_cpu_topology({CpuCoreDesc{0, hw, false}});
}

inline void lower_background_thread_priority() {
    // Use THREAD_PRIORITY_BELOW_NORMAL (not EcoQoS EXECUTION_SPEED) so OS/server control threads preempt cleanly
    // while keeping active P-core turbo clocks intact.
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
}
#else
inline void lower_background_thread_priority() {}
#endif

}  // namespace strata::poly
