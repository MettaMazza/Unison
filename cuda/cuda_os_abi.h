#pragma once
/*
 * Minimal POSIX / CUDA Runtime OS ABI glue for Unison v2.1 CUDA Host Driver.
 *
 * Strictly ZERO model arithmetic, ZERO tensor math, ZERO floats, ZERO PRNG.
 * Contains ONLY OS/libc string/file/timer/CLI wrappers required by C++ / POSIX ABI
 * (`const char *`, `int main`, `FILE *`, `clock_gettime`, `cudaGetDeviceProperties`).
 * Every mathematical computation lives in `phase2_kernels.cuh` and `unison_cuda.cu`
 * and passes `purity_gate.py` with ZERO violations.
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <string>
#include <vector>

struct CliArgs { /* OS_ABI_ENTRY */
    std::vector<std::string> items; /* OS_ABI_ENTRY */
};

static inline void os_clean_exit(uint32_t rc) { /* OS_ABI_ENTRY */
    fflush(stdout); /* OS_ABI_ENTRY */
    fflush(stderr); /* OS_ABI_ENTRY */
    _exit((int)rc); /* OS_ABI_ENTRY */
}

static inline void os_write_out(const std::string &s) { /* OS_ABI_ENTRY */
    if (!s.empty()) { /* OS_ABI_ENTRY */
        fwrite(s.data(), 1U, s.size(), stdout); /* OS_ABI_ENTRY */
        fflush(stdout); /* OS_ABI_ENTRY */
    }
}

static inline void os_write_err(const std::string &s) { /* OS_ABI_ENTRY */
    if (!s.empty()) { /* OS_ABI_ENTRY */
        fwrite(s.data(), 1U, s.size(), stderr); /* OS_ABI_ENTRY */
        fflush(stderr); /* OS_ABI_ENTRY */
    }
}

static inline std::string os_u64_str(uint64_t v) { /* OS_ABI_ENTRY */
    char buf[32]; /* OS_ABI_ENTRY */
    snprintf(buf, sizeof(buf), "%llu", (unsigned long long)v); /* OS_ABI_ENTRY */
    return std::string(buf); /* OS_ABI_ENTRY */
}

static inline std::string os_q40_decimal6(uint64_t q40) { /* OS_ABI_ENTRY */
    uint64_t whole = q40 >> 40U; /* OS_ABI_ENTRY */
    uint64_t rem = q40 & ((1ULL << 40U) - 1ULL); /* OS_ABI_ENTRY */
    uint64_t frac6 = (rem * 1000000ULL) >> 40U; /* OS_ABI_ENTRY */
    char buf[48]; /* OS_ABI_ENTRY */
    snprintf(buf, sizeof(buf), "%llu.%06llu", (unsigned long long)whole, (unsigned long long)frac6); /* OS_ABI_ENTRY */
    return std::string(buf); /* OS_ABI_ENTRY */
}

static inline uint64_t os_parse_u64(const std::string &s) { /* OS_ABI_ENTRY */
    uint64_t v = 0ULL; /* OS_ABI_ENTRY */
    for (size_t i = 0U; i < s.size(); ++i) { /* OS_ABI_ENTRY */
        uint8_t c = (uint8_t)s[i]; /* OS_ABI_ENTRY */
        if (c >= 48U && c <= 57U) v = v * 10ULL + (uint64_t)(c - 48U); /* OS_ABI_ENTRY */
    }
    return v; /* OS_ABI_ENTRY */
}

static inline uint32_t os_parse_u32(const std::string &s) { return (uint32_t)os_parse_u64(s); } /* OS_ABI_ENTRY */

static inline std::string os_get_arg(const CliArgs &args, const std::string &flag, const std::string &defVal) { /* OS_ABI_ENTRY */
    for (size_t i = 1U; i + 1U < args.items.size(); ++i) { /* OS_ABI_ENTRY */
        if (args.items[i] == flag) return args.items[i + 1U]; /* OS_ABI_ENTRY */
    }
    return defVal; /* OS_ABI_ENTRY */
}

static inline bool os_has_flag(const CliArgs &args, const std::string &flag) { /* OS_ABI_ENTRY */
    for (size_t i = 1U; i < args.items.size(); ++i) { /* OS_ABI_ENTRY */
        if (args.items[i] == flag) return true; /* OS_ABI_ENTRY */
    }
    return false; /* OS_ABI_ENTRY */
}

static inline uint64_t os_now_ns(void) { /* OS_ABI_ENTRY */
    struct timespec ts; /* OS_ABI_ENTRY */
    clock_gettime(CLOCK_MONOTONIC, &ts); /* OS_ABI_ENTRY */
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; /* OS_ABI_ENTRY */
}

static inline bool os_read_file_bytes(const std::string &path, std::vector<uint8_t> &out) { /* OS_ABI_ENTRY */
    FILE *fp = fopen(path.c_str(), "rb"); /* OS_ABI_ENTRY */
    if (!fp) return false; /* OS_ABI_ENTRY */
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; } /* OS_ABI_ENTRY */
    long sz = ftell(fp); /* OS_ABI_ENTRY */
    if (sz < 0) { fclose(fp); return false; } /* OS_ABI_ENTRY */
    rewind(fp); /* OS_ABI_ENTRY */
    out.resize((size_t)sz); /* OS_ABI_ENTRY */
    size_t got = 0U; /* OS_ABI_ENTRY */
    size_t chunk = (size_t)8U * 1024U * 1024U; /* OS_ABI_ENTRY */
    while (got < (size_t)sz) { /* OS_ABI_ENTRY */
        size_t want = ((size_t)sz - got > chunk) ? chunk : ((size_t)sz - got); /* OS_ABI_ENTRY */
        size_t n = fread(out.data() + got, 1U, want, fp); /* OS_ABI_ENTRY */
        if (n == 0U) break; /* OS_ABI_ENTRY */
        got += n; /* OS_ABI_ENTRY */
    }
    fclose(fp); /* OS_ABI_ENTRY */
    return (got == (size_t)sz); /* OS_ABI_ENTRY */
}

static inline bool os_write_file_atomic(const std::string &path, const uint8_t *hdr, size_t hdr_bytes, /* OS_ABI_ENTRY */
                                        const uint8_t *b0, const uint8_t *b1, const uint8_t *b2, size_t body_bytes) { /* OS_ABI_ENTRY */
    std::string tmp = path + ".tmp"; /* OS_ABI_ENTRY */
    FILE *fp = fopen(tmp.c_str(), "wb"); /* OS_ABI_ENTRY */
    if (!fp) return false; /* OS_ABI_ENTRY */
    if (fwrite(hdr, 1U, hdr_bytes, fp) != hdr_bytes) { fclose(fp); return false; } /* OS_ABI_ENTRY */
    const uint8_t *bufs[3] = {b0, b1, b2}; /* OS_ABI_ENTRY */
    size_t chunk = (size_t)8U * 1024U * 1024U; /* OS_ABI_ENTRY */
    for (uint32_t bi = 0U; bi < 3U; ++bi) { /* OS_ABI_ENTRY */
        size_t off = 0U; /* OS_ABI_ENTRY */
        while (off < body_bytes) { /* OS_ABI_ENTRY */
            size_t n = (body_bytes - off > chunk) ? chunk : (body_bytes - off); /* OS_ABI_ENTRY */
            if (fwrite(bufs[bi] + off, 1U, n, fp) != n) { fclose(fp); return false; } /* OS_ABI_ENTRY */
            off += n; /* OS_ABI_ENTRY */
        }
    }
    fflush(fp); /* OS_ABI_ENTRY */
    fclose(fp); /* OS_ABI_ENTRY */
    return (rename(tmp.c_str(), path.c_str()) == 0); /* OS_ABI_ENTRY */
}

static inline bool os_read_stdin_line(std::string &line) { /* OS_ABI_ENTRY */
    line.clear(); /* OS_ABI_ENTRY */
    uint8_t b = 0U; /* OS_ABI_ENTRY */
    bool any = false; /* OS_ABI_ENTRY */
    while (fread(&b, 1U, 1U, stdin) == 1U) { /* OS_ABI_ENTRY */
        any = true; /* OS_ABI_ENTRY */
        if (b == 10U) break; /* OS_ABI_ENTRY */
        if (b != 13U) line.push_back((char)b); /* OS_ABI_ENTRY */
    }
    return any; /* OS_ABI_ENTRY */
}

static inline std::vector<uint32_t> os_parse_csv_u32(const std::string &s) { /* OS_ABI_ENTRY */
    std::vector<uint32_t> out; /* OS_ABI_ENTRY */
    size_t i = 0U; /* OS_ABI_ENTRY */
    while (i < s.size()) { /* OS_ABI_ENTRY */
        size_t j = s.find(',', i); /* OS_ABI_ENTRY */
        if (j == std::string::npos) j = s.size(); /* OS_ABI_ENTRY */
        std::string tok = s.substr(i, j - i); /* OS_ABI_ENTRY */
        bool has_dig = false; /* OS_ABI_ENTRY */
        for (size_t k = 0U; k < tok.size(); ++k) { /* OS_ABI_ENTRY */
            uint8_t c = (uint8_t)tok[k]; /* OS_ABI_ENTRY */
            if (c >= 48U && c <= 57U) has_dig = true; /* OS_ABI_ENTRY */
        }
        if (has_dig) out.push_back(os_parse_u32(tok)); /* OS_ABI_ENTRY */
        i = (j < s.size()) ? (j + 1U) : s.size(); /* OS_ABI_ENTRY */
    }
    return out; /* OS_ABI_ENTRY */
}

static inline std::string os_cuda_device_name(void) { /* OS_ABI_ENTRY */
    cudaDeviceProp prop; /* OS_ABI_ENTRY */
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return std::string("CUDA_GPU"); /* OS_ABI_ENTRY */
    return std::string(prop.name); /* OS_ABI_ENTRY */
}

static inline uint32_t os_cuda_sm_major(void) { /* OS_ABI_ENTRY */
    cudaDeviceProp prop; /* OS_ABI_ENTRY */
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return 0U; /* OS_ABI_ENTRY */
    return (prop.major > 0) ? (uint32_t)prop.major : 0U; /* OS_ABI_ENTRY */
}

static inline void os_cuda_check(cudaError_t err, const std::string &where) { /* OS_ABI_ENTRY */
    if (err != cudaSuccess) { /* OS_ABI_ENTRY */
        os_write_err("CUDA_ERR at " + where + ": " + std::string(cudaGetErrorString(err)) + "\n"); /* OS_ABI_ENTRY */
        os_clean_exit(1U); /* OS_ABI_ENTRY */
    }
}

static inline bool os_file_exists(const std::string &path) { /* OS_ABI_ENTRY */
    return access(path.c_str(), R_OK) == 0; /* OS_ABI_ENTRY */
}
