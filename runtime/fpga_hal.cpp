// Created by hanjunyi
// Minimal FPGA CSR provider for compiler-generated headers. DMA is owned by Python.
#include <cstdint>
#include <cmath>
#include <chrono>
#include <atomic>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>

struct Handle {
    int fd = -1;
    volatile uint32_t* regs = nullptr;
    uint64_t launches = 0;
    std::chrono::steady_clock::time_point start;
    uint64_t timeout_ms = 10000;
};
using HANDLE = Handle*;
static thread_local std::string error;
static thread_local HANDLE q36_active_device = nullptr;
static bool q36_csb_burst_enabled = true;
// Engineering5-style no-fixed-wait start rhythm is the default: mode 2 posts
// the start and uses one MMIO readback as posted-write fence, then generated
// graphs poll their done bit. fixed/100us remains an explicit fallback.
static uint64_t q36_start_guard_us = 100;
static int q36_start_guard_mode = 2; // 0 fixed 100us fallback, 1 adaptive done-bit fence, 2 posted-write flush
extern "C" int q36_set_start_guard_us(uint64_t us) {
    if (us > 1000) { error = "Invalid start guard"; return -1; }
    q36_start_guard_us = us;
    return 0;
}
extern "C" int q36_set_start_guard_mode(int mode) {
    if (mode < 0 || mode > 2) { error = "Invalid start guard mode"; return -1; }
    q36_start_guard_mode = mode;
    return 0;
}
static void q36_posted_write_flush(HANDLE& h, uint32_t start_reg, uint32_t written) {
    // Mode2: an MMIO readback of the start register retires the posted write,
    // then the generated graph polls the done bit to1. No fixed host busy-wait.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    volatile uint32_t sampled = h->regs[start_reg];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    (void)sampled;(void)written;
}
static void q36_wait_done_clear(HANDLE& h, uint32_t done_reg) {
    // Adaptive completion fence: after posting start, wait for the clock-domain
    // handshake to retire the previous done bit. The generated graph then polls
    // done back to1. This replaces the conservative fixed host busy-wait with
    // the actual hardware transition; a 10ms bound detects a wedged handshake.
    const auto begin = std::chrono::steady_clock::now();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    while (h->regs[done_reg] != 0) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (std::chrono::steady_clock::now() - begin > std::chrono::milliseconds(10))
            throw std::runtime_error("start guard done bit did not clear");
    }
}
static uint64_t q36_burst_calls = 0, q36_burst_expanded_calls = 0;
static uint64_t q36_mvm_burst_calls = 0, q36_mvm_burst_expanded_calls = 0;
static bool q36_mvm_burst_enabled = true;
extern "C" void q36_csr_stats(uint64_t* counts) {
    if (!counts) return;
    counts[0] = q36_burst_calls;
    counts[1] = q36_burst_expanded_calls;
    counts[2] = q36_mvm_burst_calls;
    counts[3] = q36_mvm_burst_expanded_calls;
}
extern "C" int q36_set_mvm_burst(int enabled) {
    if (enabled < 0 || enabled > 1) { error = "Invalid MVM burst flag"; return -1; }
    q36_mvm_burst_enabled = enabled != 0;
    return 0;
}
extern "C" int q36_set_csb_burst(int enabled) {
    if (enabled < 0 || enabled > 1) { error = "Invalid CSB burst flag"; return -1; }
    q36_csb_burst_enabled = enabled != 0;
    return 0;
}
struct Q36ActiveDevice {
    HANDLE previous;
    explicit Q36ActiveDevice(HANDLE h) : previous(q36_active_device) { q36_active_device = h; }
    ~Q36ActiveDevice() { q36_active_device = previous; }
};

static void CSB_Write(HANDLE& h, uint32_t reg, uint32_t value) {
    if (!h || reg >= 1024) throw std::runtime_error("invalid CSB write");
    if (reg == 34 || reg == 145) {
        h->start = std::chrono::steady_clock::now();
        ++h->launches;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    h->regs[reg] = value;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (reg == 34 || reg == 145) {
        // Flush the posted MMIO write; fixed mode also waits for the clock-domain
        // start handshake to retire the previous done bit. Adaptive mode already
        // waited for the clear before posting the start.
        (void)h->regs[reg];
        if (q36_start_guard_mode == 1) q36_wait_done_clear(h, reg == 34 ? 1 : 129);
        if (q36_start_guard_mode == 2) q36_posted_write_flush(h, reg, value);
        if (q36_start_guard_mode == 0) {
            const auto guard = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - guard < std::chrono::microseconds(q36_start_guard_us))
                std::atomic_signal_fence(std::memory_order_seq_cst);
        }
    }
}
static uint32_t CSB_Read(HANDLE& h, uint32_t reg) {
    if (!h || reg >= 1024) throw std::runtime_error("invalid CSB read");
    std::atomic_thread_fence(std::memory_order_seq_cst);
    uint32_t value = h->regs[reg];
    if ((reg == 1 || reg == 129) && value != 1 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - h->start).count() > (long long)h->timeout_ms)
        throw std::runtime_error("FPGA completion timeout at R" + std::to_string(reg));
    return value;
}
// Generated csb_burst graphs emit one extern call for the contiguous F2W
// register block 130..145. Coalesce the 16 per-register CSB_Write calls into
// one native entry, keeping the same volatile MMIO stores, start accounting and
// 100us guard that CSB_Write(reg145) applies. The XDMA user device rejects a
// 64-byte pwrite at the CSR offset ("CSB burst short write"), so the burst is
// emitted as register stores to the mapped control page, not a pwrite.
extern "C" void CSB_Write_Burst_16(uint32_t base,
    uint32_t v0,uint32_t v1,uint32_t v2,uint32_t v3,uint32_t v4,uint32_t v5,uint32_t v6,uint32_t v7,
    uint32_t v8,uint32_t v9,uint32_t v10,uint32_t v11,uint32_t v12,uint32_t v13,uint32_t v14,uint32_t v15) {
    HANDLE h = q36_active_device;
    if (!h || base != 130) throw std::runtime_error("invalid CSB burst");
    uint32_t words[16] = {v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15};
    if (!q36_csb_burst_enabled) {
        // Diagnostic A/B arm: expand to the exact per-register CSB_Write form
        // used before csb_burst, with its own start accounting and 100us guard.
        HANDLE ref = h;
        for (uint32_t i = 0; i < 16; ++i) CSB_Write(ref, base + i, words[i]);
        ++q36_burst_expanded_calls;
        return;
    }
    ++q36_burst_calls;
    h->start = std::chrono::steady_clock::now();
    ++h->launches;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (uint32_t i = 0; i < 16; ++i) h->regs[base + i] = words[i];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    // Flush the posted MMIO write; fixed mode keeps the same guard as CSB_Write.
    (void)h->regs[145];
    if (q36_start_guard_mode == 1) q36_wait_done_clear(h, 129);
    if (q36_start_guard_mode == 2) q36_posted_write_flush(h, 145, words[15]);
    if (q36_start_guard_mode == 0) {
        const auto guard = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - guard < std::chrono::microseconds(q36_start_guard_us))
            std::atomic_signal_fence(std::memory_order_seq_cst);
    }
}
// Generated csb_burst MVM graphs emit one extern call for the contiguous
// reg2..34 block (start at reg34). Same volatile MMIO stores, start accounting
// and guard modes as CSB_Write / CSB_Write_Burst_16; no pwrite to the CSR page.
extern "C" void CSB_Write_Burst_33(uint32_t base,
    uint32_t v0,uint32_t v1,uint32_t v2,uint32_t v3,uint32_t v4,uint32_t v5,uint32_t v6,uint32_t v7,
    uint32_t v8,uint32_t v9,uint32_t v10,uint32_t v11,uint32_t v12,uint32_t v13,uint32_t v14,uint32_t v15,
    uint32_t v16,uint32_t v17,uint32_t v18,uint32_t v19,uint32_t v20,uint32_t v21,uint32_t v22,uint32_t v23,
    uint32_t v24,uint32_t v25,uint32_t v26,uint32_t v27,uint32_t v28,uint32_t v29,uint32_t v30,
    uint32_t v31,uint32_t v32) {
    HANDLE h = q36_active_device;
    if (!h || base != 2) throw std::runtime_error("invalid MVM CSR burst");
    uint32_t words[33] = {v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,
                          v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29,v30,v31,v32};
    if (!q36_mvm_burst_enabled) {
        HANDLE ref = h;
        for (uint32_t i = 0; i < 33; ++i) CSB_Write(ref, base + i, words[i]);
        ++q36_mvm_burst_expanded_calls;
        return;
    }
    ++q36_mvm_burst_calls;
    h->start = std::chrono::steady_clock::now();
    ++h->launches;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (uint32_t i = 0; i < 33; ++i) h->regs[base + i] = words[i];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    (void)h->regs[34];
    if (q36_start_guard_mode == 1) q36_wait_done_clear(h, 1);
    if (q36_start_guard_mode == 2) q36_posted_write_flush(h, 34, words[32]);
    if (q36_start_guard_mode == 0) {
        const auto guard = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - guard < std::chrono::microseconds(q36_start_guard_us))
            std::atomic_signal_fence(std::memory_order_seq_cst);
    }
}
static int DDR_Write_bin(HANDLE&, const char*, uint64_t, uint64_t) {
    throw std::runtime_error("Use runtime packed-weight DMA loader, not generated file loader");
}
#include "../generated/runtime_bindings.h"
#include "../generated_opt/optimized_subgraphs.h"
#include "../generated_c1/bindings_c1.h"
#include "../generated_c1/bindings_c1_fused.h"
#include "../generated_c/bindings_c.h"
#include "../generated_moe/bindings_moe.h"
#include "../generated_gdn_fast/bindings_gdn_fast.h"
#include "../generated_gdn_kn/bindings_gdn_kn.h"
#include "../generated_gdn_km/bindings_gdn_km.h"
#include "../generated_fa/bindings_fa.h"
#include "../generated_fa_slots/bindings_fa_slots.h"
#include "../generated_fa_offload/bindings_fa_offload.h"
#include "../generated_fa_cumulative/bindings_fa_cumulative.h"
#include "../generated_moe_merge/bindings_moe_merge.h"
#include "../generated_ln/bindings_ln.h"
#include "../generated_mtp/bindings_mtp.h"

extern "C" const char* q36_error() { return error.c_str(); }
extern "C" HANDLE q36_open(const char* device, uint64_t timeout_ms) {
    Handle* h = new Handle();
    h->timeout_ms = timeout_ms;
    h->fd = ::open(device, O_RDWR | O_SYNC | O_CLOEXEC);
    if (h->fd < 0) { error = "cannot open FPGA control device"; delete h; return nullptr; }
    void* ptr = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, h->fd, 0x20000);
    if (ptr == MAP_FAILED) { error = "cannot map FPGA CSR page"; close(h->fd); delete h; return nullptr; }
    h->regs = static_cast<volatile uint32_t*>(ptr);
    return h;
}
extern "C" void q36_close(HANDLE h) {
    if (!h) return;
    munmap(const_cast<uint32_t*>(h->regs), 4096); close(h->fd); delete h;
}
extern "C" uint64_t q36_launches(HANDLE h) { return h ? h->launches : 0; }
extern "C" int q36_graph(HANDLE h, int graph, const uint64_t* parameters,
                          uint64_t input, const uint64_t* outputs) {
    try {
        if (!h || !parameters || !outputs) throw std::runtime_error("invalid graph bindings");
        if (q36_run_backend_graph(h, graph, parameters, input, outputs))
            throw std::runtime_error("unknown backend graph");
        return 0;
    } catch (const std::exception& e) { error = e.what(); return -1; }
}
#include "native_io.inc"
#include "optimized_io.inc"
#include "mtp_io.inc"
#include "moe_batch_io.inc"
#include "c1_api.inc"
#include "c1_native_io.inc"
#include "c_state_io.inc"
#include "gdn_stage_io.inc"
#include "gdn_kn_io.inc"
#include "gdn_km_io.inc"
#include "c_numeric_api.inc"
#include "fa_io.inc"
#include "fa_offload_io.inc"
#include "fa_cumulative_io.inc"
#include "moe_merge_io.inc"
#include "ln_io.inc"
