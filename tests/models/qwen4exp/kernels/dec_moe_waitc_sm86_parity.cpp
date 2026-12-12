// The SM86 CPU-pool wait in dec_moe_combine, including partial four-column blocks.
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace K = basalt::kernels;

namespace {

constexpr int kExperts = 4;
constexpr std::array<int, 4> kWidths = {2048, 2560, 1280, 2304};

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "dec_moe_waitc_sm86_parity: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

template<typename T> struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t n) {
        if (!ck(cudaMalloc((void**) &ptr, n * sizeof(T)), "cudaMalloc")) std::exit(1);
    }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

template<typename T> struct MappedBuffer {
    T* host = nullptr;
    T* device = nullptr;
    explicit MappedBuffer(size_t n) {
        if (!ck(cudaHostAlloc((void**) &host, n * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc") ||
            !ck(cudaHostGetDevicePointer((void**) &device, host, 0), "cudaHostGetDevicePointer")) std::exit(1);
    }
    ~MappedBuffer() { if (host) cudaFreeHost(host); }
    MappedBuffer(const MappedBuffer&) = delete;
    MappedBuffer& operator=(const MappedBuffer&) = delete;
};

bool run_width(int n_embd, uint32_t ring, cudaStream_t stream, std::mt19937& rng) {
    const size_t rows = (size_t) kExperts * n_embd;
    DeviceBuffer<float> d_parts(rows), d_weights(kExperts), d_fast(n_embd), d_ref(n_embd);
    DeviceBuffer<K::DmPlan> d_plan(1);
    DeviceBuffer<unsigned> d_seen(1);
    MappedBuffer<float> h_cpu(rows);
    MappedBuffer<uint32_t> h_tag(1), h_cpu_done(1);

    K::DmPlan plan{};
    plan.counts[0] = 2;
    plan.counts[1] = 2;
    plan.counts[2] = 0;
    plan.counts[3] = 2;
    plan.kind[0] = 0;   // CUDA0 row
    plan.kind[1] = -1;  // CPU-pool row
    plan.kind[2] = 0;
    plan.kind[3] = -1;

    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    std::vector<float> parts(rows), cpu_rows(rows), weights(kExperts);
    for (float& x : parts) x = value(rng);
    for (float& w : weights) w = value(rng);
    for (float& x : cpu_rows) x = value(rng);
    // Keep CPU rows unavailable until the simulated pool publishes cpu_done.
    std::memset(h_cpu.host, 0xa5, rows * sizeof(float));

    if (!ck(cudaMemcpyAsync(d_parts.ptr, parts.data(), rows * sizeof(float), cudaMemcpyHostToDevice, stream), "copy parts") ||
        !ck(cudaMemcpyAsync(d_weights.ptr, weights.data(), kExperts * sizeof(float), cudaMemcpyHostToDevice, stream), "copy weights") ||
        !ck(cudaMemcpyAsync(d_plan.ptr, &plan, sizeof(plan), cudaMemcpyHostToDevice, stream), "copy plan") ||
        !ck(cudaMemsetAsync(d_seen.ptr, 0, sizeof(unsigned), stream), "clear seen")) return false;

    h_tag.host[0] = ring;
    h_cpu_done.host[0] = ring - 1;
    K::dec_moe_combine(d_parts.ptr, nullptr, h_cpu.device, d_plan.ptr, d_weights.ptr, nullptr, d_fast.ptr, n_embd,
                       kExperts, 1, nullptr, nullptr, ring, stream, false, h_tag.device, h_cpu_done.device,
                       d_seen.ptr);

    std::thread pool([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        for (int expert : {1, 3})
            std::memcpy(h_cpu.host + (size_t) expert * n_embd, cpu_rows.data() + (size_t) expert * n_embd,
                        (size_t) n_embd * sizeof(float));
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *reinterpret_cast<volatile uint32_t*>(h_cpu_done.host) = ring;
    });
    const cudaError_t waited = cudaStreamSynchronize(stream);
    pool.join();
    if (!ck(waited, "WAITC synchronize")) return false;

    unsigned seen = 0;
    if (!ck(cudaMemcpy(&seen, d_seen.ptr, sizeof(seen), cudaMemcpyDeviceToHost), "read cpu_seen") || seen != ring) {
        std::fprintf(stderr, "dec_moe_waitc_sm86_parity: width %d left cpu_seen at %u, expected %u\n", n_embd, seen,
                     ring);
        return false;
    }

    // Force the public dispatcher onto the scalar dm_combine_kernel to get the prior implementation as a bitwise oracle.
    K::dec_moe_combine(d_parts.ptr, nullptr, h_cpu.device, d_plan.ptr, d_weights.ptr, nullptr, d_ref.ptr, n_embd,
                       kExperts, 1, h_tag.device, h_cpu_done.device, ring, stream);
    if (!ck(cudaStreamSynchronize(stream), "reference synchronize")) return false;

    std::vector<float> fast(n_embd), reference(n_embd);
    if (!ck(cudaMemcpy(fast.data(), d_fast.ptr, fast.size() * sizeof(float), cudaMemcpyDeviceToHost), "read WAITC") ||
        !ck(cudaMemcpy(reference.data(), d_ref.ptr, reference.size() * sizeof(float), cudaMemcpyDeviceToHost), "read reference"))
        return false;

    size_t different = 0;
    double max_abs = 0.0;
    for (int col = 0; col < n_embd; ++col) {
        different += std::memcmp(&fast[col], &reference[col], sizeof(float)) != 0;
        double sum = 0.0;
        for (int expert = 0; expert < kExperts; ++expert) {
            const float x = plan.kind[expert] == 0 ? parts[(size_t) expert * n_embd + col]
                                                   : cpu_rows[(size_t) expert * n_embd + col];
            sum += (double) x * weights[expert];
        }
        max_abs = std::max(max_abs, std::abs((double) fast[col] - sum));
    }
    const double tolerance = 2.0e-6;
    std::printf("  width %4d: scalar parity %s (%zu/%d different), CPU-double max abs %.3g\n", n_embd,
                different ? "FAILED" : "exact", different, n_embd, max_abs);
    return different == 0 && max_abs <= tolerance;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        cudaGetLastError();
        std::puts("dec_moe_waitc_sm86_parity: no CUDA device, skipped");
        return 77;
    }
    int device = 0, major = 0, minor = 0;
    if (!ck(cudaGetDevice(&device), "cudaGetDevice") ||
        !ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability") ||
        !ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "compute capability")) return 1;
    if (major != 8 || minor != 6) {
        std::puts("dec_moe_waitc_sm86_parity: requires SM86, skipped");
        return 77;
    }

    cudaStream_t stream = nullptr;
    if (!ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream")) return 1;
    std::mt19937 rng(20261213);
    bool pass = true;
    uint32_t ring = 1;
    for (int width : kWidths) pass = run_width(width, ring++, stream, rng) && pass;
    const cudaError_t destroyed = cudaStreamDestroy(stream);
    pass = ck(destroyed, "destroy stream") && pass;
    std::puts(pass ? "dec_moe_waitc_sm86_parity: PASS" : "dec_moe_waitc_sm86_parity: FAIL");
    return pass ? 0 : 1;
}
