#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

template<class T> struct Buffer {
    T* dev = nullptr;
    T* host = nullptr;
    const size_t bytes;
    explicit Buffer(size_t count, bool mapped = false) : bytes(count * sizeof(T)) {
        if (!mapped) {
            check(cudaMalloc(&dev, bytes), "cudaMalloc");
            return;
        }
        check(cudaHostAlloc(&host, bytes, cudaHostAllocMapped), "cudaHostAlloc");
        check(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer");
    }
    ~Buffer() { if (host) cudaFreeHost(host); else cudaFree(dev); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void clear() const {
        if (host) std::memset(static_cast<void*>(host), 0x5a, bytes);
        else check(cudaMemset(dev, 0x5a, bytes), "cudaMemset");
    }
    std::vector<uint8_t> read() const {
        std::vector<uint8_t> result(bytes);
        if (host) std::memcpy(result.data(), host, bytes);
        else check(cudaMemcpy(result.data(), dev, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy out");
        return result;
    }
};

}  // namespace

int main() {
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess || major != 8 || minor != 6) return 77;

    constexpr int max_tokens = 12, top = 10, hidden = 2048, experts = 256;
    constexpr size_t qbytes = (size_t) max_tokens * (hidden / 32) * 36;
    Buffer<float> x(max_tokens * hidden), x_m(max_tokens * hidden, true);
    Buffer<uint8_t> xq(qbytes), xq_pub(qbytes), xq_m(qbytes, true), cache(experts * 256);
    Buffer<int32_t> ids(k::kDmCap), res(experts);
    Buffer<unsigned long long> offsets(experts);
    Buffer<k::DmPlan> plan(1);
    Buffer<k::DmRing> ring(1, true);
    Buffer<uint32_t> doorbells(2, true);
    Buffer<unsigned> counter(1);
    std::mt19937 rng(31);
    std::vector<float> data(max_tokens * hidden);
    for (float& v : data) v = (float) ((int) (rng() % 97) - 48) / 16.0f;
    check(cudaMemcpy(x.dev, data.data(), x.bytes, cudaMemcpyHostToDevice), "copy activations");
    std::array<unsigned long long, experts> slots{};
    for (int i = 0; i < experts; ++i) slots[(size_t) i] = (unsigned long long) (experts - 1 - i) * 256;
    check(cudaMemcpy(offsets.dev, slots.data(), offsets.bytes, cudaMemcpyHostToDevice), "copy offsets");

    k::DmRouteArgs a;
    a.ids = ids.dev; a.x = x.dev; a.k = top; a.n_embd = hidden; a.n_expert = experts; a.layer = 17;
    a.res0 = res.dev; a.cache_base = cache.dev; a.blob = 256;
    a.plan = plan.dev; a.xq = xq.dev; a.ring_m = ring.dev; a.x_m = x_m.dev; a.xq_m = xq_m.dev;
    a.host_seq_m = doorbells.dev; a.peer_seq_m = doorbells.dev + 1;
    a.ring = 18; a.ctr = counter.dev; a.xq_pub = xq_pub.dev;
    const auto capture = [&](bool sm86, int mode) {
        plan.clear(); xq.clear(); xq_pub.clear(); ring.clear(); x_m.clear(); xq_m.clear(); doorbells.clear();
        check(cudaMemset(counter.dev, 0, counter.bytes), "reset arrival counter");
        a.mode = mode;
        k::dec_moe_route(a, nullptr, sm86);
        check(cudaDeviceSynchronize(), "route");
        return std::array{plan.read(), xq.read(), xq_pub.read(), ring.read(), x_m.read(), xq_m.read(), doorbells.read(), counter.read()};
    };

    int cases = 0;
    for (int resident : {0, experts / 2, experts}) {
        std::array<int32_t, experts> table{};
        for (int i = 0; i < experts; ++i) table[(size_t) i] = i < resident ? i : -1;
        check(cudaMemcpy(res.dev, table.data(), res.bytes, cudaMemcpyHostToDevice), "copy residency");
        for (int t : {1, 2, 4, 8, max_tokens}) {
            a.n_tok = t;
            for (bool malformed : {false, true}) {
                std::array<int32_t, k::kDmCap> selected{};
                const int start = (int) (rng() % experts);
                for (int i = 0; i < t * top; ++i) selected[(size_t) i] = (start + 13 * i) % experts;
                if (malformed) { selected[1] = selected[0]; selected[4] = -1; selected[6] = experts; }
                check(cudaMemcpy(ids.dev, selected.data(), ids.bytes, cudaMemcpyHostToDevice), "copy top-k IDs");
                for (bool offsets_on : {false, true}) for (bool rows_on : {false, true}) for (int mode : {0, 1, 2}) {
                    a.slot_off = offsets_on ? offsets.dev : nullptr;
                    a.rows = rows_on;
                    const auto reference = capture(false, mode);
                    if (reference != capture(true, mode)) {
                        std::fprintf(stderr, "route mismatch: mode %d, tokens %d, resident %d, invalid %d, offsets %d, rows %d\n",
                                     mode, t, resident, (int) malformed, (int) offsets_on, (int) rows_on);
                        return 1;
                    }
                    ++cases;
                }
            }
        }
    }
    std::printf("%d split and standard route cases matched byte for byte\n", cases);
}
