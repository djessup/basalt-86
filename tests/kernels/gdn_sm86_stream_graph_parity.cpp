// Segmented GDN over 48 rows with per-stream workspaces, concurrent launches, and graph replay on SM86.
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

#ifndef GDN_SM86_TEST_HV
#define GDN_SM86_TEST_HV 48
#endif

constexpr int S = 128, N = 2560, HK = 16, HV = GDN_SM86_TEST_HV;
constexpr int C = 2 * HK * S + HV * S, ZV = HV * S;
#ifndef GDN_SM86_TEST_ROWS
#define GDN_SM86_TEST_ROWS 48
#endif
constexpr int kSegmentRows = 16, kRows = GDN_SM86_TEST_ROWS, kSegments = kRows / kSegmentRows;
static_assert(kRows % kSegmentRows == 0 && kRows <= kDecBatchRows);
constexpr float kEps = 1e-6f;
constexpr size_t kStateFloats = (size_t) S * HV * S + (size_t) C * 3;
constexpr size_t kYqRowBytes = (size_t) (ZV / 32) * 36;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "gdn_sm86_stream_graph_parity: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

template<typename T> T* dev_alloc(size_t count, std::vector<void*>& owned) {
    T* p = nullptr;
    if (!ck(cudaMalloc((void**) &p, count * sizeof(T)), "cudaMalloc")) std::exit(1);
    owned.push_back(p);
    return p;
}

template<typename T> T* upload(const std::vector<T>& host, std::vector<void*>& owned) {
    T* p = dev_alloc<T>(host.size(), owned);
    if (!ck(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload")) std::exit(1);
    return p;
}

std::vector<float> random_floats(size_t count, float scale, std::mt19937& rng) {
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> values(count);
    for (float& x : values) x = normal(rng);
    return values;
}

uint16_t bf16(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

std::vector<uint16_t> random_bf16(size_t count, float scale, std::mt19937& rng) {
    std::vector<float> values = random_floats(count, scale, rng);
    std::vector<uint16_t> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = bf16(values[i]);
    return out;
}

struct Output {
    float *h = nullptr, *gate = nullptr, *beta = nullptr, *y = nullptr, *o = nullptr, *gates = nullptr;
    uint16_t* y16 = nullptr;
    void* yq = nullptr;
};

struct Batch {
    std::vector<void*> owned;
    float *state = nullptr, *qkv = nullptr, *conv_w = nullptr, *x = nullptr, *dt = nullptr, *ssm_a = nullptr,
          *z = nullptr, *gamma = nullptr;
    uint16_t *w_alpha = nullptr, *w_beta = nullptr;
    SegRow* rows = nullptr;
    Output actual, reference;
    DecRecArgs args{};
    int n_rows = 0;
    std::vector<int> segment_lengths;
    size_t output_o_floats = 0, output_gates_floats = 0;

    Batch(const std::vector<int>& lengths, std::mt19937& rng) : n_rows(0), segment_lengths(lengths) {
        for (int n : lengths) n_rows += n;
        const size_t state_count = (size_t) lengths.size() * kStateFloats;
        state = upload(random_floats(state_count, 0.03f, rng), owned);
        qkv = upload(random_floats((size_t) n_rows * C, 0.03f, rng), owned);
        conv_w = upload(random_floats((size_t) C * 4, 0.1f, rng), owned);
        x = upload(random_floats((size_t) n_rows * N, 0.1f, rng), owned);
        w_alpha = upload(random_bf16((size_t) HV * N, 0.02f, rng), owned);
        w_beta = upload(random_bf16((size_t) HV * N, 0.02f, rng), owned);
        dt = upload(random_floats(HV, 0.2f, rng), owned);
        ssm_a = upload(random_floats(HV, 0.1f, rng), owned);
        z = upload(random_floats((size_t) n_rows * ZV, 0.1f, rng), owned);
        gamma = upload(random_floats(S, 0.1f, rng), owned);

        std::vector<SegRow> row_data((size_t) n_rows);
        int row0 = 0;
        for (size_t seg = 0; seg < lengths.size(); ++seg) {
            const int n = lengths[seg];
            float* seg_state = state + seg * kStateFloats;
            for (int j = 0; j < n; ++j)
                row_data[(size_t) row0 + j] = SegRow{seg_state, row0, j, n, n, (int32_t) seg, j, nullptr};
            row0 += n;
        }
        rows = upload(row_data, owned);

        actual = make_output((size_t) n_rows, true);
        reference = make_output((size_t) n_rows, false);
        args.state = state;
        args.qkv = qkv;
        args.conv_w = conv_w;
        args.x = x;
        args.w_alpha = w_alpha;
        args.w_beta = w_beta;
        args.dt = dt;
        args.ssm_a = ssm_a;
        args.z = z;
        args.gamma = gamma;
        args.h = actual.h;
        args.gate = actual.gate;
        args.beta = actual.beta;
        args.y = actual.y;
        args.y16 = actual.y16;
        args.o = actual.o;
        args.yq = actual.yq;
        args.C = C; args.n_embd = N; args.h_k = HK; args.h_v = HV; args.eps = kEps;
    }

    ~Batch() { for (void* p : owned) cudaFree(p); }
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;

    Output make_output(size_t rows_count, bool workspace) {
        Output out;
        out.h = dev_alloc<float>(rows_count * C, owned);
        out.gate = dev_alloc<float>(rows_count * HV, owned);
        out.beta = dev_alloc<float>(rows_count * HV, owned);
        out.y = dev_alloc<float>(rows_count * ZV, owned);
        out.y16 = dev_alloc<uint16_t>(rows_count * ZV, owned);
        out.yq = dev_alloc<uint8_t>(rows_count * kYqRowBytes, owned);
        if (workspace) {
            output_o_floats = rows_count * S * HV;
            output_gates_floats = 2 * rows_count * HV;
            out.o = dev_alloc<float>(output_o_floats, owned);
            out.gates = dev_alloc<float>(output_gates_floats, owned);
        }
        return out;
    }

    void clear(Output& out, cudaStream_t stream) const {
        if (!ck(cudaMemsetAsync(out.h, 0xff, (size_t) n_rows * C * sizeof(float), stream), "clear h") ||
            !ck(cudaMemsetAsync(out.gate, 0xff, (size_t) n_rows * HV * sizeof(float), stream), "clear gate") ||
            !ck(cudaMemsetAsync(out.beta, 0xff, (size_t) n_rows * HV * sizeof(float), stream), "clear beta") ||
            !ck(cudaMemsetAsync(out.y, 0xff, (size_t) n_rows * ZV * sizeof(float), stream), "clear y") ||
            !ck(cudaMemsetAsync(out.y16, 0xff, (size_t) n_rows * ZV * sizeof(uint16_t), stream), "clear y16") ||
            !ck(cudaMemsetAsync(out.yq, 0xff, (size_t) n_rows * kYqRowBytes, stream), "clear yq")) std::exit(1);
    }
};

void reference_segments(Batch& batch, cudaStream_t stream) {
    Output& out = batch.reference;
    batch.clear(out, stream);
    int row0 = 0;
    for (size_t seg = 0; seg < batch.segment_lengths.size(); ++seg) {
        DecRecArgs a = batch.args;
        a.state = batch.state + seg * kStateFloats;
        a.qkv = batch.qkv + (size_t) row0 * C;
        a.x = batch.x + (size_t) row0 * N;
        a.z = batch.z + (size_t) row0 * ZV;
        a.h = out.h + (size_t) row0 * C;
        a.gate = out.gate + (size_t) row0 * HV;
        a.beta = out.beta + (size_t) row0 * HV;
        a.y = out.y + (size_t) row0 * ZV;
        a.y16 = out.y16 + (size_t) row0 * ZV;
        a.yq = (uint8_t*) out.yq + (size_t) row0 * kYqRowBytes;
        a.o = batch.actual.o;  // distinct workspace from the segmented path; calls are sequential on this stream
        dec_gdn_rec(a, batch.segment_lengths[seg], stream, DecRecWorkspace{batch.output_o_floats, nullptr, 0});
        row0 += batch.segment_lengths[seg];
    }
}

bool same_bytes(const char* label, const void* a, const void* b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    if (!ck(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost), label) ||
        !ck(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost), label)) return false;
    size_t diff = 0;
    for (size_t i = 0; i < bytes; ++i) diff += x[i] != y[i];
    if (diff) std::fprintf(stderr, "gdn_sm86_stream_graph_parity: %s differs in %zu bytes\n", label, diff);
    return diff == 0;
}

bool compare(Batch& batch, const char* phase) {
    const Output& a = batch.actual;
    const Output& b = batch.reference;
    const size_t r = (size_t) batch.n_rows;
    const bool ok = same_bytes("h", a.h, b.h, r * C * sizeof(float)) &&
                    same_bytes("gate", a.gate, b.gate, r * HV * sizeof(float)) &&
                    same_bytes("beta", a.beta, b.beta, r * HV * sizeof(float)) &&
                    same_bytes("y", a.y, b.y, r * ZV * sizeof(float)) &&
                    same_bytes("y16", a.y16, b.y16, r * ZV * sizeof(uint16_t)) &&
                    same_bytes("yq", a.yq, b.yq, r * kYqRowBytes);
    std::printf("  %s, %d rows, %d segments: %s\n", phase, batch.n_rows, (int) batch.segment_lengths.size(),
                ok ? "bitwise parity" : "FAILED");
    return ok;
}

struct Graph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph() = default;
};

bool capture_segmented(Batch& batch, cudaStream_t stream, Graph& graph) {
    if (!ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin segmented capture")) return false;
    dec_gdn_rec_seg(batch.args, batch.rows, 0, batch.n_rows, kSegmentRows, stream, nullptr, 0, 0,
                    DecRecWorkspace{batch.output_o_floats, batch.actual.gates, batch.output_gates_floats});
    if (!ck(cudaStreamEndCapture(stream, &graph.graph), "end segmented capture")) return false;
    return ck(cudaGraphInstantiate(&graph.exec, graph.graph, 0), "instantiate segmented graph");
}

bool capture_dense(Batch& batch, cudaStream_t stream, Graph& graph) {
    if (!ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin dense capture")) return false;
    DecRecArgs a = batch.args;
    a.state = batch.state;
    dec_gdn_rec(a, kSegmentRows, stream, DecRecWorkspace{batch.output_o_floats, nullptr, 0});
    if (!ck(cudaStreamEndCapture(stream, &graph.graph), "end dense capture")) return false;
    return ck(cudaGraphInstantiate(&graph.exec, graph.graph, 0), "instantiate dense graph");
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        cudaGetLastError();
        std::puts("gdn_sm86_stream_graph_parity: no CUDA device, skipped");
        return 77;
    }
    int device = 0, major = 0, minor = 0;
    if (!ck(cudaGetDevice(&device), "cudaGetDevice") ||
        !ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "compute capability") ||
        !ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "compute capability")) return 1;
    if (major != 8 || minor != 6) {
        std::puts("gdn_sm86_stream_graph_parity: requires SM86, skipped");
        return 77;
    }

    cudaStream_t streams[4] = {};
    if (!ck(cudaStreamCreateWithFlags(&streams[0], cudaStreamNonBlocking), "stream A") ||
        !ck(cudaStreamCreateWithFlags(&streams[1], cudaStreamNonBlocking), "stream B") ||
        !ck(cudaStreamCreateWithFlags(&streams[2], cudaStreamNonBlocking), "stream C") ||
        !ck(cudaStreamCreateWithFlags(&streams[3], cudaStreamNonBlocking), "reference stream")) return 1;

    std::mt19937 rng(20261213);
    const std::vector<int> segment_lengths(kSegments, kRows / kSegments);
    Batch segmented(segment_lengths, rng);
    Batch dense({16}, rng);
    Batch dense_peer({16}, rng);
    dense.args.o = nullptr;
    dense_peer.args.o = nullptr;
    reference_segments(segmented, streams[3]);
    reference_segments(dense, streams[3]);
    reference_segments(dense_peer, streams[3]);
    if (!ck(cudaStreamSynchronize(streams[3]), "reference sync")) return 1;

    segmented.clear(segmented.actual, streams[0]);
    dense.clear(dense.actual, streams[1]);
    dense_peer.clear(dense_peer.actual, streams[2]);
    dec_gdn_rec_seg(segmented.args, segmented.rows, 0, segmented.n_rows, kSegmentRows, streams[0], nullptr, 0, 0,
                    DecRecWorkspace{segmented.output_o_floats, segmented.actual.gates, segmented.output_gates_floats});
    dec_gdn_rec(dense.args, kSegmentRows, streams[1], DecRecWorkspace{dense.output_o_floats, nullptr, 0});
    dec_gdn_rec(dense_peer.args, kSegmentRows, streams[2], DecRecWorkspace{dense_peer.output_o_floats, nullptr, 0});
    if (!ck(cudaStreamSynchronize(streams[0]), "concurrent segmented sync") ||
        !ck(cudaStreamSynchronize(streams[1]), "concurrent dense sync")) return 1;
    if (!ck(cudaStreamSynchronize(streams[2]), "concurrent dense peer sync")) return 1;
    bool pass = compare(segmented, "concurrent segmented launch") && compare(dense, "concurrent dense launch") &&
                compare(dense_peer, "concurrent dense peer launch");

    Graph graph_segmented, graph_dense, graph_dense_peer;
    if (!capture_segmented(segmented, streams[0], graph_segmented) ||
        !capture_dense(dense, streams[1], graph_dense) || !capture_dense(dense_peer, streams[2], graph_dense_peer)) return 1;
    const int graph_replays = kRows > 48 ? 1 : 2;
    for (int replay = 0; replay < graph_replays; ++replay) {
        segmented.clear(segmented.actual, streams[0]);
        dense.clear(dense.actual, streams[1]);
        dense_peer.clear(dense_peer.actual, streams[2]);
        if (!ck(cudaGraphLaunch(graph_segmented.exec, streams[0]), "launch segmented graph") ||
            !ck(cudaGraphLaunch(graph_dense.exec, streams[1]), "launch dense graph") ||
            !ck(cudaGraphLaunch(graph_dense_peer.exec, streams[2]), "launch dense peer graph") ||
            !ck(cudaStreamSynchronize(streams[0]), "segmented graph sync") ||
            !ck(cudaStreamSynchronize(streams[1]), "dense graph sync") ||
            !ck(cudaStreamSynchronize(streams[2]), "dense peer graph sync")) return 1;
        char label[64];
        std::snprintf(label, sizeof label, "concurrent graph replay %d segmented", replay + 1);
        pass = compare(segmented, label) && pass;
        std::snprintf(label, sizeof label, "concurrent graph replay %d dense", replay + 1);
        pass = compare(dense, label) && pass;
        std::snprintf(label, sizeof label, "concurrent graph replay %d dense peer", replay + 1);
        pass = compare(dense_peer, label) && pass;
    }

    for (cudaStream_t stream : streams) ck(cudaStreamDestroy(stream), "destroy stream");
    std::puts(pass ? "gdn_sm86_stream_graph_parity: PASS" : "gdn_sm86_stream_graph_parity: FAIL");
    return pass ? 0 : 1;
}
