// Conservative SM86 implementation of the existing FP8 hyperconnection contract.
// Based on tests/models/qwen4exp/kernels/hc_fp8_mix_ref_parity.cu's reference arithmetic.
// Included in hc_fp8_mix.cu's anonymous namespace after Read and Mode.
// One CTA owns one token: no global scratch, inter-CTA wait, or capture-time allocation.
// Not a throughput kernel. Quality and GPU parity must be measured before pack enablement.

__device__ __forceinline__ float sm86_e4m3(uint8_t code) {
    const unsigned e = (code >> 3) & 15u, m = code & 7u;
    if (e == 15 && m == 7) return __uint_as_float(0x7fc00000u);
    const float v = e == 0 ? float(m) * (1.f / 512.f)
                            : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return code & 128u ? -v : v;
}
__device__ __forceinline__ float sm86_bf(uint16_t v) {
    return __uint_as_float(unsigned(v) << 16);
}
__device__ __forceinline__ float sm86_wsum(float v) {
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}
__device__ __forceinline__ float sm86_wmax(float v) {
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}
__device__ __forceinline__ float sm86_bsum(float v, float* tmp) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = sm86_wsum(v);
    if (lane == 0) tmp[warp] = v;
    __syncthreads();
    const float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    __syncthreads();
    return sum;
}
__device__ __forceinline__ float sm86_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void hc_fp8_reference_sm86(Inputs o, Fp8Copy down, Fp8Copy up,
                                     const Bf* inject, float* inject_out, float* mixed, Mode mode) {
    constexpr int H = G::kWidth, D = G::kTotal, LR = G::kRank, P = hi::kDownParts, Seg = D / P;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t base = size_t(t) * D;
    __shared__ float xn[D], scales[P], lo[LR], ls, tmp[8];
    __shared__ uint8_t codes[D], lq[LR];
    // R' and stream-local normalization, with the reference's BF16 rounding point.
    for (int s = 0; s < G::kStreams; ++s) {
        float sum = 0.f;
        for (int d = tid; d < H; d += 256) {
            const int k = s * H + d;
            float v = o.R[base + k];
            if (mode != Mode::None) {
                float b = 0.f;
                if (mode == Mode::Block) b = o.bo[size_t(t) * H + d];
                else {
                    for (int j = 0; j < o.c_k; ++j)
                        b = fmaf(o.c_w[t * o.c_k + j], o.c_parts[(size_t(t) * o.c_k + j) * H + d], b);
                    if (o.c_shared) b += o.c_shared[size_t(t) * H + d];
                }
                v = fmaf(b, 2.f * sm86_sigmoid(o.inj_prev[t * G::kStreams + s] * .25f), v);
            }
            o.R_out[base + k] = v;
            xn[k] = v;
            sum = fmaf(v, v, sum);
        }
        const float inv = rsqrtf(sm86_bsum(sum, tmp) / H + o.epsilon);
        for (int d = tid; d < H; d += 256) {
            const int k = s * H + d;
            xn[k] = __bfloat162float(__float2bfloat16_rn(xn[k] * inv * o.w_norm[k]));
        }
        __syncthreads();
    }
    // Injection dot products remain BF16 weights times BF16 normalized activations.
    if (inject && warp < G::kStreams) {
        float dot = 0.f;
        for (int k = lane; k < D; k += 32)
            dot = fmaf(xn[k], __bfloat162float(inject[warp * D + k]), dot);
        dot = sm86_wsum(dot);
        if (lane == 0) inject_out[t * G::kStreams + warp] = dot;
    }
    // One E4M3 activation scale per 512-element segment, as in the upstream reference.
    for (int p = warp; p < P; p += 8) {
        float mx = 0.f;
        for (int k = lane; k < Seg; k += 32) mx = fmaxf(mx, fabsf(xn[p * Seg + k]));
        const float sc = sm86_wmax(mx) / 448.f;
        if (lane == 0) scales[p] = sc;
        for (int k = lane; k < Seg; k += 32)
            codes[p * Seg + k] = __nv_cvt_float_to_fp8(sc > 0.f ? xn[p * Seg + k] / sc : 0.f,
                                                     __NV_SATFINITE, __NV_E4M3);
    }
    __syncthreads();
    for (int row = warp; row < LR; row += 8) {
        float dot = 0.f;
        for (int p = 0; p < P; ++p) {
            float part = 0.f;
            for (int k = lane; k < Seg; k += 32) {
                const int col = p * Seg + k;
                part = fmaf(sm86_e4m3(codes[col]), sm86_e4m3(down.codes[size_t(row) * D + col]), part);
            }
            dot = fmaf(sm86_wsum(part), scales[p], dot);
        }
        const float z = dot * sm86_bf(down.scales[row]) * .25f;
        if (lane == 0) lo[row] = z * sm86_sigmoid(z);
    }
    __syncthreads();
    if (warp == 0) {
        float mx = 0.f;
        for (int k = lane; k < LR; k += 32) mx = fmaxf(mx, fabsf(lo[k]));
        const float sc = sm86_wmax(mx) / 448.f;
        if (lane == 0) ls = sc;
        for (int k = lane; k < LR; k += 32)
            lq[k] = __nv_cvt_float_to_fp8(sc > 0.f ? lo[k] / sc : 0.f, __NV_SATFINITE, __NV_E4M3);
    }
    __syncthreads();
    for (int d = warp; d < H; d += 8) {
        float value = 0.f;
        for (int s = 0; s < G::kStreams; ++s) {
            const int row = s * H + d;
            float dot = 0.f;
            for (int k = lane; k < LR; k += 32)
                dot = fmaf(sm86_e4m3(lq[k]), sm86_e4m3(up.codes[size_t(row) * LR + k]), dot);
            const float z = sm86_wsum(dot) * ls * sm86_bf(up.scales[row]);
            value = fmaf(xn[row], sm86_sigmoid(z), value);
        }
        if (lane == 0) mixed[size_t(t) * H + d] = value * .25f;
    }
}

void launch_sm86_reference(const Read& r, Mode mode, cudaStream_t stream) {
    hc_fp8_reference_sm86<<<r.in.columns, 256, 0, stream>>>(r.in, r.down, r.up, r.inject, r.inject_out, r.mixed, mode);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}
