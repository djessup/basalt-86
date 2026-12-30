// the launch's value heads under the head map; -1 when the map is out of range
static int mapped_heads(const DecRecArgs& a) {
    if (a.nk == 0) return a.h_v;
    if (a.nk < 0 || a.k0 < 0 || a.k0 + a.nk > a.h_k) return -1;
    return a.nk * (a.h_v / a.h_k);
}

bool dec_gdn_rec_supported(int n_embd) { return n_embd == 2048 || n_embd == 2560 || n_embd == 5120; }

// the kernel for a block width: NJ = n_embd / 256
template<template<int, int> class K, int NJ, class L>
static void by_rows(int max_t, L launch) {
    if (max_t <= 2) launch(K<2, NJ>::f); else if (max_t <= 4) launch(K<4, NJ>::f); else if (max_t <= 8) launch(K<8, NJ>::f);
    else launch(K<16, NJ>::f);
}
template<template<int, int> class K, class L>
static void by_width(int n_embd, int max_t, L launch) {
    if (n_embd == 5120) by_rows<K, 20>(max_t, launch);
    else if (n_embd == 2048) by_rows<K, 8>(max_t, launch);
    else by_rows<K, 10>(max_t, launch);
}
#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ> struct RecK { static constexpr auto f = rec_kernel<MAXT, NJ>; };
template<int MAXT, int NJ> struct PairK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, false>; };
template<int MAXT, int NJ> struct PairTreeK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, true>; };
template<int MAXT, int NJ> struct SegK { static constexpr auto f = rec_seg_kernel<MAXT, NJ>; };
#else
static void require_o_scratch(const char* op, DecRecArgs& a, size_t need, size_t have) {
    if (!a.o) a.o = a.y;
    if (!a.o || have < need) {
        basalt::log::error("basalt", "%s: O scratch needs %zu floats, has %zu", op, need, have);
        std::exit(1);
    }
}
#endif
template<int MAXT, int NJ> struct SplitK { static constexpr auto f = rec_split_kernel<MAXT, NJ>; };

#if !DM_REC_NO_CLUSTERS
// At two resident blocks per SM, pairing fits the 48 heads in one wave on
// 48..95 SMs. Above that the ordinary grid already fits. Preserve the
// one-head block numbering for callers collecting per-block timestamps.
static bool pair_heads() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int previous = -1, sms = 0;
    if (dev != previous) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
        previous = dev;
    }
    return sms >= 48 && sms < 96;
}

template<int NJ>
static void launch_tree32(const DecRecArgs& a, int n_tok, dim3 grid, dim3 block, cudaStream_t s) {
    constexpr size_t smem = sizeof(RecSmem<NJ, 32>);
    static const auto status = cudaFuncSetAttribute(rec_tree32_kernel<NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (status != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec: %s", cudaGetErrorString(status)); std::exit(1); }
    launch_pdl(rec_tree32_kernel<NJ>, grid, block, smem, s, a, n_tok);
}

#endif

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream, DecRecWorkspace workspace) {
    if (n_tok < 1 || n_tok > kRecBlockRows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
#if !DM_REC_NO_CLUSTERS
    (void) workspace;
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > kSegMaxT) {
        if (a.n_embd == 2048) launch_tree32<8>(a, n_tok, grid, block, s);
        else if (a.n_embd == 2560) launch_tree32<10>(a, n_tok, grid, block, s);
        else launch_tree32<20>(a, n_tok, grid, block, s);
    } else if (a.n_embd == 5120 && mapped_heads(a) == 48 && !a.stamps && pair_heads()) {
        const auto launch = [&](auto k) { launch_pdl(k, dim3(grid.x / 2), dim3(2 * S), 0, s, a, n_tok); };
        if (a.tree_parent) by_rows<PairTreeK, 20>(n_tok, launch);
        else by_rows<PairK, 20>(n_tok, launch);
    } else {
        by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec: %s", cudaGetErrorString(e)); std::exit(1); }
#else
    DecRecArgs a2 = a;
    const size_t o_need = (size_t) n_tok * S * (size_t) mapped_heads(a);
    require_o_scratch("dec_gdn_rec", a2, o_need, workspace.o_floats);
    dec_gdn_rec_split(a2, n_tok, stream);
    dec_gdn_rec_norm(a2, n_tok, stream);
#endif
}

void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream,
                     const SegDst* dst, size_t off_c, size_t off_hv, DecRecWorkspace workspace) {
    if (n_rows < 1 || max_n < 1 || max_n > kSegMaxT || !rows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 ||
        a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg: invalid arguments");
        std::exit(1);
    }
#if !DM_REC_NO_CLUSTERS
    (void) workspace;
    const dim3 grid((unsigned) (a.h_v * 4), (unsigned) n_rows), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<SegK>(a.n_embd, max_n, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, rows, state_off, dst, off_c, off_hv); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg: %s", cudaGetErrorString(e)); std::exit(1); }
#else
    DecRecArgs a2 = a;
    const size_t o_need = (size_t) n_rows * S * (size_t) a.h_v;
    const size_t gates_need = (size_t) 2 * n_rows * (size_t) a.h_v;
    require_o_scratch("dec_gdn_rec_seg", a2, o_need, workspace.o_floats);
    if (!workspace.gates_scratch || workspace.gates_scratch_floats < gates_need) {
        basalt::log::error("basalt", "dec_gdn_rec_seg: gates scratch needs %zu floats, has %zu", gates_need,
                           workspace.gates_scratch_floats);
        std::exit(1);
    }
    dec_gdn_gates(a2, n_rows, workspace.gates_scratch, stream);
    dec_gdn_rec_seg_split(a2, rows, state_off, n_rows, max_n, n_rows, stream, dst, off_c, off_hv, workspace.gates_scratch);
#endif
}

void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream) {
    if (n_tok < 1 || n_tok > kDecBatchRows || !gates || !dec_gdn_rec_supported(a.n_embd) || a.h_v < 1) {
        basalt::log::error("basalt", "dec_gdn_gates: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) ((n_tok + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) launch_pdl(gates_kernel<20>, grid, dim3(128), 0, s, a, n_tok, gates);
    else if (a.n_embd == 2048) launch_pdl(gates_kernel<8>, grid, dim3(128), 0, s, a, n_tok, gates);
    else launch_pdl(gates_kernel<10>, grid, dim3(128), 0, s, a, n_tok, gates);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_gates: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_seg_split(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                           void* stream, const SegDst* dst, size_t off_c, size_t off_hv, const float* gates) {
    if (n_rows < 1 || max_n < 1 || max_n > kSegMaxT || n_tok < 1 || n_tok > kDecBatchRows || !rows || !a.o || !gates ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg_split: invalid arguments");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const auto launch = [&](auto conv, auto rec) {
        launch_pdl(conv, dim3((unsigned) (a.h_k + a.h_v), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv,
                   gates, n_tok);
        launch_pdl(rec, dim3((unsigned) (a.h_v * 4), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv, gates,
                   n_tok);
    };
    if (max_n <= 2) launch(seg_conv_kernel<2>, rec_split_seg_kernel<2>);
    else if (max_n <= 4) launch(seg_conv_kernel<4>, rec_split_seg_kernel<4>);
    else if (max_n <= 8) launch(seg_conv_kernel<8>, rec_split_seg_kernel<8>);
    else launch(seg_conv_kernel<16>, rec_split_seg_kernel<16>);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg_split: %s", cudaGetErrorString(e)); std::exit(1); }
    dec_gdn_rec_norm(a, n_tok, stream);
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kRecBlockRows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.o ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > kSegMaxT) {
        const auto launch = [&](auto nj) {
        constexpr int NJ = decltype(nj)::value;
        constexpr size_t smem = sizeof(RecSmem<NJ, 32, true>);
        static std::atomic<bool> attr_set[64]{};
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
            basalt::log::error("basalt", "dec_gdn_rec_split: unable to get current device for shared memory");
            std::exit(1);
        }
        if (!attr_set[device].load(std::memory_order_acquire)) {
            const cudaError_t attr = cudaFuncSetAttribute(rec_split32_kernel<NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                          (int) smem);
            if (attr != cudaSuccess) {
                basalt::log::error("basalt", "dec_gdn_rec_split: %s", cudaGetErrorString(attr));
                std::exit(1);
            }
            attr_set[device].store(true, std::memory_order_release);
        }
        launch_pdl(rec_split32_kernel<NJ>, grid, block, smem, s, a, n_tok);
        };
        if (a.n_embd == 2048) launch(std::integral_constant<int, 8>{});
        else if (a.n_embd == 2560) launch(std::integral_constant<int, 10>{});
        else launch(std::integral_constant<int, 20>{});
    } else {
        by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_split: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_norm: %s", cudaGetErrorString(e)); std::exit(1); }
}
