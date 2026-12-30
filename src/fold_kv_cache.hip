// Fold-KV v4.4 host runtime & kernel dispatch (compiled with -ffp-contract=off).
#include "kvfold/cache.hpp"
#include "fold_kv_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <vector>

namespace kvfold {
namespace {

static inline void resolve_layout(Layout l, int Hkv, int d, size_t & rs, size_t & hs) {
    rs = l.row_stride  ? l.row_stride  : (size_t) Hkv * d;
    hs = l.head_stride ? l.head_stride : (size_t) d;
}

} // namespace

struct FoldKvCache::Impl {
    Geometry        geom{};
    Config          cfg{};
    Allocator       allocator{};
    Logger          logger{};
    detail::Strides st{};

    int    G               = 1;
    int    max_chunks      = 0;
    int    max_splits      = 0;
    int    packed_chunks   = 0;
    int    sel_stride_step = 0;
    int    sel_valid_M     = -1;
    int    h32_k_start     = 0;
    float  inv_n_ir        = 0.0f;
    size_t alloc_bytes     = 0;
    bool   mu_ready        = false;
    bool   ready           = false;
    bool   logged_active   = false;
    bool   logged_gather   = false;
    bool   logged_mqa      = false;

    // Precomputed RoPE frequencies & M_IR mask
    float * d_rope_freq = nullptr; // [rope_dims/2]
    float * d_ir_mask   = nullptr; // [d]
    float * d_mu        = nullptr; // [Hkv, d]

    // Pre-RoPE Lloyd-Max 3-bit K / (3-bit or 2-bit) V cold archive
    uint32_t * d_k_codes     = nullptr;
    __half   * d_k_low       = nullptr;
    __half   * d_k_alpha     = nullptr;
    uint32_t * d_v_codes     = nullptr;
    __half   * d_v_low       = nullptr;
    __half   * d_v_alpha     = nullptr;
    __half   * d_v_page_mean = nullptr; // [Hkv, max_chunks, d] (for zero-drop residual)

    // 16-token sub-block centered M_IR INT8 radar + isotropic variance spread
    int8_t * d_c_cent_i8 = nullptr;
    float  * d_c_scale   = nullptr;
    float  * d_c_spread  = nullptr;

    // Per-decode-step routing & split-K scratch
    float   * d_q_scaled    = nullptr; // [Hkv, G, d]
    float   * d_q_pre_ir    = nullptr; // [Hkv, G, d]
    int8_t  * d_q_ir_i8     = nullptr; // [Hkv, G, d]
    float   * d_q_ir_scale  = nullptr; // [Hkv, G]
    float   * d_q_ir_nrm2   = nullptr; // [Hkv, G]
    float   * d_page_scores = nullptr; // [Hkv, max_chunks]
    int32_t * d_sel_pages   = nullptr; // [Hkv, MAX_K]
    float   * d_sel_delta   = nullptr; // [Hkv, MAX_K]
    int32_t * d_k_eff       = nullptr; // [Hkv]
    float   * d_part_acc    = nullptr; // [Hkv, max_splits, G, d]
    float   * d_part_ml     = nullptr; // [Hkv, max_splits, G, 2]

    void logf(const char * fmt, ...) const {
        if (!logger.fn) return;
        char buf[512];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        logger.fn(buf, logger.ctx);
    }

    template <typename T>
    bool alloc_buf(T *& ptr, size_t nbytes, size_t & total) {
        if (allocator.alloc) {
            void * p = allocator.alloc(nbytes, allocator.ctx);
            if (!p) return false;
            ptr = static_cast<T *>(p);
        } else {
            if (hipMalloc(&ptr, nbytes) != hipSuccess) return false;
        }
        total += nbytes;
        return true;
    }

    template <typename T>
    void free_buf(T *& ptr) {
        if (!ptr) return;
        if (allocator.free) {
            allocator.free(ptr, allocator.ctx);
        } else {
            (void) hipFree(ptr);
        }
        ptr = nullptr;
    }

    void free_all() {
        free_buf(d_rope_freq); free_buf(d_ir_mask); free_buf(d_mu);
        free_buf(d_k_codes); free_buf(d_k_low); free_buf(d_k_alpha);
        free_buf(d_v_codes); free_buf(d_v_low); free_buf(d_v_alpha); free_buf(d_v_page_mean);
        free_buf(d_c_cent_i8); free_buf(d_c_scale); free_buf(d_c_spread);
        free_buf(d_q_scaled); free_buf(d_q_pre_ir); free_buf(d_q_ir_i8);
        free_buf(d_q_ir_scale); free_buf(d_q_ir_nrm2);
        free_buf(d_page_scores); free_buf(d_sel_pages); free_buf(d_sel_delta); free_buf(d_k_eff);
        free_buf(d_part_acc); free_buf(d_part_ml);
        G               = 1;
        max_chunks      = 0;
        max_splits      = 0;
        packed_chunks   = 0;
        sel_stride_step = 0;
        sel_valid_M     = -1;
        h32_k_start     = 0;
        inv_n_ir        = 0.0f;
        alloc_bytes     = 0;
        mu_ready        = false;
        ready           = false;
        logged_active   = false;
        logged_gather   = false;
        logged_mqa      = false;
    }

    ~Impl() { free_all(); }
};

FoldKvCache::FoldKvCache() : impl_(new Impl()) {}
FoldKvCache::~FoldKvCache() { delete impl_; }

FoldKvCache::FoldKvCache(FoldKvCache && other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

FoldKvCache & FoldKvCache::operator=(FoldKvCache && other) noexcept {
    if (this != &other) {
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

bool   FoldKvCache::ready() const         { return impl_ && impl_->ready; }
size_t FoldKvCache::bytes() const         { return impl_ ? impl_->alloc_bytes : 0; }
int    FoldKvCache::packed_chunks() const { return impl_ ? impl_->packed_chunks : 0; }

bool FoldKvCache::init(const Geometry & geom, const Config & cfg,
                       Allocator allocator, Logger logger) {
    if (!impl_) impl_ = new Impl();
    impl_->free_all();

    if (allocator.alloc && !allocator.free) return false;
    if (geom.n_head_kv <= 0 || geom.head_dim <= 0 ||
        geom.head_dim > MAX_D || (geom.head_dim % 64) != 0 ||
        geom.max_ctx <= 0) {
        return false;
    }

    const int G = geom.n_head / geom.n_head_kv;
    if (!cfg.skip_radar && (G <= 0 || G > MAX_G || geom.n_head != G * geom.n_head_kv)) {
        return false;
    }

    impl_->allocator = allocator;
    impl_->logger    = logger;
    impl_->G         = std::max(1, G);

    Geometry g = geom;
    g.rope_dims       = std::max(0, std::min(g.head_dim, g.rope_dims & ~1));
    g.rope_base       = (g.rope_base > 0.0f) ? g.rope_base : 10000.0f;
    g.custom_inv_freq = nullptr; // do not retain caller pointer past init()
    impl_->geom       = g;

    Config c = cfg;
    c.sink_tokens      = std::max(0, std::min(HOT_RING_LEN, c.sink_tokens));
    c.hot_window_pages = std::max(1, c.hot_window_pages);
    c.k_min            = std::max(1, std::min(MAX_K, c.k_min));
    c.k_max            = std::max(c.k_min, std::min(MAX_K, c.k_max));
    c.pr_tau           = (c.pr_tau > 0.01f) ? c.pr_tau : 0.7f;
    c.pr_gamma         = (c.pr_gamma > 0.0f) ? c.pr_gamma : 1.5f;
    c.ht_tail          = std::max(0, std::min(8, c.ht_tail));
    c.res_var_scale    = std::max(0.0f, std::min(1.0f, c.res_var_scale));
    c.sel_stride       = std::max(1, std::min(16, c.sel_stride));
    impl_->cfg         = c;

    impl_->h32_k_start = (g.rope_dims + 31) & ~31;
    impl_->max_chunks  = std::max(16, (g.max_ctx + CHUNK_SIZE - 1) / CHUNK_SIZE + 2);

    const int head_dim   = g.head_dim;
    const int words      = kivi3_words(head_dim);
    const int v_words    = c.v2bit ? v2_words(head_dim) : words;
    const int n_vg       = head_dim / V_GROUP_SIZE;
    const int max_hot_s  = (c.sink_tokens + (c.hot_window_pages + 2) * CHUNK_SIZE + CHUNK_SIZE - 1) / CHUNK_SIZE;
    const int max_cold_s = std::min(MAX_K, c.k_max + c.ht_tail);
    impl_->max_splits    = max_hot_s + max_cold_s + (c.use_residual ? RES_SPLITS : 0);

    detail::Strides & st = impl_->st;
    st.k_codes   = (size_t) impl_->max_chunks * CHUNK_SIZE * words;
    st.v_codes   = (size_t) impl_->max_chunks * CHUNK_SIZE * v_words;
    st.k_meta    = (size_t) impl_->max_chunks * head_dim;
    st.v_meta    = (size_t) impl_->max_chunks * CHUNK_SIZE * n_vg;
    st.c_cent_i8 = (size_t) impl_->max_chunks * SUBBLOCKS * head_dim;
    st.c_scale   = (size_t) impl_->max_chunks * SUBBLOCKS;
    st.page_sc   = (size_t) impl_->max_chunks;

    const size_t Hkv = (size_t) g.n_head_kv;
    const int half   = g.rope_dims >> 1;

    size_t total = 0;
    auto alloc = [&](auto *& ptr, size_t nbytes) -> bool {
        return impl_->alloc_buf(ptr, nbytes, total);
    };

    if (!alloc(impl_->d_rope_freq,   (size_t) std::max(1, half) * sizeof(float)) ||
        !alloc(impl_->d_k_codes,     Hkv * st.k_codes   * sizeof(uint32_t)) ||
        !alloc(impl_->d_k_low,       Hkv * st.k_meta    * sizeof(__half)) ||
        !alloc(impl_->d_k_alpha,     Hkv * st.k_meta    * sizeof(__half)) ||
        !alloc(impl_->d_v_codes,     Hkv * st.v_codes   * sizeof(uint32_t)) ||
        !alloc(impl_->d_v_low,       Hkv * st.v_meta    * sizeof(__half)) ||
        !alloc(impl_->d_v_alpha,     Hkv * st.v_meta    * sizeof(__half))) {
        impl_->free_all();
        return false;
    }

    if (!c.skip_radar) {
        const size_t Gsz = (size_t) impl_->G;
        if (!alloc(impl_->d_ir_mask,     (size_t) head_dim * sizeof(float)) ||
            !alloc(impl_->d_mu,          Hkv * head_dim * sizeof(float)) ||
            (c.use_residual && !alloc(impl_->d_v_page_mean, Hkv * st.k_meta * sizeof(__half))) ||
            !alloc(impl_->d_c_cent_i8,   Hkv * st.c_cent_i8 * sizeof(int8_t)) ||
            !alloc(impl_->d_c_scale,     Hkv * st.c_scale   * sizeof(float)) ||
            (c.use_spread && !alloc(impl_->d_c_spread, Hkv * st.c_scale * sizeof(float))) ||
            !alloc(impl_->d_q_scaled,    Hkv * Gsz * head_dim * sizeof(float)) ||
            !alloc(impl_->d_q_pre_ir,    Hkv * Gsz * head_dim * sizeof(float)) ||
            !alloc(impl_->d_q_ir_i8,     Hkv * Gsz * head_dim * sizeof(int8_t)) ||
            !alloc(impl_->d_q_ir_scale,  Hkv * Gsz * sizeof(float)) ||
            !alloc(impl_->d_q_ir_nrm2,   Hkv * Gsz * sizeof(float)) ||
            !alloc(impl_->d_page_scores, Hkv * st.page_sc * sizeof(float)) ||
            !alloc(impl_->d_sel_pages,   Hkv * MAX_K * sizeof(int32_t)) ||
            !alloc(impl_->d_sel_delta,   Hkv * MAX_K * sizeof(float)) ||
            !alloc(impl_->d_k_eff,       Hkv * sizeof(int32_t)) ||
            !alloc(impl_->d_part_acc,    Hkv * (size_t) impl_->max_splits * Gsz * head_dim * sizeof(float)) ||
            !alloc(impl_->d_part_ml,     Hkv * (size_t) impl_->max_splits * Gsz * 2 * sizeof(float))) {
            impl_->free_all();
            return false;
        }
    }

    // Build RoPE frequencies and RoPE-invariant subspace mask M_IR:
    // I = { j < d_r/2 : theta_j * (B - 1) < pi/2 }, M_IR = I U (I + d_r/2) U [d_r, d_h).
    std::vector<float> h_freq((size_t) std::max(1, half), 0.0f);
    std::vector<float> h_mask((size_t) head_dim, 1.0f);
    const float theta_scale = (g.rope_dims > 0) ? powf(g.rope_base, -2.0f / (float) g.rope_dims) : 0.0f;
    int n_ir_dims = head_dim;
    for (int i = 0; i < half; ++i) {
        const float f = geom.custom_inv_freq ? geom.custom_inv_freq[i] : powf(theta_scale, (float) i);
        h_freq[(size_t) i] = f;
        if (f * (float) (CHUNK_SIZE - 1) >= 1.57079632679f) {
            h_mask[(size_t) i]        = 0.0f;
            h_mask[(size_t) (i + half)] = 0.0f;
            n_ir_dims -= 2;
        }
    }
    if (n_ir_dims <= 0) {
        std::fill(h_mask.begin(), h_mask.end(), 1.0f);
        n_ir_dims = head_dim;
    }
    impl_->inv_n_ir = 1.0f / (float) std::max(1, n_ir_dims);

    auto ok = [](hipError_t e) { return e == hipSuccess; };
    if (!ok(hipMemcpy(impl_->d_rope_freq, h_freq.data(), h_freq.size() * sizeof(float), hipMemcpyHostToDevice))) {
        impl_->free_all();
        return false;
    }
    if (!c.skip_radar) {
        if (!ok(hipMemcpy(impl_->d_ir_mask, h_mask.data(), h_mask.size() * sizeof(float), hipMemcpyHostToDevice)) ||
            !ok(hipMemset(impl_->d_mu, 0, Hkv * head_dim * sizeof(float)))) {
            impl_->free_all();
            return false;
        }
    }

    impl_->alloc_bytes = total;
    impl_->ready       = true;
    return true;
}

void FoldKvCache::reset() {
    if (!impl_ || !impl_->ready) return;
    impl_->packed_chunks   = 0;
    impl_->sel_stride_step = 0;
    impl_->sel_valid_M     = -1;
    impl_->mu_ready        = false;
}

void FoldKvCache::ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream,
                         bool is_ring, Layout layout) {
    if (!impl_ || !impl_->ready) return;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d   = g.head_dim;
    const int Hkv = g.n_head_kv;
    const int s   = std::min(c.sink_tokens, n_kv);
    const int M   = std::max(0, ((n_kv - s + CHUNK_SIZE - 1) / CHUNK_SIZE) - c.hot_window_pages);
    const int target_chunks = std::min(M, impl_->max_chunks);
    const int ring_mask = is_ring ? (HOT_RING_LEN - 1) : 0;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    if (target_chunks < impl_->packed_chunks) {
        reset();
    }
    if (impl_->packed_chunks >= target_chunks) return;

    const int start_ci = impl_->packed_chunks;
    const int num_new  = target_chunks - start_ci;

    if (!c.skip_radar && !impl_->mu_ready) {
        const int n_calib = std::min(target_chunks, 64);
        hipLaunchKernelGGL(
            detail::k_fold_v4_init_mu, dim3(Hkv), dim3(256), 0, stream,
            d_K, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
            Hkv, d, g.rope_dims, s, n_calib, ring_mask, kv_rs, kv_hs
        );
        impl_->mu_ready = true;
    }

    hipLaunchKernelGGL(
        detail::k_fold_v4_pack_batch, dim3(num_new, Hkv), dim3(256), 0, stream,
        d_K, d_V, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha, impl_->d_v_page_mean,
        impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->st,
        Hkv, d, g.rope_dims, s, start_ci, ring_mask,
        kv_rs, kv_hs, c.skip_radar ? 1 : 0, c.v2bit ? 1 : 0,
        impl_->h32_k_start, c.use_h32 ? 1 : 0, impl_->inv_n_ir
    );

    impl_->packed_chunks = target_chunks;
}

void FoldKvCache::materialize_prefill(__half * d_K_lin, __half * d_V_lin,
                                      const __half * d_K_hot, const __half * d_V_hot,
                                      int pbase, hipStream_t stream,
                                      Layout lin_layout, Layout hot_layout) {
    if (!impl_ || !impl_->ready || pbase <= 0) return;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d      = g.head_dim;
    const int Hkv    = g.n_head_kv;
    const int s      = std::min(c.sink_tokens, pbase);
    const int n_cold = impl_->packed_chunks;
    size_t lin_rs, lin_hs, hot_rs, hot_hs;
    resolve_layout(lin_layout, Hkv, d, lin_rs, lin_hs);
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    if (n_cold > 0) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_unpack_cold, dim3(n_cold, Hkv), dim3(256), 0, stream,
            impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
            impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
            impl_->d_rope_freq, d_K_lin, d_V_lin, impl_->st,
            Hkv, d, g.rope_dims, s, lin_rs, lin_hs, c.v2bit ? 1 : 0,
            impl_->h32_k_start, c.use_h32 ? 1 : 0
        );
    }

    const int cold_end = s + n_cold * CHUNK_SIZE;
    const int tail_n   = std::max(0, pbase - cold_end);
    const int n_hot    = s + tail_n;
    if (n_hot > 0) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_copy_hot_to_lin, dim3(n_hot, Hkv), dim3(256), 0, stream,
            d_K_hot, d_V_hot, d_K_lin, d_V_lin,
            Hkv, d, s, cold_end, n_hot, hot_rs, hot_hs, lin_rs, lin_hs
        );
    }
}

void FoldKvCache::ingest_prefill(const __half * d_K_lin, const __half * d_V_lin,
                                 __half * d_K_hot, __half * d_V_hot,
                                 int pbase, int nt, hipStream_t stream,
                                 Layout lin_layout, Layout hot_layout) {
    if (!impl_ || !impl_->ready || nt <= 0) return;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d    = g.head_dim;
    const int Hkv  = g.n_head_kv;
    const int n_kv = pbase + nt;
    const int hot_ring_cap = c.sink_tokens + HOT_RING_LEN;
    size_t lin_rs, lin_hs, hot_rs, hot_hs;
    resolve_layout(lin_layout, Hkv, d, lin_rs, lin_hs);
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    // 1. Pack any newly aged-out cold pages from linear prefill scratch into KIVI-3
    ingest(d_K_lin, d_V_lin, n_kv, stream, /*is_ring=*/false, lin_layout);

    // 2. Copy newly written tokens into compact FP16 hot ring buffer
    if (n_kv <= hot_ring_cap) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_copy_lin_to_hot, dim3(nt, Hkv), dim3(256), 0, stream,
            d_K_lin, d_V_lin, d_K_hot, d_V_hot,
            Hkv, d, c.sink_tokens, pbase, nt, lin_rs, lin_hs, hot_rs, hot_hs
        );
    } else {
        if (pbase < c.sink_tokens) {
            const int n_sink = std::min(c.sink_tokens, n_kv) - pbase;
            if (n_sink > 0) {
                hipLaunchKernelGGL(
                    detail::k_fold_v4_copy_lin_to_hot, dim3(n_sink, Hkv), dim3(256), 0, stream,
                    d_K_lin, d_V_lin, d_K_hot, d_V_hot,
                    Hkv, d, c.sink_tokens, pbase, n_sink, lin_rs, lin_hs, hot_rs, hot_hs
                );
            }
        }
        const int cold_end  = c.sink_tokens + impl_->packed_chunks * CHUNK_SIZE;
        const int tail_from = std::max(pbase, cold_end);
        const int tail_cnt  = n_kv - tail_from;
        if (tail_cnt > 0) {
            hipLaunchKernelGGL(
                detail::k_fold_v4_copy_lin_to_hot, dim3(tail_cnt, Hkv), dim3(256), 0, stream,
                d_K_lin, d_V_lin, d_K_hot, d_V_hot,
                Hkv, d, c.sink_tokens, tail_from, tail_cnt, lin_rs, lin_hs, hot_rs, hot_hs
            );
        }
    }
}

void FoldKvCache::gather_kv(const int32_t * d_positions, int n_pos,
                            const __half * d_K_hot, const __half * d_V_hot,
                            __half * d_K_out, __half * d_V_out,
                            int n_kv, hipStream_t stream,
                            bool is_ring, Layout hot_layout) {
    if (!impl_ || !impl_->ready || n_pos <= 0) return;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d         = g.head_dim;
    const int Hkv       = g.n_head_kv;
    const int s         = std::min(c.sink_tokens, n_kv);
    const int cold_end  = s + impl_->packed_chunks * CHUNK_SIZE;
    const int ring_mask = is_ring ? (HOT_RING_LEN - 1) : 0;
    size_t hot_rs, hot_hs;
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    if (impl_->packed_chunks > 0 && !impl_->logged_gather) {
        impl_->logged_gather = true;
        impl_->logf("kvfold: active decode (v4.4 gather_kv, n_kv=%d, cold_pages=%d, n_pos=%d, d=%d, n_kv_heads=%d, ring=%d)",
                    n_kv, impl_->packed_chunks, n_pos, d, Hkv, is_ring ? 1 : 0);
    }

    hipLaunchKernelGGL(
        detail::k_fold_v4_gather_kv, dim3(n_pos, Hkv), dim3(256), 0, stream,
        d_positions, d_K_hot, d_V_hot,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_out, d_V_out, impl_->st,
        Hkv, d, g.rope_dims, s, cold_end, n_pos,
        ring_mask, hot_rs, hot_hs, c.v2bit ? 1 : 0,
        impl_->h32_k_start, c.use_h32 ? 1 : 0
    );
}

bool FoldKvCache::indexed_mqa_decode(const float * d_q, const int32_t * d_positions,
                                     const __half * d_K_hot, const __half * d_V_hot,
                                     float * d_partials, int n_heads, int full_dim,
                                     int limit, int n_kv, hipStream_t stream,
                                     bool is_ring, Layout hot_layout) {
    if (!impl_ || !impl_->ready || n_heads <= 0 || limit <= 0 || n_kv <= 0) return false;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int sub_d = g.head_dim;
    const int Hkv   = g.n_head_kv;
    if (g.rope_dims != 0 || full_dim <= 0 || full_dim > MAX_D || Hkv * sub_d != full_dim) {
        return false;
    }

    const int s         = std::min(c.sink_tokens, n_kv);
    const int cold_end  = s + impl_->packed_chunks * CHUNK_SIZE;
    const int ring_mask = is_ring ? (HOT_RING_LEN - 1) : 0;
    const int tiles     = (limit + 31) / 32;
    size_t hot_rs, hot_hs;
    resolve_layout(hot_layout, Hkv, sub_d, hot_rs, hot_hs);

    if (impl_->packed_chunks > 0 && !impl_->logged_mqa) {
        impl_->logged_mqa = true;
        impl_->logf("kvfold: active decode (v4.4 fused indexed_mqa, n_kv=%d, cold_pages=%d, limit=%d, full_dim=%d, n_heads=%d, v=%db, h32=%d, ring=%d)",
                    n_kv, impl_->packed_chunks, limit, full_dim, n_heads, c.v2bit ? 2 : 3, c.use_h32 ? 1 : 0, is_ring ? 1 : 0);
    }

    hipLaunchKernelGGL(
        detail::k_fold_v4_indexed_mqa_tiles, dim3(n_heads, tiles), dim3(256), 0, stream,
        d_q, d_positions, d_K_hot, d_V_hot,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        d_partials, impl_->st,
        sub_d, full_dim, s, cold_end, limit, n_kv,
        ring_mask, hot_rs, hot_hs, c.v2bit ? 1 : 0, c.use_h32 ? 1 : 0
    );
    return true;
}

bool FoldKvCache::decode_attn(
    const float  * d_q,
    const __half * d_K,
    const __half * d_V,
    const float  * d_gate,
    float        * d_out,
    int            n_kv,
    float          attn_scale,
    hipStream_t    stream,
    bool           is_ring,
    Layout         layout,
    const float  * d_sink
) {
    if (!impl_ || !impl_->ready || impl_->cfg.skip_radar) return false;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d   = g.head_dim;
    const int G   = impl_->G;
    const int Hkv = g.n_head_kv;
    const int s   = std::min(c.sink_tokens, n_kv);
    const int M   = std::max(0, ((n_kv - s + CHUNK_SIZE - 1) / CHUNK_SIZE) - c.hot_window_pages);
    // Activate once cold pages exceed 8 (covers c=1024 at n_kv=773 and all long contexts).
    if (M <= 8) return false;

    const int cold_end       = s + M * CHUNK_SIZE;
    const int tail_n         = n_kv - cold_end;
    const int n_hot          = s + tail_n;
    const int n_hot_splits   = (n_hot + CHUNK_SIZE - 1) / CHUNK_SIZE;
    const int res_splits     = (c.use_residual && M > c.k_min) ? RES_SPLITS : 0;
    const int max_cold_s     = std::min(M, std::min(MAX_K, c.k_max + c.ht_tail));
    const int max_dec_splits = n_hot_splits + max_cold_s;
    const int max_splits     = max_dec_splits + res_splits;
    const int ring_mask      = is_ring ? (HOT_RING_LEN - 1) : 0;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    if (!impl_->logged_active) {
        impl_->logged_active = true;
        impl_->logf("kvfold: active decode (v4.4, n_kv=%d, cold_pages=%d, n_hot=%d, d=%d, G=%d, n_kv_heads=%d, rope_dims=%d, k_eff=[%d,%d], tau=%.2f, ring=%d, v=%db, h32=%d, spread=%d, ht=%d, res=%d, stride=%d)",
                    n_kv, M, n_hot, d, G, Hkv, g.rope_dims, c.k_min, c.k_max, c.pr_tau,
                    is_ring ? 1 : 0, c.v2bit ? 2 : 3, c.use_h32 ? 1 : 0,
                    c.use_spread ? 1 : 0, c.ht_tail, res_splits > 0 ? 1 : 0, c.sel_stride);
    }

    // 1. Pack any newly aged-out cold pages (prompt pages already packed incrementally during prefill)
    ingest(d_K, d_V, n_kv, stream, is_ring, layout);

    // 2. Prepare scaled post-RoPE query + scaled pre-RoPE M_IR query + INT8 radar query
    hipLaunchKernelGGL(
        detail::k_fold_v4_prep_q, dim3(G, Hkv), dim3(256), 0, stream,
        d_q, impl_->d_rope_freq, impl_->d_ir_mask,
        impl_->d_q_scaled, impl_->d_q_pre_ir, impl_->d_q_ir_i8, impl_->d_q_ir_scale, impl_->d_q_ir_nrm2,
        G, d, g.rope_dims, n_kv - 1, attn_scale
    );

    // 3 & 4. Flat hardware sdot4 radar (+ log-normal spread bonus) + Z-scored PR top-k_eff (+ optional HT tail)
    //        (optionally amortized across sel_stride decode steps when M is unchanged)
    const bool reuse_sel = (c.sel_stride > 1) &&
                           (impl_->sel_valid_M == M) &&
                           ((impl_->sel_stride_step % c.sel_stride) != 0);
    if (!reuse_sel) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_score_pages, dim3((M + 3) / 4, Hkv), dim3(256), 0, stream,
            impl_->d_q_ir_i8, impl_->d_q_ir_scale, impl_->d_q_ir_nrm2,
            impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->d_page_scores,
            impl_->st, G, d, M, attn_scale
        );

        hipLaunchKernelGGL(
            detail::k_fold_v4_select_pages, dim3(Hkv), dim3(256), 0, stream,
            impl_->d_page_scores, impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff,
            impl_->st.page_sc, M, c.k_min, c.k_max, c.pr_tau, c.pr_gamma,
            c.ht_tail, (uint32_t) n_kv
        );
        impl_->sel_valid_M = M;
    }
    impl_->sel_stride_step++;

    // 5. GQA-shared Split-K decode (in-place FP16 hot + on-the-fly RoPE H32 Lloyd-Max cold pages)
    //    + 5b. Optional Zero-Drop Value Moment Residual over all M - k_eff pruned pages
    const dim3 gr(Hkv, max_dec_splits);
    const dim3 gr_res(Hkv, RES_SPLITS);
    const int  v2_flag  = c.v2bit ? 1 : 0;
    const int  h32_flag = c.use_h32 ? 1 : 0;
#define KVFOLD_DEC(GG) do {                                                                      \
    hipLaunchKernelGGL(                                                                          \
        detail::k_fold_v4_decode_split<GG>, gr, dim3(256), 0, stream,                            \
        impl_->d_q_scaled, d_K, d_V, impl_->d_rope_freq,                                         \
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,                                      \
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,                                      \
        impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff, impl_->d_part_acc, impl_->d_part_ml, \
        impl_->st, Hkv, d, g.rope_dims, s, cold_end, n_hot, n_hot_splits, max_splits,            \
        ring_mask, kv_rs, kv_hs, v2_flag, impl_->h32_k_start, h32_flag);                         \
    if (res_splits > 0) {                                                                        \
        hipLaunchKernelGGL(                                                                      \
            detail::k_fold_v4_residual_split<GG>, gr_res, dim3(256), 0, stream,                  \
            impl_->d_q_pre_ir, impl_->d_k_low, impl_->d_k_alpha, impl_->d_v_page_mean,           \
            impl_->d_sel_pages, impl_->d_k_eff, impl_->d_part_acc, impl_->d_part_ml,             \
            impl_->st, d, M, n_hot_splits, max_splits, c.res_var_scale,                          \
            impl_->h32_k_start, h32_flag);                                                       \
    }                                                                                            \
} while (0)

    switch (G) {
        case 1:  KVFOLD_DEC(1);  break;
        case 2:  KVFOLD_DEC(2);  break;
        case 3:  KVFOLD_DEC(3);  break;
        case 4:  KVFOLD_DEC(4);  break;
        case 5:  KVFOLD_DEC(5);  break;
        case 6:  KVFOLD_DEC(6);  break;
        case 7:  KVFOLD_DEC(7);  break;
        case 8:  KVFOLD_DEC(8);  break;
        case 12: KVFOLD_DEC(12); break;
        case 16: KVFOLD_DEC(16); break;
        default: return false;
    }
#undef KVFOLD_DEC

    // 6. Combine split-K partial outputs (+ zero-drop residual splits) & apply optional sigmoid gate / sink
    hipLaunchKernelGGL(
        detail::k_fold_v4_combine, dim3(g.n_head), dim3(d), 0, stream,
        impl_->d_part_acc, impl_->d_part_ml, impl_->d_k_eff, d_gate, d_sink, d_out,
        G, d, n_hot_splits, res_splits, max_splits
    );

    return true;
}

} // namespace kvfold
