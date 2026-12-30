// Fold-KV v4.4 host runtime & kernel dispatch (compiled with -ffp-contract=off).
#include "kvfold/cache.hpp"
#include "fold_kv_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <utility>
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
    bool   logged_pf       = false;
    int    device_id       = 0;
    bool   pipe_retained   = false;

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

    // Block-sparse prefill radar & Stage-1.5 candidate refinement scratch
    int8_t  * d_pf_q_ir_i8    = nullptr; // [Hkv, PF_QGROUPS, G, d]
    float   * d_pf_q_ir_scale = nullptr; // [Hkv, PF_QGROUPS, G]
    float   * d_pf_q_ir_nrm2  = nullptr; // [Hkv, PF_QGROUPS, G]
    int32_t * d_pf_sel_pages  = nullptr; // [Hkv, MAX_PF_K]
    float   * d_s15_scores    = nullptr; // [Hkv, MAX_PF_K]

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
        free_buf(d_pf_q_ir_i8); free_buf(d_pf_q_ir_scale);
        free_buf(d_pf_q_ir_nrm2); free_buf(d_pf_sel_pages); free_buf(d_s15_scores);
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
        logged_pf       = false;
    }

    ~Impl() { free_all(); }
};

namespace {

struct IngestPipe {
    hipStream_t stream   = nullptr;
    hipEvent_t  ev_ready = nullptr;
    hipEvent_t  ev_done  = nullptr;
    bool        inited   = false;
    bool        pending  = false;
    int         refcount = 0;

    void retain() { ++refcount; }

    void release() {
        sync_host();
        if (refcount > 0 && --refcount == 0) {
            if (ev_ready) { (void) hipEventDestroy(ev_ready); ev_ready = nullptr; }
            if (ev_done)  { (void) hipEventDestroy(ev_done);  ev_done  = nullptr; }
            if (stream)   { (void) hipStreamDestroy(stream);  stream   = nullptr; }
            inited = false;
        }
    }

    bool ensure(int dev) {
        if (inited) return stream != nullptr;
        inited = true;
        int prev_dev = -1;
        (void) hipGetDevice(&prev_dev);
        if (prev_dev != dev) (void) hipSetDevice(dev);
        const hipError_t e1 = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        const hipError_t e2 = hipEventCreateWithFlags(&ev_ready, hipEventDisableTiming);
        const hipError_t e3 = hipEventCreateWithFlags(&ev_done,  hipEventDisableTiming);
        if (e1 != hipSuccess || e2 != hipSuccess || e3 != hipSuccess) {
            if (stream)   { (void) hipStreamDestroy(stream);  stream   = nullptr; }
            if (ev_ready) { (void) hipEventDestroy(ev_ready); ev_ready = nullptr; }
            if (ev_done)  { (void) hipEventDestroy(ev_done);  ev_done  = nullptr; }
        }
        if (prev_dev >= 0 && prev_dev != dev) (void) hipSetDevice(prev_dev);
        return stream != nullptr;
    }

    void wait_on(hipStream_t caller_stream) {
        if (!pending || !ev_done) return;
        (void) hipStreamWaitEvent(caller_stream, ev_done, 0);
        pending = false;
    }

    void sync_host() {
        if (!pending || !stream) return;
        (void) hipStreamSynchronize(stream);
        pending = false;
    }
};

static constexpr int MAX_DEVS = 16;
static IngestPipe g_ingest_pipes[MAX_DEVS];

static inline int current_dev() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= MAX_DEVS) return 0;
    return dev;
}

} // namespace

FoldKvCache::FoldKvCache() : impl_(new Impl()) {}
FoldKvCache::~FoldKvCache() {
    if (impl_) {
        if (impl_->pipe_retained) {
            g_ingest_pipes[impl_->device_id].release();
            impl_->pipe_retained = false;
        } else {
            g_ingest_pipes[impl_->device_id].sync_host();
        }
        delete impl_;
    }
}

FoldKvCache::FoldKvCache(FoldKvCache && other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

FoldKvCache & FoldKvCache::operator=(FoldKvCache && other) noexcept {
    if (this != &other) {
        if (impl_) {
            if (impl_->pipe_retained) {
                g_ingest_pipes[impl_->device_id].release();
                impl_->pipe_retained = false;
            } else {
                g_ingest_pipes[impl_->device_id].sync_host();
            }
            delete impl_;
        }
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

void FoldKvCache::wait_prefill_ingest(hipStream_t stream) {
    g_ingest_pipes[current_dev()].wait_on(stream);
}

bool   FoldKvCache::ready() const         { return impl_ && impl_->ready; }
size_t FoldKvCache::bytes() const         { return impl_ ? impl_->alloc_bytes : 0; }
int    FoldKvCache::packed_chunks() const { return impl_ ? impl_->packed_chunks : 0; }

bool FoldKvCache::init(const Geometry & geom, const Config & cfg,
                       Allocator allocator, Logger logger) {
    if (!impl_) impl_ = new Impl();
    if (impl_->pipe_retained) {
        g_ingest_pipes[impl_->device_id].release();
        impl_->pipe_retained = false;
    } else {
        g_ingest_pipes[impl_->device_id].sync_host();
    }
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
    impl_->device_id = current_dev();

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
    c.pf_k             = std::max(8, std::min(MAX_PF_K, c.pf_k));
    c.cold_k_gain      = (c.cold_k_gain >= 0.5f && c.cold_k_gain <= 2.0f) ? c.cold_k_gain : 1.0172f;
    c.s15_k            = std::max(0, std::min(MAX_PF_K, c.s15_k));
    c.s15_pair_blend   = std::max(0.0f, std::min(1.0f, c.s15_pair_blend));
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
            !alloc(impl_->d_v_page_mean, Hkv * st.k_meta * sizeof(__half)) ||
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
            !alloc(impl_->d_part_acc,      Hkv * (size_t) impl_->max_splits * Gsz * head_dim * sizeof(float)) ||
            !alloc(impl_->d_part_ml,       Hkv * (size_t) impl_->max_splits * Gsz * 2 * sizeof(float)) ||
            !alloc(impl_->d_pf_q_ir_i8,    Hkv * PF_QGROUPS * Gsz * head_dim * sizeof(int8_t)) ||
            !alloc(impl_->d_pf_q_ir_scale, Hkv * PF_QGROUPS * Gsz * sizeof(float)) ||
            !alloc(impl_->d_pf_q_ir_nrm2,  Hkv * PF_QGROUPS * Gsz * sizeof(float)) ||
            !alloc(impl_->d_pf_sel_pages,  Hkv * MAX_PF_K * sizeof(int32_t)) ||
            !alloc(impl_->d_s15_scores,    Hkv * MAX_PF_K * sizeof(float))) {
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
    g_ingest_pipes[impl_->device_id].retain();
    impl_->pipe_retained = true;
    return true;
}

void FoldKvCache::reset() {
    if (!impl_ || !impl_->ready) return;
    g_ingest_pipes[impl_->device_id].sync_host();
    impl_->packed_chunks   = 0;
    impl_->sel_stride_step = 0;
    impl_->sel_valid_M     = -1;
    impl_->mu_ready        = false;
}

void FoldKvCache::ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream,
                         bool is_ring, Layout layout) {
    if (!impl_ || !impl_->ready) return;
    g_ingest_pipes[impl_->device_id].wait_on(stream);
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
        impl_->h32_k_start, c.use_h32 ? 1 : 0, impl_->inv_n_ir, 0
    );

    impl_->packed_chunks = target_chunks;
}

void FoldKvCache::materialize_prefill(__half * d_K_lin, __half * d_V_lin,
                                      const __half * d_K_hot, const __half * d_V_hot,
                                      int pbase, hipStream_t stream,
                                      Layout lin_layout, Layout hot_layout) {
    if (!impl_ || !impl_->ready || pbase <= 0) return;
    g_ingest_pipes[impl_->device_id].wait_on(stream);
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
            impl_->h32_k_start, c.use_h32 ? 1 : 0,
            (const int32_t *) nullptr, 0, c.cold_k_gain
        );
    }

    const int cold_end = s + n_cold * CHUNK_SIZE;
    const int tail_n   = std::max(0, pbase - cold_end);
    const int n_hot    = s + tail_n;
    if (n_hot > 0) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_copy_hot_to_lin, dim3(n_hot, Hkv), dim3(256), 0, stream,
            d_K_hot, d_V_hot, d_K_lin, d_V_lin,
            Hkv, d, s, cold_end, n_hot, hot_rs, hot_hs, lin_rs, lin_hs, -1
        );
    }
}

int FoldKvCache::materialize_sparse_prefill(const void * d_q, bool q_is_f16,
                                            __half * d_K_lin, __half * d_V_lin,
                                            const __half * d_K_hot, const __half * d_V_hot,
                                            int pbase, int nt, float attn_scale, hipStream_t stream,
                                            Layout lin_layout, Layout hot_layout) {
    if (!impl_ || !impl_->ready || pbase <= 0) return pbase;
    g_ingest_pipes[impl_->device_id].wait_on(stream);
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d   = g.head_dim;
    const int G   = impl_->G;
    const int H   = g.n_head;
    const int Hkv = g.n_head_kv;
    const int s   = std::min(c.sink_tokens, pbase);
    const int M   = impl_->packed_chunks;
    const int cold_end         = s + M * CHUNK_SIZE;
    const int tail_n           = std::max(0, pbase - cold_end);
    const int k_pf             = c.pf_k;
    const int n_sum            = (M > k_pf && impl_->d_v_page_mean) ? std::min(CHUNK_SIZE, M - k_pf) : 0;
    const int summary_base     = s + k_pf * CHUNK_SIZE;
    const int sparse_tail_base = summary_base + n_sum;
    const int n_sparse_prefix  = sparse_tail_base + tail_n;

    if (!c.use_sparse_pf || c.skip_radar || !d_q || nt <= 0 ||
        M <= k_pf || (n_sparse_prefix + nt) > pbase) {
        materialize_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, pbase, stream, lin_layout, hot_layout);
        return pbase;
    }

    size_t lin_rs, lin_hs, hot_rs, hot_hs;
    resolve_layout(lin_layout, Hkv, d, lin_rs, lin_hs);
    resolve_layout(hot_layout, Hkv, d, hot_rs, hot_hs);

    if (!impl_->logged_pf) {
        impl_->logged_pf = true;
        impl_->logf("kvfold: active block-sparse prefill (pbase=%d -> %d, cold_pages=%d -> pf_k=%d + %d mean_sum, nt=%d, d=%d, G=%d, n_kv_heads=%d)",
                    pbase, n_sparse_prefix, M, k_pf, n_sum, nt, d, G, Hkv);
    }

    const int n_qgroups = std::max(1, std::min(PF_QGROUPS, nt));

    // 1. Extract XAttention unaveraged strided probes + Prism spectral RMS energy calibration
    hipLaunchKernelGGL(
        detail::k_fold_v4_prep_q_prefill, dim3(n_qgroups, G, Hkv), dim3(256), 0, stream,
        d_q, impl_->d_rope_freq, impl_->d_ir_mask,
        impl_->d_pf_q_ir_i8, impl_->d_pf_q_ir_scale, impl_->d_pf_q_ir_nrm2,
        H, G, d, g.rope_dims, pbase, nt, n_qgroups, q_is_f16 ? 1 : 0
    );

    // 2. Hardware sdot4 radar scoring over all M cold pages (bath-centered K + variance protection)
    hipLaunchKernelGGL(
        detail::k_fold_v4_score_pages_prefill, dim3((M + 3) / 4, Hkv), dim3(256), 0, stream,
        impl_->d_pf_q_ir_i8, impl_->d_pf_q_ir_scale, impl_->d_pf_q_ir_nrm2,
        impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->d_page_scores,
        impl_->st, G, d, M, n_qgroups, attn_scale
    );

    // 3. FlashPrefill V2 64-bin histogram single-pass selection + edge pinning (sorted ascending)
    hipLaunchKernelGGL(
        detail::k_fold_v4_select_pages_prefill, dim3(Hkv), dim3(256), 0, stream,
        impl_->d_page_scores, impl_->d_pf_sel_pages, impl_->st.page_sc, M, k_pf
    );

    // 4. Unpack ONLY the pf_k selected cold pages into [S .. S + pf_k*64 - 1]
    hipLaunchKernelGGL(
        detail::k_fold_v4_unpack_cold, dim3(k_pf, Hkv), dim3(256), 0, stream,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_lin, d_V_lin, impl_->st,
        Hkv, d, g.rope_dims, s, lin_rs, lin_hs, c.v2bit ? 1 : 0,
        impl_->h32_k_start, c.use_h32 ? 1 : 0,
        impl_->d_pf_sel_pages, MAX_PF_K, c.cold_k_gain
    );

    // 4b. FlashPrefill V2 zero-order mean-correction summary page for unselected cold pages
    if (n_sum > 0) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_pack_pf_mean_summary, dim3(n_sum, Hkv), dim3(256), 0, stream,
            impl_->d_k_low, impl_->d_v_page_mean, impl_->d_rope_freq, impl_->d_pf_sel_pages,
            d_K_lin, d_V_lin, impl_->st,
            Hkv, d, g.rope_dims, s, M, k_pf, n_sum, summary_base,
            lin_rs, lin_hs, impl_->h32_k_start, c.use_h32 ? 1 : 0, c.cold_k_gain
        );
    }

    // 5. Copy hot sinks [0..S-1] and hot tail [cold_end..pbase-1] -> [sparse_tail_base..n_sparse_prefix-1]
    const int n_hot = s + tail_n;
    if (n_hot > 0) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_copy_hot_to_lin, dim3(n_hot, Hkv), dim3(256), 0, stream,
            d_K_hot, d_V_hot, d_K_lin, d_V_lin,
            Hkv, d, s, cold_end, n_hot, hot_rs, hot_hs, lin_rs, lin_hs, sparse_tail_base
        );
    }

    // 6. Copy newly projected chunk [pbase..pbase+nt-1] -> [n_sparse_prefix..n_sparse_prefix+nt-1]
    hipLaunchKernelGGL(
        detail::k_fold_v4_copy_lin_to_lin, dim3(nt, Hkv), dim3(256), 0, stream,
        d_K_lin, d_V_lin, Hkv, d, pbase, n_sparse_prefix, nt, lin_rs, lin_hs
    );

    return n_sparse_prefix;
}

void FoldKvCache::ingest_prefill(const __half * d_K_lin, const __half * d_V_lin,
                                 __half * d_K_hot, __half * d_V_hot,
                                 int pbase, int nt, hipStream_t stream,
                                 Layout lin_layout, Layout hot_layout,
                                 int sparse_prefix) {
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

    IngestPipe & pipe = g_ingest_pipes[impl_->device_id];
    const bool do_async = c.use_async_ingest && pipe.ensure(impl_->device_id);
    hipStream_t work_stream = stream;
    if (do_async) {
        (void) hipEventRecord(pipe.ev_ready, stream);
        (void) hipStreamWaitEvent(pipe.stream, pipe.ev_ready, 0);
        work_stream = pipe.stream;
    }

    // 1. Pack any newly aged-out cold pages from linear prefill scratch into KIVI-3
    const int s             = std::min(c.sink_tokens, n_kv);
    const int M_new         = std::max(0, ((n_kv - s + CHUNK_SIZE - 1) / CHUNK_SIZE) - c.hot_window_pages);
    const int target_chunks = std::min(M_new, impl_->max_chunks);
    if (target_chunks < impl_->packed_chunks) {
        impl_->packed_chunks   = 0;
        impl_->sel_stride_step = 0;
        impl_->sel_valid_M     = -1;
        impl_->mu_ready        = false;
    }
    if (impl_->packed_chunks < target_chunks) {
        const int start_ci = impl_->packed_chunks;
        const int num_new  = target_chunks - start_ci;
        int src_pos_bias   = 0;
        if (sparse_prefix >= 0 && sparse_prefix < pbase) {
            const int cold_end_old     = s + start_ci * CHUNK_SIZE;
            const int tail_n_old       = std::max(0, pbase - cold_end_old);
            const int sparse_tail_base = sparse_prefix - tail_n_old;
            src_pos_bias               = sparse_tail_base - cold_end_old;
        }
        if (!c.skip_radar && !impl_->mu_ready) {
            const int n_calib = std::min(target_chunks, 64);
            hipLaunchKernelGGL(
                detail::k_fold_v4_init_mu, dim3(Hkv), dim3(256), 0, work_stream,
                d_K_lin, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
                Hkv, d, g.rope_dims, s, n_calib, 0, lin_rs, lin_hs
            );
            impl_->mu_ready = true;
        }
        hipLaunchKernelGGL(
            detail::k_fold_v4_pack_batch, dim3(num_new, Hkv), dim3(256), 0, work_stream,
            d_K_lin, d_V_lin, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
            impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
            impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha, impl_->d_v_page_mean,
            impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->st,
            Hkv, d, g.rope_dims, s, start_ci, 0,
            lin_rs, lin_hs, c.skip_radar ? 1 : 0, c.v2bit ? 1 : 0,
            impl_->h32_k_start, c.use_h32 ? 1 : 0, impl_->inv_n_ir, src_pos_bias
        );
        impl_->packed_chunks = target_chunks;
    }

    // 2. Copy newly written tokens into compact FP16 hot ring buffer
    if (n_kv <= hot_ring_cap) {
        hipLaunchKernelGGL(
            detail::k_fold_v4_copy_lin_to_hot, dim3(nt, Hkv), dim3(256), 0, work_stream,
            d_K_lin, d_V_lin, d_K_hot, d_V_hot,
            Hkv, d, c.sink_tokens, pbase, nt, lin_rs, lin_hs, hot_rs, hot_hs
        );
    } else {
        if (pbase < c.sink_tokens) {
            const int n_sink = std::min(c.sink_tokens, n_kv) - pbase;
            if (n_sink > 0) {
                hipLaunchKernelGGL(
                    detail::k_fold_v4_copy_lin_to_hot, dim3(n_sink, Hkv), dim3(256), 0, work_stream,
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
                detail::k_fold_v4_copy_lin_to_hot, dim3(tail_cnt, Hkv), dim3(256), 0, work_stream,
                d_K_lin, d_V_lin, d_K_hot, d_V_hot,
                Hkv, d, c.sink_tokens, tail_from, tail_cnt, lin_rs, lin_hs, hot_rs, hot_hs
            );
        }
    }

    if (do_async) {
        (void) hipEventRecord(pipe.ev_done, pipe.stream);
        pipe.pending = true;
    }
}

void FoldKvCache::gather_kv(const int32_t * d_positions, int n_pos,
                            const __half * d_K_hot, const __half * d_V_hot,
                            __half * d_K_out, __half * d_V_out,
                            int n_kv, hipStream_t stream,
                            bool is_ring, Layout hot_layout) {
    if (!impl_ || !impl_->ready || n_pos <= 0) return;
    g_ingest_pipes[impl_->device_id].wait_on(stream);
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
        impl_->h32_k_start, c.use_h32 ? 1 : 0, c.cold_k_gain
    );
}

void FoldKvCache::pack_pages_range(const __half * d_K_ring, const __half * d_V_ring,
                                   int start_pos, int n_rows, int ring_offset, hipStream_t stream,
                                   Layout layout) {
    if (!impl_ || !impl_->ready || n_rows <= 0) return;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d        = g.head_dim;
    const int Hkv      = g.n_head_kv;
    const int start_ci = start_pos / CHUNK_SIZE;
    const int num_new  = n_rows / CHUNK_SIZE;
    if (num_new <= 0 || start_ci + num_new > impl_->max_chunks) return;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    hipLaunchKernelGGL(
        detail::k_fold_v4_pack_batch, dim3(num_new, Hkv), dim3(256), 0, stream,
        d_K_ring, d_V_ring, impl_->d_rope_freq, impl_->d_ir_mask, impl_->d_mu,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha, impl_->d_v_page_mean,
        impl_->d_c_cent_i8, impl_->d_c_scale, impl_->d_c_spread, impl_->st,
        Hkv, d, g.rope_dims, 0, start_ci, 0,
        kv_rs, kv_hs, 1, c.v2bit ? 1 : 0,
        impl_->h32_k_start, c.use_h32 ? 1 : 0, impl_->inv_n_ir,
        ring_offset - start_pos
    );
    impl_->packed_chunks = std::max(impl_->packed_chunks, start_ci + num_new);
}

void FoldKvCache::unpack_pages_range(__half * d_K_dst, __half * d_V_dst,
                                     int start_pos, int n_rows, hipStream_t stream,
                                     Layout layout) {
    if (!impl_ || !impl_->ready || n_rows <= 0) return;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d        = g.head_dim;
    const int Hkv      = g.n_head_kv;
    const int start_ci = start_pos / CHUNK_SIZE;
    const int n_pages  = n_rows / CHUNK_SIZE;
    if (n_pages <= 0 || start_ci + n_pages > impl_->max_chunks) return;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    hipLaunchKernelGGL(
        detail::k_fold_v4_unpack_cold, dim3(n_pages, Hkv), dim3(256), 0, stream,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_dst, d_V_dst, impl_->st,
        Hkv, d, g.rope_dims, 0, kv_rs, kv_hs, c.v2bit ? 1 : 0,
        impl_->h32_k_start, c.use_h32 ? 1 : 0,
        (const int32_t *) nullptr, 0, c.cold_k_gain, start_ci
    );
    impl_->packed_chunks = std::min(impl_->packed_chunks, start_ci);
}

void FoldKvCache::unpack_qsa_blocks(__half * d_K_cache, __half * d_V_cache,
                                    const int32_t * d_st, const int32_t * d_miss,
                                    int MM, int Wb, int P, int max_blocks, hipStream_t stream,
                                    Layout layout) {
    if (!impl_ || !impl_->ready || max_blocks <= 0) return;
    const Geometry & g = impl_->geom;
    const Config   & c = impl_->cfg;
    const int d   = g.head_dim;
    const int Hkv = g.n_head_kv;
    size_t kv_rs, kv_hs;
    resolve_layout(layout, Hkv, d, kv_rs, kv_hs);

    hipLaunchKernelGGL(
        detail::k_fold_v4_unpack_qsa_blocks, dim3(std::min(max_blocks, 240), Hkv), dim3(256), 0, stream,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        impl_->d_rope_freq, d_K_cache, d_V_cache, d_st, d_miss, impl_->st,
        Hkv, d, g.rope_dims, MM, Wb, P, kv_rs, kv_hs, c.v2bit ? 1 : 0,
        impl_->h32_k_start, c.use_h32 ? 1 : 0, c.cold_k_gain
    );
}

bool FoldKvCache::indexed_mqa_decode(const float * d_q, const int32_t * d_positions,
                                     const __half * d_K_hot, const __half * d_V_hot,
                                     float * d_partials, int n_heads, int full_dim,
                                     int limit, int n_kv, hipStream_t stream,
                                     bool is_ring, Layout hot_layout) {
    if (!impl_ || !impl_->ready || n_heads <= 0 || limit <= 0 || n_kv <= 0) return false;
    g_ingest_pipes[impl_->device_id].wait_on(stream);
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
        impl_->logf("kvfold: active decode (v4.4 fused indexed_mqa, n_kv=%d, cold_pages=%d, limit=%d, full_dim=%d, n_heads=%d, v=%db, h32=%d, k_gain=%.4f, ring=%d)",
                    n_kv, impl_->packed_chunks, limit, full_dim, n_heads, c.v2bit ? 2 : 3, c.use_h32 ? 1 : 0, c.cold_k_gain, is_ring ? 1 : 0);
    }

    hipLaunchKernelGGL(
        detail::k_fold_v4_indexed_mqa_tiles, dim3(n_heads, tiles), dim3(256), 0, stream,
        d_q, d_positions, d_K_hot, d_V_hot,
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,
        d_partials, impl_->st,
        sub_d, full_dim, s, cold_end, limit, n_kv,
        ring_mask, hot_rs, hot_hs, c.v2bit ? 1 : 0, c.use_h32 ? 1 : 0, c.cold_k_gain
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
    const float  * d_sink,
    const float  * d_rel_tbl,
    int            rel_ext
) {
    if (!impl_ || !impl_->ready || impl_->cfg.skip_radar) return false;
    g_ingest_pipes[impl_->device_id].wait_on(stream);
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
        impl_->logf("kvfold: active decode (v4.4, n_kv=%d, cold_pages=%d, n_hot=%d, d=%d, G=%d, n_kv_heads=%d, rope_dims=%d, k_eff=[%d,%d], tau=%.2f, ring=%d, v=%db, h32=%d, spread=%d, ht=%d, res=%d, stride=%d, k_gain=%.4f, s15=%d/%.2f)",
                    n_kv, M, n_hot, d, G, Hkv, g.rope_dims, c.k_min, c.k_max, c.pr_tau,
                    is_ring ? 1 : 0, c.v2bit ? 2 : 3, c.use_h32 ? 1 : 0,
                    c.use_spread ? 1 : 0, c.ht_tail, res_splits > 0 ? 1 : 0, c.sel_stride,
                    c.cold_k_gain, c.s15_k, c.s15_pair_blend);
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

    const int h32_flag = c.use_h32 ? 1 : 0;

    // 3 & 4. Flat hardware sdot4 radar (+ log-normal spread bonus) + optional Stage-1.5 exact cold-K
    //        + coherent-pair refinement + Z-scored PR top-k_eff (+ optional HT tail)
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

        const bool run_s15 = (c.s15_k > c.k_max) && (M > c.k_max);
        if (run_s15) {
            const int M_c = std::min(M, c.s15_k);
            hipLaunchKernelGGL(
                detail::k_fold_v4_select_pages_prefill, dim3(Hkv), dim3(256), 0, stream,
                impl_->d_page_scores, impl_->d_pf_sel_pages, impl_->st.page_sc, M, M_c
            );
            const float inv_attn = (attn_scale > 1e-7f) ? (1.0f / attn_scale) : 1.0f;
            const dim3 gr_s15(M_c, Hkv);
#define KVFOLD_S15(GG)                                                                          \
    hipLaunchKernelGGL(                                                                         \
        detail::k_fold_v4_refine_s15<GG>, gr_s15, dim3(256), 0, stream,                         \
        impl_->d_q_pre_ir, impl_->d_mu,                                                         \
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,                                     \
        impl_->d_pf_sel_pages, impl_->d_s15_scores,                                             \
        impl_->st, d, impl_->h32_k_start, h32_flag, inv_attn, c.s15_pair_blend)
            switch (G) {
                case 1:  KVFOLD_S15(1);  break;
                case 2:  KVFOLD_S15(2);  break;
                case 3:  KVFOLD_S15(3);  break;
                case 4:  KVFOLD_S15(4);  break;
                case 5:  KVFOLD_S15(5);  break;
                case 6:  KVFOLD_S15(6);  break;
                case 7:  KVFOLD_S15(7);  break;
                case 8:  KVFOLD_S15(8);  break;
                case 12: KVFOLD_S15(12); break;
                case 16: KVFOLD_S15(16); break;
                default: return false;
            }
#undef KVFOLD_S15
            hipLaunchKernelGGL(
                detail::k_fold_v4_select_pages, dim3(Hkv), dim3(256), 0, stream,
                impl_->d_s15_scores, impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff,
                (size_t) MAX_PF_K, M_c, c.k_min, c.k_max, c.pr_tau, c.pr_gamma,
                c.ht_tail, (uint32_t) n_kv, impl_->d_pf_sel_pages, MAX_PF_K
            );
        } else {
            hipLaunchKernelGGL(
                detail::k_fold_v4_select_pages, dim3(Hkv), dim3(256), 0, stream,
                impl_->d_page_scores, impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff,
                impl_->st.page_sc, M, c.k_min, c.k_max, c.pr_tau, c.pr_gamma,
                c.ht_tail, (uint32_t) n_kv, (const int32_t *) nullptr, 0
            );
        }
        impl_->sel_valid_M = M;
    }
    impl_->sel_stride_step++;

    // 5. GQA-shared Split-K decode (in-place FP16 hot + on-the-fly RoPE H32 Lloyd-Max cold pages)
    //    + 5b. Optional Zero-Drop Value Moment Residual over all M - k_eff pruned pages
    const dim3 gr(Hkv, max_dec_splits);
    const dim3 gr_res(Hkv, RES_SPLITS);
    const int  v2_flag = c.v2bit ? 1 : 0;
#define KVFOLD_DEC(GG) do {                                                                      \
    hipLaunchKernelGGL(                                                                          \
        detail::k_fold_v4_decode_split<GG>, gr, dim3(256), 0, stream,                            \
        impl_->d_q_scaled, d_K, d_V, impl_->d_rope_freq,                                         \
        impl_->d_k_codes, impl_->d_k_low, impl_->d_k_alpha,                                      \
        impl_->d_v_codes, impl_->d_v_low, impl_->d_v_alpha,                                      \
        impl_->d_sel_pages, impl_->d_sel_delta, impl_->d_k_eff, impl_->d_part_acc, impl_->d_part_ml, \
        impl_->st, Hkv, d, g.rope_dims, s, cold_end, n_hot, n_hot_splits, max_splits,            \
        ring_mask, kv_rs, kv_hs, v2_flag, impl_->h32_k_start, h32_flag, c.cold_k_gain,           \
        d_rel_tbl, rel_ext, n_kv - 1);                                                           \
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

// ============================================================================
// Tier 3 (Opt-In): SlimInfer B=64 Dynamic Block Pruning (arXiv:2508.06447)
// ============================================================================
namespace {

struct SlimScratch {
    float   * d_scores = nullptr;
    int32_t * d_sel    = nullptr;
    float   * d_tmp    = nullptr;
    int       blk_cap  = 0;
    size_t    tmp_cap  = 0;

    ~SlimScratch() {
        if (d_scores) (void) hipFree(d_scores);
        if (d_sel)    (void) hipFree(d_sel);
        if (d_tmp)    (void) hipFree(d_tmp);
    }

    bool ensure(int n_blocks, size_t n_floats) {
        if (n_blocks > blk_cap) {
            if (d_scores) (void) hipFree(d_scores);
            if (d_sel)    (void) hipFree(d_sel);
            d_scores = nullptr; d_sel = nullptr; blk_cap = 0;
            const int cap = std::max(64, n_blocks);
            if (hipMalloc(&d_scores, (size_t) cap * sizeof(float)) != hipSuccess ||
                hipMalloc(&d_sel,    (size_t) cap * sizeof(int32_t)) != hipSuccess) {
                if (d_scores) { (void) hipFree(d_scores); d_scores = nullptr; }
                if (d_sel)    { (void) hipFree(d_sel);    d_sel    = nullptr; }
                return false;
            }
            blk_cap = cap;
        }
        if (n_floats > tmp_cap) {
            if (d_tmp) (void) hipFree(d_tmp);
            d_tmp = nullptr; tmp_cap = 0;
            if (hipMalloc(&d_tmp, n_floats * sizeof(float)) != hipSuccess) return false;
            tmp_cap = n_floats;
        }
        return true;
    }
};

static SlimScratch g_slim_scratch[MAX_DEVS];

} // namespace

int slim_compact_blocks(const float * d_x_in, float * d_x_out, int nt, int E, int pbase,
                        float keep_ratio, hipStream_t stream, const float * d_pend,
                        Logger logger) {
    if (!d_x_in || !d_x_out || nt < 4 * SLIM_BLOCK || E <= 0) return nt;
    const int n_blocks = (nt + SLIM_BLOCK - 1) / SLIM_BLOCK;
    const int min_keep = (pbase == 0) ? 2 : 1;
    int k_keep = (int) std::lround((float) n_blocks * keep_ratio);
    k_keep = std::max(min_keep + 1, std::min(n_blocks, k_keep));
    if (k_keep >= n_blocks) return nt;

    const int last_blk = n_blocks - 1;
    const int last_len = nt - last_blk * SLIM_BLOCK;
    const int nt_slim  = (k_keep - 1) * SLIM_BLOCK + last_len;

    SlimScratch & sc    = g_slim_scratch[current_dev()];
    const bool in_place = (d_x_in == d_x_out);
    if (!sc.ensure(n_blocks, in_place ? (size_t) nt_slim * E : 0)) return nt;

    hipLaunchKernelGGL(
        detail::k_fold_slim_block_energy, dim3(n_blocks), dim3(256), 0, stream,
        d_x_in, d_pend, sc.d_scores, nt, E
    );

    std::vector<float> h_scores((size_t) n_blocks);
    if (hipMemcpyAsync(h_scores.data(), sc.d_scores, (size_t) n_blocks * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipStreamSynchronize(stream) != hipSuccess) {
        return nt;
    }

    std::vector<int32_t> sel;
    sel.reserve((size_t) k_keep);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve((size_t) n_blocks);
    for (int b = 0; b < n_blocks; ++b) {
        if ((pbase == 0 && b == 0) || b == last_blk) {
            sel.push_back(b);
        } else {
            cand.push_back({h_scores[(size_t) b], b});
        }
    }
    const int need = k_keep - (int) sel.size();
    if (need > 0 && need < (int) cand.size()) {
        std::nth_element(cand.begin(), cand.begin() + need, cand.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
    }
    for (int i = 0; i < std::min(need, (int) cand.size()); ++i) {
        sel.push_back(cand[(size_t) i].second);
    }
    std::sort(sel.begin(), sel.end());

    if (hipMemcpyAsync(sc.d_sel, sel.data(), (size_t) k_keep * sizeof(int32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess) {
        return nt;
    }

    float * dst = in_place ? sc.d_tmp : d_x_out;
    hipLaunchKernelGGL(
        detail::k_fold_slim_gather_f32, dim3(k_keep), dim3(256), 0, stream,
        d_x_in, d_pend, dst, sc.d_sel, k_keep, nt, E
    );
    if (in_place) {
        (void) hipMemcpyAsync(d_x_out, sc.d_tmp, (size_t) nt_slim * E * sizeof(float),
                              hipMemcpyDeviceToDevice, stream);
    }

    static bool s_logged_slim = false;
    if (!s_logged_slim && logger.fn) {
        s_logged_slim = true;
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "kvfold: active Tier-3 SlimInfer B=64 block pruning (nt=%d -> %d, blocks=%d -> %d, keep=%.2f)",
                      nt, nt_slim, n_blocks, k_keep, keep_ratio);
        logger.fn(buf, logger.ctx);
    }

    return nt_slim;
}

} // namespace kvfold
