#pragma once
// Drop-in compatibility adapter mapping ruby-gfx906's g9::FoldKvCache API and
// G9_FOLD_* environment variables onto standalone kvfold::FoldKvCache.
//
// Usage in ruby-gfx906:
//   1. Link ruby-gfx906 against kvfold::kvfold (via add_subdirectory or FetchContent).
//   2. Replace src/kernels/fold_kv.h with an #include of this header (and remove fold_kv.hip).
#include "kvfold/cache.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace g9 {

static constexpr int FOLD_CHUNK_SIZE   = kvfold::CHUNK_SIZE;
static constexpr int FOLD_SUBBLOCKS    = kvfold::SUBBLOCKS;
static constexpr int FOLD_SUBBLOCK_TOK = kvfold::SUBBLOCK_TOK;
static constexpr int FOLD_V_GROUP_SIZE = kvfold::V_GROUP_SIZE;
static constexpr int FOLD_MAX_D        = kvfold::MAX_D;
static constexpr int FOLD_MAX_G        = kvfold::MAX_G;
static constexpr int FOLD_MAX_K        = kvfold::MAX_K;
static constexpr int FOLD_PF_QGROUPS   = kvfold::PF_QGROUPS;
static constexpr int FOLD_MAX_PF_K     = kvfold::MAX_PF_K;
static constexpr int FOLD_RES_SPLITS   = kvfold::RES_SPLITS;
static constexpr int FOLD_HOT_SINK_CAP = kvfold::HOT_SINK_CAP;
static constexpr int FOLD_HOT_RING_LEN = kvfold::HOT_RING_LEN;
static constexpr int FOLD_HOT_RING_CAP = kvfold::HOT_RING_CAP;

static __host__ __device__ __forceinline__ int fold_hot_slot(int pos, int S = FOLD_HOT_SINK_CAP) {
    return kvfold::hot_slot(pos, S);
}

enum FoldFallbackKv : int {
    FOLD_FALLBACK_F16      = 0,
    FOLD_FALLBACK_Q8_0     = 1,
    FOLD_FALLBACK_TQ4      = 2,
    FOLD_FALLBACK_F16_Q8_0 = 3,
};

inline bool fold_kv_force() {
    const char * e = std::getenv("G9_FOLD_FORCE");
    return e && *e && std::atoi(e) != 0;
}

inline int fold_kv_parse_fallback(const char * s) {
    if (!s || !*s || !std::strcmp(s, "f16") || !std::strcmp(s, "fp16")) return FOLD_FALLBACK_F16;
    if (!std::strcmp(s, "q8_0") || !std::strcmp(s, "q8")) return FOLD_FALLBACK_Q8_0;
    if (!std::strcmp(s, "tq4")) return FOLD_FALLBACK_TQ4;
    if (!std::strcmp(s, "f16-q8_0") || !std::strcmp(s, "f16:q8_0") ||
        !std::strcmp(s, "f16+q8_0") || !std::strcmp(s, "f16_q8_0")) return FOLD_FALLBACK_F16_Q8_0;
    return -1;
}

inline const char * fold_kv_fallback_name(int fb) {
    switch (fb) {
        case FOLD_FALLBACK_Q8_0:     return "q8_0";
        case FOLD_FALLBACK_TQ4:      return "tq4";
        case FOLD_FALLBACK_F16_Q8_0: return "f16-q8_0";
        default:                     return "f16";
    }
}

inline int fold_kv_fallback_type() {
    const char * e = std::getenv("G9_FOLD_FALLBACK_KV");
    if (!e || !*e) return FOLD_FALLBACK_F16;
    const int fb = fold_kv_parse_fallback(e);
    return (fb >= 0) ? fb : FOLD_FALLBACK_F16;
}

inline int fold_kv_resolve_fallback(const char * tag, int requested_fb, int supported_mask, bool log = true) {
    if (requested_fb >= 0 && requested_fb < 8 && (supported_mask & (1 << requested_fb))) {
        return requested_fb;
    }
    if (log && requested_fb != FOLD_FALLBACK_F16) {
        std::fprintf(stderr, "%s: --fallback-kv %s is not supported by this model; using f16\n",
                     tag, fold_kv_fallback_name(requested_fb));
    }
    return FOLD_FALLBACK_F16;
}

inline size_t fold_kv_fallback_bytes_per_tok(int n_head_kv, int head_dim, int fb) {
    const size_t hkv = (size_t) std::max(1, n_head_kv);
    const size_t hd  = (size_t) std::max(1, head_dim);
    const size_t q8r = hd + (hd / 32) * 2;
    switch (fb) {
        case FOLD_FALLBACK_Q8_0:     return hkv * 2 * q8r;
        case FOLD_FALLBACK_TQ4:      return hkv * 2 * (8 + hd / 2);
        case FOLD_FALLBACK_F16_Q8_0: return hkv * (hd * 2 + q8r);
        default:                     return hkv * 2 * hd * 2;
    }
}

inline size_t fold_kv_estimate_bytes(int n_folded, int n_head, int n_head_kv, int head_dim,
                                     int max_ctx, bool skip_radar = false) {
    kvfold::Geometry geom{};
    geom.n_head    = n_head;
    geom.n_head_kv = n_head_kv;
    geom.head_dim  = head_dim;
    geom.max_ctx   = max_ctx;
    kvfold::Config cfg{};
    cfg.skip_radar = skip_radar;
    kvfold::apply_env_overrides(cfg, "G9_FOLD_");
    return kvfold::estimate_total_bytes(geom, cfg, n_folded);
}

inline bool fold_kv_should_enable(const char * tag, int n_folded, int n_head, int n_head_kv, int head_dim,
                                  int max_ctx, bool skip_radar, int fallback_kv, bool log = true) {
    if (fold_kv_force()) return true;
    kvfold::Geometry geom{};
    geom.n_head    = n_head;
    geom.n_head_kv = n_head_kv;
    geom.head_dim  = head_dim;
    geom.max_ctx   = max_ctx;
    kvfold::Config cfg{};
    cfg.skip_radar = skip_radar;
    kvfold::apply_env_overrides(cfg, "G9_FOLD_");

    const size_t fb_bpt = fold_kv_fallback_bytes_per_tok(n_head_kv, head_dim, fallback_kv);
    if (kvfold::should_enable(geom, cfg, n_folded, fb_bpt)) return true;
    if (log) {
        const size_t fold_b = kvfold::estimate_total_bytes(geom, cfg, n_folded);
        const size_t fb_b   = (size_t) std::max(0, n_folded) * (size_t) std::max(0, max_ctx) * fb_bpt;
        std::fprintf(stderr,
                     "%s: --kv fold auto-routed to %s at ctx=%d (fold %.1f MB >= %s %.1f MB; set G9_FOLD_FORCE=1 to force)\n",
                     tag, fold_kv_fallback_name(fallback_kv), max_ctx,
                     fold_b / 1048576.0, fold_kv_fallback_name(fallback_kv), fb_b / 1048576.0);
    }
    return false;
}

using FoldKvLayout = kvfold::Layout;

class FoldKvCache {
public:
    static void stderr_logger(const char * msg, void *) {
        std::fprintf(stderr, "%s\n", msg);
    }

    bool init(int n_head, int n_head_kv, int head_dim, int max_ctx,
              int rope_dims = 0, float rope_base = 10000.0f, bool skip_radar = false) {
        kvfold::Geometry geom{};
        geom.n_head    = n_head;
        geom.n_head_kv = n_head_kv;
        geom.head_dim  = head_dim;
        geom.max_ctx   = max_ctx;
        geom.rope_dims = rope_dims;
        geom.rope_base = rope_base;

        kvfold::Config cfg{};
        cfg.skip_radar = skip_radar;
        kvfold::apply_env_overrides(cfg, "G9_FOLD_");

        return inner_.init(geom, cfg, kvfold::Allocator{}, kvfold::Logger{stderr_logger, nullptr});
    }

    void   reset()               { inner_.reset(); }
    size_t bytes() const         { return inner_.bytes(); }
    int    packed_chunks() const { return inner_.packed_chunks(); }

    void ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream,
                bool is_ring = false, FoldKvLayout layout = {}) {
        inner_.ingest(d_K, d_V, n_kv, stream, is_ring, layout);
    }

    void materialize_prefill(__half * d_K_lin, __half * d_V_lin,
                             const __half * d_K_hot, const __half * d_V_hot,
                             int pbase, hipStream_t stream,
                             FoldKvLayout lin_layout = {}, FoldKvLayout hot_layout = {}) {
        inner_.materialize_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, pbase, stream, lin_layout, hot_layout);
    }

    int materialize_sparse_prefill(const void * d_q, bool q_is_f16,
                                   __half * d_K_lin, __half * d_V_lin,
                                   const __half * d_K_hot, const __half * d_V_hot,
                                   int pbase, int nt, float attn_scale, hipStream_t stream,
                                   FoldKvLayout lin_layout = {}, FoldKvLayout hot_layout = {}) {
        return inner_.materialize_sparse_prefill(d_q, q_is_f16, d_K_lin, d_V_lin, d_K_hot, d_V_hot,
                                                 pbase, nt, attn_scale, stream, lin_layout, hot_layout);
    }

    void ingest_prefill(const __half * d_K_lin, const __half * d_V_lin,
                        __half * d_K_hot, __half * d_V_hot,
                        int pbase, int nt, hipStream_t stream,
                        FoldKvLayout lin_layout = {}, FoldKvLayout hot_layout = {},
                        int sparse_prefix = -1) {
        inner_.ingest_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, pbase, nt, stream,
                              lin_layout, hot_layout, sparse_prefix);
    }

    static void wait_prefill_ingest(hipStream_t stream) {
        kvfold::FoldKvCache::wait_prefill_ingest(stream);
    }

    void gather_kv(const int32_t * d_positions, int n_pos,
                   const __half * d_K_hot, const __half * d_V_hot,
                   __half * d_K_out, __half * d_V_out,
                   int n_kv, hipStream_t stream,
                   bool is_ring = true, FoldKvLayout hot_layout = {}) {
        inner_.gather_kv(d_positions, n_pos, d_K_hot, d_V_hot, d_K_out, d_V_out, n_kv, stream, is_ring, hot_layout);
    }

    void pack_pages_range(const __half * d_K_ring, const __half * d_V_ring,
                          int start_pos, int n_rows, int ring_offset, hipStream_t stream,
                          FoldKvLayout layout = {}) {
        inner_.pack_pages_range(d_K_ring, d_V_ring, start_pos, n_rows, ring_offset, stream, layout);
    }

    void unpack_pages_range(__half * d_K_dst, __half * d_V_dst,
                            int start_pos, int n_rows, hipStream_t stream,
                            FoldKvLayout layout = {}) {
        inner_.unpack_pages_range(d_K_dst, d_V_dst, start_pos, n_rows, stream, layout);
    }

    void unpack_qsa_blocks(__half * d_K_cache, __half * d_V_cache,
                           const int32_t * d_st, const int32_t * d_miss,
                           int MM, int Wb, int P, int max_blocks, hipStream_t stream,
                           FoldKvLayout layout = {}) {
        inner_.unpack_qsa_blocks(d_K_cache, d_V_cache, d_st, d_miss, MM, Wb, P, max_blocks, stream, layout);
    }

    bool indexed_mqa_decode(const float * d_q, const int32_t * d_positions,
                            const __half * d_K_hot, const __half * d_V_hot,
                            float * d_partials, int n_heads, int full_dim,
                            int limit, int n_kv, hipStream_t stream,
                            bool is_ring = true, FoldKvLayout hot_layout = {}) {
        return inner_.indexed_mqa_decode(d_q, d_positions, d_K_hot, d_V_hot, d_partials,
                                         n_heads, full_dim, limit, n_kv, stream, is_ring, hot_layout);
    }

    bool decode_attn(const float * d_q, const __half * d_K, const __half * d_V,
                     const float * d_gate, float * d_out, int n_kv, float attn_scale,
                     hipStream_t stream, bool is_ring = false, FoldKvLayout layout = {},
                     const float * d_sink = nullptr,
                     const float * d_rel_tbl = nullptr, int rel_ext = 0) {
        return inner_.decode_attn(d_q, d_K, d_V, d_gate, d_out, n_kv, attn_scale,
                                  stream, is_ring, layout, d_sink, d_rel_tbl, rel_ext);
    }

private:
    kvfold::FoldKvCache inner_;
};

inline bool fold_kv_slim_enabled() {
    const char * e = std::getenv("G9_FOLD_PF_SLIM");
    return e && *e && std::atoi(e) != 0;
}

inline float fold_kv_slim_keep_ratio() {
    const char * e = std::getenv("G9_FOLD_PF_SLIM_KEEP");
    if (!e || !*e) return 0.50f;
    return std::max(0.15f, std::min(0.95f, std::strtof(e, nullptr)));
}

inline int fold_kv_slim_start_layer(int n_layers) {
    kvfold::Config cfg{};
    kvfold::apply_env_overrides(cfg, "G9_FOLD_");
    return kvfold::resolve_slim_start_layer(n_layers, cfg);
}

inline int fold_kv_slim_compact(const float * d_x_in, float * d_x_out, int nt, int E, int pbase,
                                float keep_ratio, hipStream_t stream, const float * d_pend = nullptr) {
    return kvfold::slim_compact_blocks(d_x_in, d_x_out, nt, E, pbase, keep_ratio, stream, d_pend,
                                       kvfold::Logger{FoldKvCache::stderr_logger, nullptr});
}

} // namespace g9
