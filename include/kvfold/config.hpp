#pragma once
// Engine-agnostic configuration, geometry, layout, allocator, and VRAM estimator for Fold-KV v4.4.
#include "kvfold/primitives.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace kvfold {

// Attention layer geometry (model-agnostic).
struct Geometry {
    int   n_head    = 0;          // total query heads
    int   n_head_kv = 0;          // KV heads (G = n_head / n_head_kv)
    int   head_dim  = 128;        // per-head dimension (64, 128, 192, or 256)
    int   max_ctx   = 4096;       // maximum sequence length to support
    int   rope_dims = 0;          // RoPE-rotated dims [0..rope_dims) (0 for NoPE)
    float rope_base = 10000.0f;   // RoPE theta base (ignored when rope_dims == 0)
    // Optional caller-supplied host inverse frequencies [rope_dims/2] (e.g. YaRN/LongRoPE).
    // If null, computed as rope_base^(-2*i / rope_dims).
    const float * custom_inv_freq = nullptr;
};

// Runtime behavior knobs (zero hidden environment reads unless caller invokes apply_env_overrides).
struct Config {
    int   sink_tokens      = HOT_SINK_CAP; // S: pinned FP16 sink tokens [0..S-1]
    int   hot_window_pages = 4;            // W: hot window pages (W * 64 tokens)
    int   k_min            = 8;            // min unfolded cold pages per KV head
    int   k_max            = 16;           // max unfolded cold pages per KV head (<= MAX_K)
    float pr_tau           = 0.7f;         // softmax temperature on top-K z-scores
    float pr_gamma         = 1.5f;         // Participation-Ratio multiplier for k_eff
    bool  skip_radar       = false;        // true for models with a native sparse indexer
    bool  v2bit            = false;        // asymmetric K3 / V2 mode (2-bit Lloyd-Max values)
    bool  use_h32          = true;         // H32 block rotation on V and NoPE K dims
    bool  use_spread       = true;         // log-normal within-sub-block variance radar bonus
    int   ht_tail          = 0;            // opt-in systematic PPS Horvitz-Thompson tail pages (0..8)
    bool  use_residual     = false;        // opt-in zero-drop value moment residual
    float res_var_scale    = 0.0f;         // diagonal key variance weight in residual [0..1]
    int   sel_stride       = 1;            // periodic radar reuse stride (1..16)
    bool  use_sparse_pf    = true;         // block-sparse prefill compaction (XAttention + Prism + FlashPrefill V2, on by default)
    int   pf_k             = 48;           // top-k cold pages materialized per KV head in sparse prefill [8..MAX_PF_K]
    bool  use_async_ingest = true;         // overlap ingest_prefill on per-device side HIP stream
    float cold_k_gain      = 1.0172f;      // MMSE key temperature equalization for 3-bit K vs FP16 hot window (PhaseAttn v6/v7)
    int   s15_k            = 24;           // Stage-1.5 exact cold-K + coherent-pair candidate pool [0..MAX_PF_K] (0=off)
    float s15_pair_blend   = 0.5f;         // Stage-1.5 coherent-pair blend weight [0..1]
    bool  use_slim_pf      = false;        // Tier-3 opt-in SlimInfer B=64 dynamic block pruning (arXiv:2508.06447)
    float slim_keep_ratio  = 0.50f;        // SlimInfer kept block fraction [0.15..0.95]
    int   slim_start_layer = -1;           // SlimInfer start layer (-1 => max(1, n_layers / 4))
};

// Strided memory descriptor for caller-owned FP16 KV slabs (token-major, head-major, or interleaved).
struct Layout {
    size_t row_stride  = 0; // __half elements between token slot t and t+1 (0 => n_head_kv * head_dim)
    size_t head_stride = 0; // __half elements between KV head h and h+1  (0 => head_dim)
};

// Optional custom device memory allocator (defaults to hipMalloc / hipFree when alloc == nullptr).
struct Allocator {
    void * (*alloc)(size_t bytes, void * ctx) = nullptr;
    void   (*free)(void * ptr, void * ctx)    = nullptr;
    void * ctx                                = nullptr;
};

// Optional diagnostic log callback (silent when null).
using LogFn = void (*)(const char * msg, void * ctx);

struct Logger {
    LogFn  fn  = nullptr;
    void * ctx = nullptr;
};

// Opt-in environment variable overrides (e.g. prefix="KVFOLD_" or "G9_FOLD_").
inline void apply_env_overrides(Config & cfg, const char * prefix = "KVFOLD_") {
    auto get = [&](const char * suffix) -> const char * {
        std::string key = std::string(prefix ? prefix : "KVFOLD_") + suffix;
        const char * v = std::getenv(key.c_str());
        return (v && *v) ? v : nullptr;
    };
    if (const char * e = get("KMIN")) {
        cfg.k_min = std::max(1, std::min(MAX_K, std::atoi(e)));
    }
    if (const char * e = get("KMAX")) {
        cfg.k_max = std::max(cfg.k_min, std::min(MAX_K, std::atoi(e)));
    }
    if (const char * e = get("PR_TAU")) {
        const float v = std::strtof(e, nullptr);
        if (v > 0.01f) cfg.pr_tau = v;
    }
    if (const char * e = get("V2")) {
        cfg.v2bit = (std::atoi(e) != 0);
    }
    if (const char * e = get("H32")) {
        cfg.use_h32 = (std::atoi(e) != 0);
    }
    if (const char * e = get("SPREAD")) {
        cfg.use_spread = (std::atoi(e) != 0);
    }
    if (const char * e = get("HT_TAIL")) {
        cfg.ht_tail = std::max(0, std::min(8, std::atoi(e)));
    }
    if (const char * e = get("RESIDUAL")) {
        cfg.use_residual = (std::atoi(e) != 0);
    }
    if (const char * e = get("RES_VAR")) {
        cfg.res_var_scale = std::max(0.0f, std::min(1.0f, std::strtof(e, nullptr)));
    }
    if (const char * e = get("STRIDE")) {
        cfg.sel_stride = std::max(1, std::min(16, std::atoi(e)));
    }
    if (const char * e = get("PF_SPARSE")) {
        cfg.use_sparse_pf = (std::atoi(e) != 0);
    }
    if (const char * e = get("PF_K")) {
        cfg.pf_k = std::max(8, std::min(MAX_PF_K, std::atoi(e)));
    }
    if (const char * e = get("ASYNC_INGEST")) {
        cfg.use_async_ingest = (std::atoi(e) != 0);
    }
    if (const char * e = get("COLD_K_GAIN")) {
        const float v = std::strtof(e, nullptr);
        if (v >= 0.5f && v <= 2.0f) cfg.cold_k_gain = v;
    }
    if (const char * e = get("S15_K")) {
        cfg.s15_k = std::max(0, std::min(MAX_PF_K, std::atoi(e)));
    }
    if (const char * e = get("S15_PAIR")) {
        cfg.s15_pair_blend = std::max(0.0f, std::min(1.0f, std::strtof(e, nullptr)));
    }
    if (const char * e = get("PF_SLIM")) {
        cfg.use_slim_pf = (std::atoi(e) != 0);
    }
    if (const char * e = get("PF_SLIM_KEEP")) {
        cfg.slim_keep_ratio = std::max(0.15f, std::min(0.95f, std::strtof(e, nullptr)));
    }
    if (const char * e = get("PF_SLIM_LAYER")) {
        cfg.slim_start_layer = std::max(1, std::atoi(e));
    }
}

// Resolve SlimInfer start layer from Config (default: max(1, n_layers / 4)).
inline int resolve_slim_start_layer(int n_layers, const Config & cfg) {
    if (n_layers <= 1) return 1;
    if (cfg.slim_start_layer > 0) {
        return std::max(1, std::min(n_layers - 1, cfg.slim_start_layer));
    }
    return std::max(1, n_layers / 4);
}

// Exact per-layer archive + radar scratch estimate (excluding caller-owned hot ring & prefill scratch).
inline size_t estimate_layer_archive_bytes(const Geometry & geom, const Config & cfg) {
    if (geom.n_head_kv <= 0 || geom.head_dim <= 0 || geom.max_ctx <= 0) return 0;
    const size_t Hkv        = (size_t) geom.n_head_kv;
    const size_t D          = (size_t) geom.head_dim;
    const size_t max_chunks = (size_t) std::max(16, (geom.max_ctx + CHUNK_SIZE - 1) / CHUNK_SIZE + 2);
    const size_t k_words    = (size_t) kivi3_words(geom.head_dim);
    const size_t v_words    = cfg.v2bit ? (size_t) v2_words(geom.head_dim) : k_words;
    const size_t n_vg       = D / V_GROUP_SIZE;

    const size_t k_codes = max_chunks * CHUNK_SIZE * k_words * sizeof(uint32_t);
    const size_t v_codes = max_chunks * CHUNK_SIZE * v_words * sizeof(uint32_t);
    const size_t k_meta  = max_chunks * D * 2;
    const size_t v_meta  = max_chunks * CHUNK_SIZE * n_vg * 2;
    size_t per_layer = Hkv * (k_codes + v_codes + 2 * k_meta + 2 * v_meta);

    if (!cfg.skip_radar) {
        const size_t G          = (size_t) std::max(1, geom.n_head / geom.n_head_kv);
        const int    k_max      = std::max(1, std::min(MAX_K, cfg.k_max));
        const int    ht_tail    = std::max(0, std::min(8, cfg.ht_tail));
        const size_t max_hot_s  = (size_t) ((cfg.sink_tokens + (cfg.hot_window_pages + 2) * CHUNK_SIZE + CHUNK_SIZE - 1) / CHUNK_SIZE);
        const size_t max_cold_s = (size_t) std::min(MAX_K, k_max + ht_tail);
        const size_t max_splits = max_hot_s + max_cold_s + (cfg.use_residual ? (size_t) RES_SPLITS : 0u);
        const size_t radar =
            D * sizeof(float) +
            Hkv * (
                D * sizeof(float) +
                k_meta +                                              // d_v_page_mean (__half)
                max_chunks * SUBBLOCKS * D * sizeof(int8_t) +
                max_chunks * SUBBLOCKS * (cfg.use_spread ? 2u : 1u) * sizeof(float) +
                G * D * (2 * sizeof(float) + sizeof(int8_t)) +
                G * 2 * sizeof(float) +
                max_chunks * sizeof(float) +
                MAX_K * (sizeof(int32_t) + sizeof(float)) +
                sizeof(int32_t) +
                max_splits * G * (D + 2) * sizeof(float) +
                PF_QGROUPS * G * (D * sizeof(int8_t) + 2 * sizeof(float)) +
                MAX_PF_K * (sizeof(int32_t) + sizeof(float))
            );
        per_layer += radar;
    }
    return per_layer;
}

// Total VRAM estimate across n_layers (per-layer FP16 hot ring + 1 shared linear FP16 prefill scratch + archives).
inline size_t estimate_total_bytes(const Geometry & geom, const Config & cfg, int n_layers) {
    if (n_layers <= 0 || geom.n_head_kv <= 0 || geom.head_dim <= 0 || geom.max_ctx <= 0) return 0;
    const size_t L         = (size_t) n_layers;
    const size_t ctx       = (size_t) geom.max_ctx;
    const size_t hot_rows  = std::min<size_t>(ctx, (size_t) (cfg.sink_tokens + HOT_RING_LEN));
    const size_t row_f16   = (size_t) geom.n_head_kv * 2 * (size_t) geom.head_dim * 2;
    const size_t hot_bytes = L * hot_rows * row_f16;
    const size_t pf_bytes  = ctx * row_f16;
    return hot_bytes + pf_bytes + L * estimate_layer_archive_bytes(geom, cfg);
}

// Pure-math memory-conservative crossover check against any baseline KV format cost (bytes/tok/layer).
inline bool should_enable(const Geometry & geom, const Config & cfg, int n_layers,
                          size_t baseline_bytes_per_tok_per_layer) {
    if (n_layers <= 1 || geom.max_ctx <= (cfg.sink_tokens + HOT_RING_LEN)) return false;
    const size_t fold_b = estimate_total_bytes(geom, cfg, n_layers);
    const size_t base_b = (size_t) n_layers * (size_t) geom.max_ctx * baseline_bytes_per_tok_per_layer;
    return fold_b < base_b;
}

} // namespace kvfold
