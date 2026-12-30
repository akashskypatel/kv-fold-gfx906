#ifndef KVFOLD_C_H
#define KVFOLD_C_H

/*
 * Stable C11 ABI for kv-fold-gfx906 (Fold-KV v4.4).
 * Suitable for C, ggml/llama.cpp, Rust, Zig, or Python ctypes bindings.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kvfold_cache * kvfold_handle_t;

typedef struct kvfold_geometry {
    int32_t       n_head;
    int32_t       n_head_kv;
    int32_t       head_dim;
    int32_t       max_ctx;
    int32_t       rope_dims;
    float         rope_base;
    const float * custom_inv_freq; /* optional [rope_dims/2], NULL for standard rope_base */
} kvfold_geometry_t;

typedef struct kvfold_config {
    int32_t sink_tokens;
    int32_t hot_window_pages;
    int32_t k_min;
    int32_t k_max;
    float   pr_tau;
    float   pr_gamma;
    int32_t skip_radar;
    int32_t v2bit;
    int32_t use_h32;
    int32_t use_spread;
    int32_t ht_tail;
    int32_t use_residual;
    float   res_var_scale;
    int32_t sel_stride;
    int32_t use_sparse_pf;
    int32_t pf_k;
    int32_t use_async_ingest;
    float   cold_k_gain;
    int32_t s15_k;
    float   s15_pair_blend;
    int32_t use_slim_pf;
    float   slim_keep_ratio;
    int32_t slim_start_layer;
} kvfold_config_t;

typedef struct kvfold_layout {
    size_t row_stride;  /* fp16 elements between token slots (0 => n_head_kv * head_dim) */
    size_t head_stride; /* fp16 elements between KV heads    (0 => head_dim) */
} kvfold_layout_t;

typedef struct kvfold_allocator {
    void * (*alloc)(size_t bytes, void * ctx);
    void   (*free)(void * ptr, void * ctx);
    void * ctx;
} kvfold_allocator_t;

typedef void (*kvfold_log_fn)(const char * msg, void * ctx);

/* Populate default v4.4 config values. */
kvfold_config_t kvfold_default_config(void);

/* Apply opt-in environment overrides (e.g. prefix = "KVFOLD_"). */
void kvfold_apply_env_overrides(kvfold_config_t * cfg, const char * prefix);

/* Estimate total VRAM across n_layers (hot rings + 1 shared prefill scratch + archives). */
size_t kvfold_estimate_total_bytes(const kvfold_geometry_t * geom,
                                   const kvfold_config_t * cfg,
                                   int32_t n_layers);

/* Lifecycle */
kvfold_handle_t kvfold_create(void);
void            kvfold_destroy(kvfold_handle_t h);
int32_t         kvfold_init(kvfold_handle_t h,
                            const kvfold_geometry_t * geom,
                            const kvfold_config_t * cfg,
                            const kvfold_allocator_t * allocator,
                            kvfold_log_fn log_fn,
                            void * log_ctx);
void            kvfold_reset(kvfold_handle_t h);
size_t          kvfold_bytes(kvfold_handle_t h);
int32_t         kvfold_packed_chunks(kvfold_handle_t h);

/* Operations (d_K / d_V are device fp16 pointers; stream is hipStream_t cast to void*). */
void kvfold_ingest(kvfold_handle_t h,
                   const void * d_K,
                   const void * d_V,
                   int32_t n_kv,
                   void * hip_stream,
                   int32_t is_ring,
                   const kvfold_layout_t * layout);

void kvfold_materialize_prefill(kvfold_handle_t h,
                                void * d_K_lin,
                                void * d_V_lin,
                                const void * d_K_hot,
                                const void * d_V_hot,
                                int32_t pbase,
                                void * hip_stream,
                                const kvfold_layout_t * lin_layout,
                                const kvfold_layout_t * hot_layout);

int32_t kvfold_materialize_sparse_prefill(kvfold_handle_t h,
                                          const void * d_q,
                                          int32_t q_is_f16,
                                          void * d_K_lin,
                                          void * d_V_lin,
                                          const void * d_K_hot,
                                          const void * d_V_hot,
                                          int32_t pbase,
                                          int32_t nt,
                                          float attn_scale,
                                          void * hip_stream,
                                          const kvfold_layout_t * lin_layout,
                                          const kvfold_layout_t * hot_layout);

void kvfold_ingest_prefill(kvfold_handle_t h,
                           const void * d_K_lin,
                           const void * d_V_lin,
                           void * d_K_hot,
                           void * d_V_hot,
                           int32_t pbase,
                           int32_t nt,
                           void * hip_stream,
                           const kvfold_layout_t * lin_layout,
                           const kvfold_layout_t * hot_layout);

void kvfold_ingest_prefill_sparse(kvfold_handle_t h,
                                  const void * d_K_lin,
                                  const void * d_V_lin,
                                  void * d_K_hot,
                                  void * d_V_hot,
                                  int32_t pbase,
                                  int32_t nt,
                                  void * hip_stream,
                                  const kvfold_layout_t * lin_layout,
                                  const kvfold_layout_t * hot_layout,
                                  int32_t sparse_prefix);

void kvfold_wait_prefill_ingest(void * hip_stream);

void kvfold_gather_kv(kvfold_handle_t h,
                      const int32_t * d_positions,
                      int32_t n_pos,
                      const void * d_K_hot,
                      const void * d_V_hot,
                      void * d_K_out,
                      void * d_V_out,
                      int32_t n_kv,
                      void * hip_stream,
                      int32_t is_ring,
                      const kvfold_layout_t * hot_layout);

void kvfold_pack_pages_range(kvfold_handle_t h,
                             const void * d_K_ring,
                             const void * d_V_ring,
                             int32_t start_pos,
                             int32_t n_rows,
                             int32_t ring_offset,
                             void * hip_stream,
                             const kvfold_layout_t * layout);

void kvfold_unpack_pages_range(kvfold_handle_t h,
                               void * d_K_dst,
                               void * d_V_dst,
                               int32_t start_pos,
                               int32_t n_rows,
                               void * hip_stream,
                               const kvfold_layout_t * layout);

void kvfold_unpack_qsa_blocks(kvfold_handle_t h,
                              void * d_K_cache,
                              void * d_V_cache,
                              const int32_t * d_st,
                              const int32_t * d_miss,
                              int32_t MM,
                              int32_t Wb,
                              int32_t P,
                              int32_t max_blocks,
                              void * hip_stream,
                              const kvfold_layout_t * layout);

int32_t kvfold_indexed_mqa_decode(kvfold_handle_t h,
                                  const float * d_q,
                                  const int32_t * d_positions,
                                  const void * d_K_hot,
                                  const void * d_V_hot,
                                  float * d_partials,
                                  int32_t n_heads,
                                  int32_t full_dim,
                                  int32_t limit,
                                  int32_t n_kv,
                                  void * hip_stream,
                                  int32_t is_ring,
                                  const kvfold_layout_t * hot_layout);

/* Returns 1 if Fold-KV executed decode, 0 if caller should fall back to dense FP16. */
int32_t kvfold_decode_attn(kvfold_handle_t h,
                           const float * d_q,
                           const void * d_K,
                           const void * d_V,
                           const float * d_gate,
                           float * d_out,
                           int32_t n_kv,
                           float attn_scale,
                           void * hip_stream,
                           int32_t is_ring,
                           const kvfold_layout_t * layout,
                           const float * d_sink);

/* Variant of kvfold_decode_attn with optional relative-position bias table [n_head, rel_ext]. */
int32_t kvfold_decode_attn_rel(kvfold_handle_t h,
                               const float * d_q,
                               const void * d_K,
                               const void * d_V,
                               const float * d_gate,
                               float * d_out,
                               int32_t n_kv,
                               float attn_scale,
                               void * hip_stream,
                               int32_t is_ring,
                               const kvfold_layout_t * layout,
                               const float * d_sink,
                               const float * d_rel_tbl,
                               int32_t rel_ext);

/* Tier 3 (Opt-In): SlimInfer B=64 Dynamic Block Pruning (arXiv:2508.06447). */
int32_t kvfold_slim_compact_blocks(const float * d_x_in,
                                   float * d_x_out,
                                   int32_t nt,
                                   int32_t E,
                                   int32_t pbase,
                                   float keep_ratio,
                                   void * hip_stream,
                                   const float * d_pend,
                                   kvfold_log_fn log_fn,
                                   void * log_ctx);

#ifdef __cplusplus
}
#endif

#endif /* KVFOLD_C_H */
