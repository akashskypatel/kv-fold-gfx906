// Stable C11 ABI wrapper over kvfold::FoldKvCache.
#include "kvfold/kvfold_c.h"
#include "kvfold/cache.hpp"

struct kvfold_cache {
    kvfold::FoldKvCache inner;
};

static kvfold::Geometry to_cpp_geom(const kvfold_geometry_t * g) {
    kvfold::Geometry out{};
    if (!g) return out;
    out.n_head          = g->n_head;
    out.n_head_kv       = g->n_head_kv;
    out.head_dim        = g->head_dim;
    out.max_ctx         = g->max_ctx;
    out.rope_dims       = g->rope_dims;
    out.rope_base       = g->rope_base;
    out.custom_inv_freq = g->custom_inv_freq;
    return out;
}

static kvfold::Config to_cpp_cfg(const kvfold_config_t * c) {
    kvfold::Config out{};
    if (!c) return out;
    out.sink_tokens      = c->sink_tokens;
    out.hot_window_pages = c->hot_window_pages;
    out.k_min            = c->k_min;
    out.k_max            = c->k_max;
    out.pr_tau           = c->pr_tau;
    out.pr_gamma         = c->pr_gamma;
    out.skip_radar       = c->skip_radar != 0;
    out.v2bit            = c->v2bit != 0;
    out.use_h32          = c->use_h32 != 0;
    out.use_spread       = c->use_spread != 0;
    out.ht_tail          = c->ht_tail;
    out.use_residual     = c->use_residual != 0;
    out.res_var_scale    = c->res_var_scale;
    out.sel_stride       = c->sel_stride;
    out.use_sparse_pf    = c->use_sparse_pf != 0;
    out.pf_k             = c->pf_k;
    out.use_async_ingest = c->use_async_ingest != 0;
    out.cold_k_gain      = c->cold_k_gain;
    out.s15_k            = c->s15_k;
    out.s15_pair_blend   = c->s15_pair_blend;
    out.use_slim_pf      = c->use_slim_pf != 0;
    out.slim_keep_ratio  = c->slim_keep_ratio;
    out.slim_start_layer = c->slim_start_layer;
    return out;
}

static kvfold_config_t to_c_cfg(const kvfold::Config & c) {
    kvfold_config_t out{};
    out.sink_tokens      = c.sink_tokens;
    out.hot_window_pages = c.hot_window_pages;
    out.k_min            = c.k_min;
    out.k_max            = c.k_max;
    out.pr_tau           = c.pr_tau;
    out.pr_gamma         = c.pr_gamma;
    out.skip_radar       = c.skip_radar ? 1 : 0;
    out.v2bit            = c.v2bit ? 1 : 0;
    out.use_h32          = c.use_h32 ? 1 : 0;
    out.use_spread       = c.use_spread ? 1 : 0;
    out.ht_tail          = c.ht_tail;
    out.use_residual     = c.use_residual ? 1 : 0;
    out.res_var_scale    = c.res_var_scale;
    out.sel_stride       = c.sel_stride;
    out.use_sparse_pf    = c.use_sparse_pf ? 1 : 0;
    out.pf_k             = c.pf_k;
    out.use_async_ingest = c.use_async_ingest ? 1 : 0;
    out.cold_k_gain      = c.cold_k_gain;
    out.s15_k            = c.s15_k;
    out.s15_pair_blend   = c.s15_pair_blend;
    out.use_slim_pf      = c.use_slim_pf ? 1 : 0;
    out.slim_keep_ratio  = c.slim_keep_ratio;
    out.slim_start_layer = c.slim_start_layer;
    return out;
}

static kvfold::Layout to_cpp_layout(const kvfold_layout_t * l) {
    kvfold::Layout out{};
    if (!l) return out;
    out.row_stride  = l->row_stride;
    out.head_stride = l->head_stride;
    return out;
}

extern "C" {

kvfold_config_t kvfold_default_config(void) {
    return to_c_cfg(kvfold::Config{});
}

void kvfold_apply_env_overrides(kvfold_config_t * cfg, const char * prefix) {
    if (!cfg) return;
    kvfold::Config cpp = to_cpp_cfg(cfg);
    kvfold::apply_env_overrides(cpp, prefix);
    *cfg = to_c_cfg(cpp);
}

size_t kvfold_estimate_total_bytes(const kvfold_geometry_t * geom,
                                   const kvfold_config_t * cfg,
                                   int32_t n_layers) {
    if (!geom) return 0;
    return kvfold::estimate_total_bytes(to_cpp_geom(geom), to_cpp_cfg(cfg), n_layers);
}

kvfold_handle_t kvfold_create(void) {
    return new kvfold_cache();
}

void kvfold_destroy(kvfold_handle_t h) {
    delete h;
}

int32_t kvfold_init(kvfold_handle_t h,
                    const kvfold_geometry_t * geom,
                    const kvfold_config_t * cfg,
                    const kvfold_allocator_t * allocator,
                    kvfold_log_fn log_fn,
                    void * log_ctx) {
    if (!h || !geom) return 0;
    kvfold::Allocator alloc{};
    if (allocator) {
        alloc.alloc = allocator->alloc;
        alloc.free  = allocator->free;
        alloc.ctx   = allocator->ctx;
    }
    kvfold::Logger logger{log_fn, log_ctx};
    return h->inner.init(to_cpp_geom(geom), to_cpp_cfg(cfg), alloc, logger) ? 1 : 0;
}

void kvfold_reset(kvfold_handle_t h) {
    if (h) h->inner.reset();
}

size_t kvfold_bytes(kvfold_handle_t h) {
    return h ? h->inner.bytes() : 0;
}

int32_t kvfold_packed_chunks(kvfold_handle_t h) {
    return h ? h->inner.packed_chunks() : 0;
}

void kvfold_ingest(kvfold_handle_t h,
                   const void * d_K,
                   const void * d_V,
                   int32_t n_kv,
                   void * hip_stream,
                   int32_t is_ring,
                   const kvfold_layout_t * layout) {
    if (!h) return;
    h->inner.ingest(static_cast<const __half *>(d_K),
                    static_cast<const __half *>(d_V),
                    n_kv,
                    static_cast<hipStream_t>(hip_stream),
                    is_ring != 0,
                    to_cpp_layout(layout));
}

void kvfold_materialize_prefill(kvfold_handle_t h,
                                void * d_K_lin,
                                void * d_V_lin,
                                const void * d_K_hot,
                                const void * d_V_hot,
                                int32_t pbase,
                                void * hip_stream,
                                const kvfold_layout_t * lin_layout,
                                const kvfold_layout_t * hot_layout) {
    if (!h) return;
    h->inner.materialize_prefill(static_cast<__half *>(d_K_lin),
                                 static_cast<__half *>(d_V_lin),
                                 static_cast<const __half *>(d_K_hot),
                                 static_cast<const __half *>(d_V_hot),
                                 pbase,
                                 static_cast<hipStream_t>(hip_stream),
                                 to_cpp_layout(lin_layout),
                                 to_cpp_layout(hot_layout));
}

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
                                          const kvfold_layout_t * hot_layout) {
    if (!h) return pbase;
    return h->inner.materialize_sparse_prefill(d_q,
                                               q_is_f16 != 0,
                                               static_cast<__half *>(d_K_lin),
                                               static_cast<__half *>(d_V_lin),
                                               static_cast<const __half *>(d_K_hot),
                                               static_cast<const __half *>(d_V_hot),
                                               pbase,
                                               nt,
                                               attn_scale,
                                               static_cast<hipStream_t>(hip_stream),
                                               to_cpp_layout(lin_layout),
                                               to_cpp_layout(hot_layout));
}

void kvfold_ingest_prefill(kvfold_handle_t h,
                           const void * d_K_lin,
                           const void * d_V_lin,
                           void * d_K_hot,
                           void * d_V_hot,
                           int32_t pbase,
                           int32_t nt,
                           void * hip_stream,
                           const kvfold_layout_t * lin_layout,
                           const kvfold_layout_t * hot_layout) {
    if (!h) return;
    h->inner.ingest_prefill(static_cast<const __half *>(d_K_lin),
                            static_cast<const __half *>(d_V_lin),
                            static_cast<__half *>(d_K_hot),
                            static_cast<__half *>(d_V_hot),
                            pbase,
                            nt,
                            static_cast<hipStream_t>(hip_stream),
                            to_cpp_layout(lin_layout),
                            to_cpp_layout(hot_layout),
                            -1);
}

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
                                  int32_t sparse_prefix) {
    if (!h) return;
    h->inner.ingest_prefill(static_cast<const __half *>(d_K_lin),
                            static_cast<const __half *>(d_V_lin),
                            static_cast<__half *>(d_K_hot),
                            static_cast<__half *>(d_V_hot),
                            pbase,
                            nt,
                            static_cast<hipStream_t>(hip_stream),
                            to_cpp_layout(lin_layout),
                            to_cpp_layout(hot_layout),
                            sparse_prefix);
}

void kvfold_wait_prefill_ingest(void * hip_stream) {
    kvfold::FoldKvCache::wait_prefill_ingest(static_cast<hipStream_t>(hip_stream));
}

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
                      const kvfold_layout_t * hot_layout) {
    if (!h) return;
    h->inner.gather_kv(d_positions,
                       n_pos,
                       static_cast<const __half *>(d_K_hot),
                       static_cast<const __half *>(d_V_hot),
                       static_cast<__half *>(d_K_out),
                       static_cast<__half *>(d_V_out),
                       n_kv,
                       static_cast<hipStream_t>(hip_stream),
                       is_ring != 0,
                       to_cpp_layout(hot_layout));
}

void kvfold_pack_pages_range(kvfold_handle_t h,
                             const void * d_K_ring,
                             const void * d_V_ring,
                             int32_t start_pos,
                             int32_t n_rows,
                             int32_t ring_offset,
                             void * hip_stream,
                             const kvfold_layout_t * layout) {
    if (!h) return;
    h->inner.pack_pages_range(static_cast<const __half *>(d_K_ring),
                              static_cast<const __half *>(d_V_ring),
                              start_pos,
                              n_rows,
                              ring_offset,
                              static_cast<hipStream_t>(hip_stream),
                              to_cpp_layout(layout));
}

void kvfold_unpack_pages_range(kvfold_handle_t h,
                               void * d_K_dst,
                               void * d_V_dst,
                               int32_t start_pos,
                               int32_t n_rows,
                               void * hip_stream,
                               const kvfold_layout_t * layout) {
    if (!h) return;
    h->inner.unpack_pages_range(static_cast<__half *>(d_K_dst),
                                static_cast<__half *>(d_V_dst),
                                start_pos,
                                n_rows,
                                static_cast<hipStream_t>(hip_stream),
                                to_cpp_layout(layout));
}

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
                              const kvfold_layout_t * layout) {
    if (!h) return;
    h->inner.unpack_qsa_blocks(static_cast<__half *>(d_K_cache),
                               static_cast<__half *>(d_V_cache),
                               d_st,
                               d_miss,
                               MM,
                               Wb,
                               P,
                               max_blocks,
                               static_cast<hipStream_t>(hip_stream),
                               to_cpp_layout(layout));
}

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
                                  const kvfold_layout_t * hot_layout) {
    if (!h) return 0;
    return h->inner.indexed_mqa_decode(d_q,
                                       d_positions,
                                       static_cast<const __half *>(d_K_hot),
                                       static_cast<const __half *>(d_V_hot),
                                       d_partials,
                                       n_heads,
                                       full_dim,
                                       limit,
                                       n_kv,
                                       static_cast<hipStream_t>(hip_stream),
                                       is_ring != 0,
                                       to_cpp_layout(hot_layout))
               ? 1
               : 0;
}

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
                           const float * d_sink) {
    if (!h) return 0;
    return h->inner.decode_attn(d_q,
                                static_cast<const __half *>(d_K),
                                static_cast<const __half *>(d_V),
                                d_gate,
                                d_out,
                                n_kv,
                                attn_scale,
                                static_cast<hipStream_t>(hip_stream),
                                is_ring != 0,
                                to_cpp_layout(layout),
                                d_sink)
               ? 1
               : 0;
}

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
                               int32_t rel_ext) {
    if (!h) return 0;
    return h->inner.decode_attn(d_q,
                                static_cast<const __half *>(d_K),
                                static_cast<const __half *>(d_V),
                                d_gate,
                                d_out,
                                n_kv,
                                attn_scale,
                                static_cast<hipStream_t>(hip_stream),
                                is_ring != 0,
                                to_cpp_layout(layout),
                                d_sink,
                                d_rel_tbl,
                                rel_ext)
               ? 1
               : 0;
}

int32_t kvfold_slim_compact_blocks(const float * d_x_in,
                                   float * d_x_out,
                                   int32_t nt,
                                   int32_t E,
                                   int32_t pbase,
                                   float keep_ratio,
                                   void * hip_stream,
                                   const float * d_pend,
                                   kvfold_log_fn log_fn,
                                   void * log_ctx) {
    kvfold::Logger logger{log_fn, log_ctx};
    return kvfold::slim_compact_blocks(d_x_in,
                                       d_x_out,
                                       nt,
                                       E,
                                       pbase,
                                       keep_ratio,
                                       static_cast<hipStream_t>(hip_stream),
                                       d_pend,
                                       logger);
}

} // extern "C"
