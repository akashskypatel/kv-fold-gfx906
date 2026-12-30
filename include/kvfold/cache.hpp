#pragma once
// Engine-agnostic C++17 Pimpl runtime for Fold-KV v4.4 on AMD Instinct MI50 (gfx906).
#include "kvfold/config.hpp"

namespace kvfold {

class FoldKvCache {
public:
    FoldKvCache();
    ~FoldKvCache();
    FoldKvCache(const FoldKvCache &) = delete;
    FoldKvCache & operator=(const FoldKvCache &) = delete;
    FoldKvCache(FoldKvCache && other) noexcept;
    FoldKvCache & operator=(FoldKvCache && other) noexcept;

    // Initialize device slabs for one attention layer.
    bool init(const Geometry & geom, const Config & cfg = {},
              Allocator allocator = {}, Logger logger = {});
    void reset();

    bool   ready() const;
    size_t bytes() const;
    int    packed_chunks() const;

    // Pack newly aged-out cold pages into pre-RoPE KIVI-3 (+ H32 + 16-token M_IR INT8 radar).
    // When is_ring=true, d_K/d_V are indexed via hot_slot(pos, S).
    void ingest(const __half * d_K, const __half * d_V, int n_kv, hipStream_t stream,
                bool is_ring = false, Layout layout = {});

    // Prefill helper (ring mode): reconstruct d_K_lin[0..pbase-1] / d_V_lin[0..pbase-1] from
    // the cold archive + FP16 hot ring so prefill attention runs at full FP16 speed.
    void materialize_prefill(__half * d_K_lin, __half * d_V_lin,
                             const __half * d_K_hot, const __half * d_V_hot,
                             int pbase, hipStream_t stream,
                             Layout lin_layout = {}, Layout hot_layout = {});

    // Block-sparse prefill helper (ring mode): given post-RoPE query d_q [nt, n_head, d] and
    // newly written K/V at d_K_lin[pbase..pbase+nt-1], scores all cold pages via the M_IR INT8
    // radar, unpacks only the top-pf_k cold pages + hot sinks/tail + new chunk into
    // d_K_lin[0..n_sparse+nt-1], and returns n_sparse (effective prefix length for attention).
    // Falls back to dense materialize_prefill() and returns pbase when use_sparse_pf=false,
    // skip_radar=true, or cold pages are too few for disjoint compaction.
    int materialize_sparse_prefill(const void * d_q, bool q_is_f16,
                                   __half * d_K_lin, __half * d_V_lin,
                                   const __half * d_K_hot, const __half * d_V_hot,
                                   int pbase, int nt, float attn_scale, hipStream_t stream,
                                   Layout lin_layout = {}, Layout hot_layout = {});

    // Prefill helper (ring mode): pack newly aged-out cold pages from linear scratch into the
    // cold archive and update the compact FP16 hot ring buffer.
    // When sparse_prefix >= 0 and sparse_prefix < pbase (from materialize_sparse_prefill),
    // reads newly aged-out cold pages from the compacted tail slice in d_K_lin/d_V_lin.
    // Runs asynchronously on a per-device side HIP stream when use_async_ingest=true;
    // callers must invoke wait_prefill_ingest(stream) before overwriting shared prefill scratch.
    void ingest_prefill(const __half * d_K_lin, const __half * d_V_lin,
                        __half * d_K_hot, __half * d_V_hot,
                        int pbase, int nt, hipStream_t stream,
                        Layout lin_layout = {}, Layout hot_layout = {},
                        int sparse_prefix = -1);

    // GPU-side stream wait ensuring any pending async ingest_prefill on the current device
    // has finished reading shared prefill scratch and writing per-layer hot/cold KV buffers.
    static void wait_prefill_ingest(hipStream_t stream);

    // Gather n_pos arbitrary token positions (from d_positions, or 0..n_pos-1 if null) into
    // contiguous token-major FP16 buffers d_K_out/d_V_out [n_pos, Hkv, d].
    void gather_kv(const int32_t * d_positions, int n_pos,
                   const __half * d_K_hot, const __half * d_V_hot,
                   __half * d_K_out, __half * d_V_out,
                   int n_kv, hipStream_t stream,
                   bool is_ring = true, Layout hot_layout = {});

    // QSA / block-indexed in-VRAM archive helpers (S = 0, skip_radar = true):
    // 1. Pack n_rows (multiple of 64) from contiguous ring rows [ring_offset .. ring_offset + n_rows)
    //    covering absolute positions [start_pos .. start_pos + n_rows) into KIVI-3 pages [start_pos/64 ..).
    void pack_pages_range(const __half * d_K_ring, const __half * d_V_ring,
                          int start_pos, int n_rows, int ring_offset, hipStream_t stream,
                          Layout layout = {});

    // 2. Unpack n_rows (multiple of 64) covering absolute positions [start_pos .. start_pos + n_rows)
    //    into contiguous d_K_dst/d_V_dst [0 .. n_rows) with forward RoPE (e.g. for rewind).
    void unpack_pages_range(__half * d_K_dst, __half * d_V_dst,
                            int start_pos, int n_rows, hipStream_t stream,
                            Layout layout = {});

    // 3. Unpack d_st[1] missed P-token QSA blocks (d_miss[0..n-1] block IDs -> d_miss[MM..MM+n-1]
    //    cache slots at (Wb + slot) * P) directly into d_K_cache/d_V_cache in VRAM with forward RoPE.
    void unpack_qsa_blocks(__half * d_K_cache, __half * d_V_cache,
                           const int32_t * d_st, const int32_t * d_miss,
                           int MM, int Wb, int P, int max_blocks, hipStream_t stream,
                           Layout layout = {});

    // Fused indexed MQA tile attention directly over FP16 hot ring + Lloyd-Max cold archive.
    // Writes partials in [n_heads, tiles, full_dim + 2] layout (unnormalized weighted V, max, sum)
    // with tile size 32, eliminating the gather_kv -> FP16 scratch round-trip on NoPE indexed MQA.
    bool indexed_mqa_decode(const float * d_q, const int32_t * d_positions,
                            const __half * d_K_hot, const __half * d_V_hot,
                            float * d_partials, int n_heads, int full_dim,
                            int limit, int n_kv, hipStream_t stream,
                            bool is_ring = true, Layout hot_layout = {});

    // Run Fold-KV v4.4 decode for a single token (n_kv keys in K/V). Returns false when n_kv is
    // still within the hot-window / short-context threshold (caller falls back to dense FP16).
    // Optional d_gate ([n_head, head_dim]) applies post-attention sigmoid gating; optional d_sink
    // ([n_head]) adds a learned per-head attention sink logit (value 0); optional d_rel_tbl
    // ([n_head, rel_ext]) adds a relative-position bias indexed by dist = (n_kv - 1) - pos.
    bool decode_attn(
        const float  * d_q,
        const __half * d_K,
        const __half * d_V,
        const float  * d_gate,
        float        * d_out,
        int            n_kv,
        float          attn_scale,
        hipStream_t    stream,
        bool           is_ring   = false,
        Layout         layout    = {},
        const float  * d_sink    = nullptr,
        const float  * d_rel_tbl = nullptr,
        int            rel_ext   = 0
    );

private:
    struct Impl;
    Impl * impl_ = nullptr;
};

// Tier 3 (Opt-In): SlimInfer B=64 Dynamic Block Pruning (arXiv:2508.06447) for single-turn / RAG prefill.
// Scores B=64 token blocks of d_x_in (+ optional d_pend) by L2 activation energy, preserves block 0
// (when pbase == 0) and the final block (containing nt - 1) plus top-scoring blocks up to keep_ratio,
// compacts them chronologically into d_x_out (in-place safe when d_x_in == d_x_out), and returns nt_slim.
int slim_compact_blocks(const float * d_x_in, float * d_x_out, int nt, int E, int pbase,
                        float keep_ratio, hipStream_t stream, const float * d_pend = nullptr,
                        Logger logger = {});

} // namespace kvfold
