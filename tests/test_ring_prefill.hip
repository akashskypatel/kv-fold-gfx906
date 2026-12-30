// Multi-chunk prefill + hot-ring wraparound (> HOT_RING_CAP=1028) + reset() lifecycle test.
// Verifies that materialize_prefill -> ingest_prefill -> decode_attn(is_ring=true) matches
// linear-mode decode_attn(is_ring=false) across chunk boundaries and ring wraparound.
#include "kvfold/cache.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); \
    return 1; } } while (0)

using namespace kvfold;

static void apply_rope_host(std::vector<float> & v, int pos, int rope_dims, float rope_base) {
    const int half = rope_dims / 2;
    const float ts = powf(rope_base, -2.0f / (float) rope_dims);
    for (int i = 0; i < half; ++i) {
        const float th = (float) pos * powf(ts, (float) i);
        const float cs = cosf(th), sn = sinf(th);
        const float x0 = v[(size_t) i], x1 = v[(size_t) (i + half)];
        v[(size_t) i]          = x0 * cs - x1 * sn;
        v[(size_t) (i + half)] = x0 * sn + x1 * cs;
    }
}

int main() {
    const int n_head    = 16;
    const int n_head_kv = 2;
    const int d         = 128;
    const int rope_dims = 64;
    const float rope_base = 1000000.0f;
    const float scale   = 1.0f / sqrtf((float) d);
    const int total_tok = 2560; // > 2 * HOT_RING_CAP (1028) to exercise wraparound twice
    const int chunk_sz  = 512;  // 5 prefill chunks: 0->512->1024->1536->2048->2560

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<__half> h_K((size_t) total_tok * n_head_kv * d);
    std::vector<__half> h_V((size_t) total_tok * n_head_kv * d);
    std::vector<float>  h_q((size_t) n_head * d);

    const int needle_pos = 700;
    std::vector<float> needle_k((size_t) d), needle_v((size_t) d);
    for (int i = 0; i < d; ++i) {
        needle_k[(size_t) i] = nd(rng) * 3.0f;
        needle_v[(size_t) i] = (i & 1) ? -1.2f : 1.2f;
    }

    std::vector<float> tmp((size_t) d);
    for (int p = 0; p < total_tok; ++p) {
        const bool is_n = (p >= needle_pos && p < needle_pos + 8);
        for (int h = 0; h < n_head_kv; ++h) {
            if (is_n) tmp = needle_k;
            else for (int i = 0; i < d; ++i) tmp[(size_t) i] = nd(rng);
            apply_rope_host(tmp, p, rope_dims, rope_base);
            for (int i = 0; i < d; ++i) {
                const size_t idx = ((size_t) p * n_head_kv + h) * d + i;
                h_K[idx] = __float2half(tmp[(size_t) i]);
                h_V[idx] = __float2half(is_n ? needle_v[(size_t) i] : nd(rng));
            }
        }
    }
    for (int qh = 0; qh < n_head; ++qh) {
        tmp = needle_k;
        apply_rope_host(tmp, total_tok - 1, rope_dims, rope_base);
        for (int i = 0; i < d; ++i) h_q[(size_t) qh * d + i] = tmp[(size_t) i];
    }

    __half * d_K_full = nullptr, * d_V_full = nullptr;
    __half * d_K_lin  = nullptr, * d_V_lin  = nullptr;
    __half * d_K_hot  = nullptr, * d_V_hot  = nullptr;
    float  * d_q = nullptr, * d_out_lin = nullptr, * d_out_ring = nullptr;

    const size_t full_elems = (size_t) total_tok * n_head_kv * d;
    const size_t hot_elems  = (size_t) HOT_RING_CAP * n_head_kv * d;
    CK(hipMalloc(&d_K_full, full_elems * sizeof(__half)));
    CK(hipMalloc(&d_V_full, full_elems * sizeof(__half)));
    CK(hipMalloc(&d_K_lin,  full_elems * sizeof(__half)));
    CK(hipMalloc(&d_V_lin,  full_elems * sizeof(__half)));
    CK(hipMalloc(&d_K_hot,  hot_elems  * sizeof(__half)));
    CK(hipMalloc(&d_V_hot,  hot_elems  * sizeof(__half)));
    CK(hipMalloc(&d_q,      h_q.size() * sizeof(float)));
    CK(hipMalloc(&d_out_lin,  (size_t) n_head * d * sizeof(float)));
    CK(hipMalloc(&d_out_ring, (size_t) n_head * d * sizeof(float)));

    CK(hipMemcpy(d_K_full, h_K.data(), full_elems * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_V_full, h_V.data(), full_elems * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));

    Geometry geom{};
    geom.n_head    = n_head;
    geom.n_head_kv = n_head_kv;
    geom.head_dim  = d;
    geom.max_ctx   = total_tok + 256;
    geom.rope_dims = rope_dims;
    geom.rope_base = rope_base;

    // 1. Reference linear-mode FoldKvCache
    FoldKvCache lin_cache;
    if (!lin_cache.init(geom)) { fprintf(stderr, "FAIL lin init\n"); return 1; }
    lin_cache.ingest(d_K_full, d_V_full, total_tok, nullptr, /*is_ring=*/false);
    if (!lin_cache.decode_attn(d_q, d_K_full, d_V_full, nullptr, d_out_lin, total_tok, scale, nullptr, false)) {
        fprintf(stderr, "FAIL lin decode_attn\n"); return 1;
    }

    // 2. Ring-mode multi-chunk prefill (materialize_prefill -> copy new chunk -> ingest_prefill)
    FoldKvCache ring_cache;
    if (!ring_cache.init(geom)) { fprintf(stderr, "FAIL ring init\n"); return 1; }

    for (int pbase = 0; pbase < total_tok; pbase += chunk_sz) {
        const int nt = std::min(chunk_sz, total_tok - pbase);
        FoldKvCache::wait_prefill_ingest(nullptr);
        // Zero linear scratch before each chunk to prove materialize_prefill reconstructs prefix
        CK(hipMemset(d_K_lin, 0, full_elems * sizeof(__half)));
        CK(hipMemset(d_V_lin, 0, full_elems * sizeof(__half)));
        if (pbase > 0) {
            ring_cache.materialize_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, pbase, nullptr);
        }
        const size_t off = (size_t) pbase * n_head_kv * d;
        const size_t cnt = (size_t) nt * n_head_kv * d;
        CK(hipMemcpy(d_K_lin + off, d_K_full + off, cnt * sizeof(__half), hipMemcpyDeviceToDevice));
        CK(hipMemcpy(d_V_lin + off, d_V_full + off, cnt * sizeof(__half), hipMemcpyDeviceToDevice));
        ring_cache.ingest_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, pbase, nt, nullptr);
    }

    if (!ring_cache.decode_attn(d_q, d_K_hot, d_V_hot, nullptr, d_out_ring, total_tok, scale, nullptr, /*is_ring=*/true)) {
        fprintf(stderr, "FAIL ring decode_attn\n"); return 1;
    }
    CK(hipDeviceSynchronize());

    // 2b. Ring-mode block-sparse prefill + async side-stream ingest (pf_k = 8 triggers compaction)
    Config sp_cfg{};
    sp_cfg.use_sparse_pf    = true;
    sp_cfg.pf_k             = 8;
    sp_cfg.use_async_ingest = true;
    FoldKvCache sparse_cache;
    if (!sparse_cache.init(geom, sp_cfg)) { fprintf(stderr, "FAIL sparse init\n"); return 1; }

    float * d_q_chunk = nullptr;
    float * d_out_sparse = nullptr;
    CK(hipMalloc(&d_q_chunk, (size_t) chunk_sz * n_head * d * sizeof(float)));
    CK(hipMalloc(&d_out_sparse, (size_t) n_head * d * sizeof(float)));
    std::vector<float> h_q_chunk((size_t) chunk_sz * n_head * d);
    for (int t = 0; t < chunk_sz; ++t) {
        std::copy(h_q.begin(), h_q.end(), h_q_chunk.begin() + (size_t) t * n_head * d);
    }
    CK(hipMemcpy(d_q_chunk, h_q_chunk.data(), h_q_chunk.size() * sizeof(float), hipMemcpyHostToDevice));

    int sparse_hits = 0;
    for (int pbase = 0; pbase < total_tok; pbase += chunk_sz) {
        const int nt = std::min(chunk_sz, total_tok - pbase);
        FoldKvCache::wait_prefill_ingest(nullptr);
        CK(hipMemset(d_K_lin, 0, full_elems * sizeof(__half)));
        CK(hipMemset(d_V_lin, 0, full_elems * sizeof(__half)));
        const size_t off = (size_t) pbase * n_head_kv * d;
        const size_t cnt = (size_t) nt * n_head_kv * d;
        CK(hipMemcpy(d_K_lin + off, d_K_full + off, cnt * sizeof(__half), hipMemcpyDeviceToDevice));
        CK(hipMemcpy(d_V_lin + off, d_V_full + off, cnt * sizeof(__half), hipMemcpyDeviceToDevice));
        int pf_pbase = pbase;
        if (pbase > 0) {
            pf_pbase = sparse_cache.materialize_sparse_prefill(
                d_q_chunk, false, d_K_lin, d_V_lin, d_K_hot, d_V_hot,
                pbase, nt, scale, nullptr);
            if (pf_pbase < pbase) ++sparse_hits;
        }
        sparse_cache.ingest_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, pbase, nt, nullptr,
                                    {}, {}, (pf_pbase < pbase) ? pf_pbase : -1);
    }
    if (sparse_hits == 0) {
        fprintf(stderr, "FAIL block-sparse prefill never triggered compaction\n");
        return 1;
    }
    if (!sparse_cache.decode_attn(d_q, d_K_hot, d_V_hot, nullptr, d_out_sparse, total_tok, scale, nullptr, /*is_ring=*/true)) {
        fprintf(stderr, "FAIL sparse decode_attn\n"); return 1;
    }
    CK(hipDeviceSynchronize());

    std::vector<float> o_lin((size_t) n_head * d), o_ring((size_t) n_head * d), o_sparse((size_t) n_head * d);
    CK(hipMemcpy(o_lin.data(),    d_out_lin,    o_lin.size()    * sizeof(float), hipMemcpyDeviceToHost));
    CK(hipMemcpy(o_ring.data(),   d_out_ring,   o_ring.size()   * sizeof(float), hipMemcpyDeviceToHost));
    CK(hipMemcpy(o_sparse.data(), d_out_sparse, o_sparse.size() * sizeof(float), hipMemcpyDeviceToHost));

    double err2 = 0.0, sp_err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < o_lin.size(); ++i) {
        const double diff    = (double) o_ring[i]   - (double) o_lin[i];
        const double sp_diff = (double) o_sparse[i] - (double) o_lin[i];
        err2    += diff * diff;
        sp_err2 += sp_diff * sp_diff;
        ref2    += (double) o_lin[i] * o_lin[i];
    }
    const double rel_l2    = sqrt(err2    / std::max(ref2, 1e-12));
    const double sp_rel_l2 = sqrt(sp_err2 / std::max(ref2, 1e-12));

    // 3. Test reset() and re-ingest
    const int chunks_before = ring_cache.packed_chunks();
    ring_cache.reset();
    if (ring_cache.packed_chunks() != 0) {
        fprintf(stderr, "FAIL reset(): packed_chunks=%d\n", ring_cache.packed_chunks());
        return 1;
    }
    ring_cache.ingest(d_K_full, d_V_full, total_tok, nullptr, false);
    if (ring_cache.packed_chunks() != chunks_before) {
        fprintf(stderr, "FAIL re-ingest after reset(): %d != %d\n",
                ring_cache.packed_chunks(), chunks_before);
        return 1;
    }

    // 4. Test QSA in-VRAM archive helpers (pack_pages_range, unpack_pages_range, unpack_qsa_blocks)
    {
        Config qsa_cfg{};
        qsa_cfg.sink_tokens = 0;
        qsa_cfg.skip_radar  = true;
        FoldKvCache qsa_cache;
        if (!qsa_cache.init(geom, qsa_cfg)) { fprintf(stderr, "FAIL qsa init\n"); return 1; }
        qsa_cache.pack_pages_range(d_K_full, d_V_full, 0, 512, 0, nullptr);
        if (qsa_cache.packed_chunks() != 8) {
            fprintf(stderr, "FAIL pack_pages_range: packed_chunks=%d\n", qsa_cache.packed_chunks());
            return 1;
        }
        // Unpack 2 missed P=32 blocks (block IDs 2 and 7 -> slots 0 and 1 at Wb=4)
        const int MM = 4, Wb = 4, P = 32;
        int32_t h_st[2] = {0, 2};
        int32_t h_miss[8] = {2, 7, 0, 0,  0, 1, 0, 0};
        int32_t * d_st = nullptr, * d_miss = nullptr;
        CK(hipMalloc(&d_st, sizeof(h_st)));
        CK(hipMalloc(&d_miss, sizeof(h_miss)));
        CK(hipMemcpy(d_st, h_st, sizeof(h_st), hipMemcpyHostToDevice));
        CK(hipMemcpy(d_miss, h_miss, sizeof(h_miss), hipMemcpyHostToDevice));
        CK(hipMemset(d_K_lin, 0, full_elems * sizeof(__half)));
        CK(hipMemset(d_V_lin, 0, full_elems * sizeof(__half)));
        qsa_cache.unpack_qsa_blocks(d_K_lin, d_V_lin, d_st, d_miss, MM, Wb, P, MM, nullptr);
        CK(hipDeviceSynchronize());
        std::vector<__half> h_qsa_k((size_t) P * n_head_kv * d);
        CK(hipMemcpy(h_qsa_k.data(), d_K_lin + (size_t) (Wb * P) * n_head_kv * d,
                     h_qsa_k.size() * sizeof(__half), hipMemcpyDeviceToHost));
        double qsa_err2 = 0.0, qsa_ref2 = 0.0;
        for (int r = 0; r < P; ++r) {
            for (int i = 0; i < n_head_kv * d; ++i) {
                const double ref = __half2float(h_K[(size_t) (2 * P + r) * n_head_kv * d + i]);
                const double got = __half2float(h_qsa_k[(size_t) r * n_head_kv * d + i]);
                qsa_err2 += (got - ref) * (got - ref);
                qsa_ref2 += ref * ref;
            }
        }
        const double qsa_rel = sqrt(qsa_err2 / std::max(qsa_ref2, 1e-12));
        if (qsa_rel > 0.25) {
            fprintf(stderr, "FAIL unpack_qsa_blocks: rel_l2=%.5f\n", qsa_rel);
            return 1;
        }
        // Rewind via unpack_pages_range (rows [256..512) -> packed_chunks drops to 4)
        qsa_cache.unpack_pages_range(d_K_lin, d_V_lin, 256, 256, nullptr);
        if (qsa_cache.packed_chunks() != 4) {
            fprintf(stderr, "FAIL unpack_pages_range rewind: packed_chunks=%d\n", qsa_cache.packed_chunks());
            return 1;
        }
        CK(hipFree(d_st));
        CK(hipFree(d_miss));
    }

    // 5. Test Tier-3 SlimInfer B=64 block compaction (in-place + d_pend residual + edge pinning)
    {
        const int slim_nt = 512; // 8 blocks of 64
        const int slim_E  = 128;
        std::vector<float> h_x((size_t) slim_nt * slim_E, 0.1f);
        // Boost blocks 2 and 5 so they are deterministically selected alongside pinned blocks 0 and 7
        for (int b : {2, 5}) {
            for (int t = b * SLIM_BLOCK; t < (b + 1) * SLIM_BLOCK; ++t) {
                for (int j = 0; j < slim_E; ++j) h_x[(size_t) t * slim_E + j] = (float) (b + 1) * 2.0f;
            }
        }
        // Tag block 0 and block 7 with distinct markers
        for (int j = 0; j < slim_E; ++j) {
            h_x[j] = 1.25f;
            h_x[(size_t) (slim_nt - 1) * slim_E + j] = 3.75f;
        }
        float * d_x = nullptr;
        CK(hipMalloc(&d_x, h_x.size() * sizeof(float)));
        CK(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
        const int nt_slim = slim_compact_blocks(d_x, d_x, slim_nt, slim_E, /*pbase=*/0, 0.50f, nullptr);
        CK(hipDeviceSynchronize());
        if (nt_slim != 256) {
            fprintf(stderr, "FAIL slim_compact_blocks: expected nt_slim=256, got %d\n", nt_slim);
            return 1;
        }
        std::vector<float> h_out((size_t) nt_slim * slim_E);
        CK(hipMemcpy(h_out.data(), d_x, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));
        // Expected chronological blocks: [0, 2, 5, 7]
        if (fabsf(h_out[0] - 1.25f) > 1e-4f ||
            fabsf(h_out[(size_t) SLIM_BLOCK * slim_E] - 6.0f) > 1e-4f ||
            fabsf(h_out[(size_t) (2 * SLIM_BLOCK) * slim_E] - 12.0f) > 1e-4f ||
            fabsf(h_out[(size_t) (nt_slim - 1) * slim_E] - 3.75f) > 1e-4f) {
            fprintf(stderr, "FAIL slim_compact_blocks block order/values mismatch\n");
            return 1;
        }
        CK(hipFree(d_x));
    }

    CK(hipFree(d_K_full)); CK(hipFree(d_V_full));
    CK(hipFree(d_K_lin));  CK(hipFree(d_V_lin));
    CK(hipFree(d_K_hot));  CK(hipFree(d_V_hot));
    CK(hipFree(d_q));      CK(hipFree(d_q_chunk));
    CK(hipFree(d_out_lin)); CK(hipFree(d_out_ring)); CK(hipFree(d_out_sparse));

    // Ring vs linear uses identical hot tail and cold pages (minor calibration mu difference
    // because first chunk calibrates on fewer pages than full-sequence ingest).
    if (rel_l2 > 0.05 || sp_rel_l2 > 0.05) {
        fprintf(stderr, "FAIL ring vs linear prefill: rel_l2=%.5f, sp_rel_l2=%.5f\n", rel_l2, sp_rel_l2);
        return 1;
    }
    printf("PASS ring prefill wraparound, sparse compaction (%d hits) & reset (chunks=%d, rel_l2=%.5f, sp_rel_l2=%.5f)\n",
           sparse_hits, chunks_before, rel_l2, sp_rel_l2);
    return 0;
}
