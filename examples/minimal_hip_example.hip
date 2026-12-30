// Minimal end-to-end single-layer HIP example using kv-fold-gfx906.
#include "kvfold/cache.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>

static void on_log(const char * msg, void *) { std::fprintf(stderr, "%s\n", msg); }

int main() {
    kvfold::Geometry geom{};
    geom.n_head    = 24;
    geom.n_head_kv = 4;
    geom.head_dim  = 256;
    geom.max_ctx   = 4096;
    geom.rope_dims = 64;
    geom.rope_base = 10000000.0f;

    kvfold::Config cfg{};
    kvfold::apply_env_overrides(cfg, "KVFOLD_");

    kvfold::FoldKvCache cache;
    if (!cache.init(geom, cfg, kvfold::Allocator{}, kvfold::Logger{on_log, nullptr})) {
        std::fprintf(stderr, "kvfold::FoldKvCache::init failed\n");
        return 1;
    }

    const int n_kv = 2048;
    const size_t kv_elems = (size_t) n_kv * geom.n_head_kv * geom.head_dim;
    const size_t q_elems  = (size_t) geom.n_head * geom.head_dim;

    __half * d_K = nullptr, * d_V = nullptr;
    float  * d_q = nullptr, * d_out = nullptr;
    (void) hipMalloc(&d_K,   kv_elems * sizeof(__half));
    (void) hipMalloc(&d_V,   kv_elems * sizeof(__half));
    (void) hipMalloc(&d_q,   q_elems  * sizeof(float));
    (void) hipMalloc(&d_out, q_elems  * sizeof(float));
    (void) hipMemset(d_K, 0x3C, kv_elems * sizeof(__half));
    (void) hipMemset(d_V, 0x3C, kv_elems * sizeof(__half));
    (void) hipMemset(d_q, 0x3F, q_elems  * sizeof(float));

    cache.ingest(d_K, d_V, n_kv, /*stream=*/nullptr, /*is_ring=*/false);
    const float scale = 1.0f / std::sqrt((float) geom.head_dim);
    const bool ok = cache.decode_attn(d_q, d_K, d_V, nullptr, d_out, n_kv, scale, nullptr);
    (void) hipDeviceSynchronize();

    std::printf("decode_attn=%s, packed_chunks=%d, archive_bytes=%.2f MiB\n",
                ok ? "true" : "false", cache.packed_chunks(),
                (double) cache.bytes() / (1024.0 * 1024.0));

    (void) hipFree(d_K);
    (void) hipFree(d_V);
    (void) hipFree(d_q);
    (void) hipFree(d_out);
    return ok ? 0 : 1;
}
