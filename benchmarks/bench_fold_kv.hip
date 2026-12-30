// Standalone MI50 Fold-KV v4.4 decode latency & VRAM crossover benchmark.
// Usage: ./bench_fold_kv [n_head] [n_head_kv] [head_dim] [rope_dims] [n_layers]
#include "kvfold/cache.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); \
    return 1; } } while (0)

using namespace kvfold;

int main(int argc, char ** argv) {
    const int n_head    = (argc > 1) ? std::atoi(argv[1]) : 24;
    const int n_head_kv = (argc > 2) ? std::atoi(argv[2]) : 4;
    const int head_dim  = (argc > 3) ? std::atoi(argv[3]) : 256;
    const int rope_dims = (argc > 4) ? std::atoi(argv[4]) : 64;
    const int n_layers  = (argc > 5) ? std::atoi(argv[5]) : 16;

    Config cfg{};
    apply_env_overrides(cfg, "KVFOLD_");

    printf("Fold-KV v4.4 Benchmark (H=%d/%d, d=%d, rope=%d, L=%d, v=%db, h32=%d, spread=%d, ht=%d)\n",
           n_head, n_head_kv, head_dim, rope_dims, n_layers,
           cfg.v2bit ? 2 : 3, cfg.use_h32 ? 1 : 0, cfg.use_spread ? 1 : 0, cfg.ht_tail);
    printf("%-10s %10s %10s %10s %12s\n", "Context", "FP16 MiB", "Fold MiB", "Savings", "Decode ms/L");

    const int ctx_list[] = { 16384, 32768, 65536, 131072, 262144 };
    const float scale = 1.0f / sqrtf((float) head_dim);

    __half * d_K_hot = nullptr, * d_V_hot = nullptr;
    float  * d_q = nullptr, * d_out = nullptr;
    const size_t hot_elems = (size_t) HOT_RING_CAP * n_head_kv * head_dim;
    CK(hipMalloc(&d_K_hot, hot_elems * sizeof(__half)));
    CK(hipMalloc(&d_V_hot, hot_elems * sizeof(__half)));
    CK(hipMalloc(&d_q,     (size_t) n_head * head_dim * sizeof(float)));
    CK(hipMalloc(&d_out,   (size_t) n_head * head_dim * sizeof(float)));
    CK(hipMemset(d_K_hot, 0x3C, hot_elems * sizeof(__half)));
    CK(hipMemset(d_V_hot, 0x3C, hot_elems * sizeof(__half)));
    CK(hipMemset(d_q,     0x3F, (size_t) n_head * head_dim * sizeof(float)));

    hipEvent_t ev0, ev1;
    CK(hipEventCreate(&ev0));
    CK(hipEventCreate(&ev1));

    for (int n_kv : ctx_list) {
        Geometry geom{};
        geom.n_head    = n_head;
        geom.n_head_kv = n_head_kv;
        geom.head_dim  = head_dim;
        geom.max_ctx   = n_kv;
        geom.rope_dims = rope_dims;
        geom.rope_base = 10000000.0f;

        const size_t f16_bytes  = (size_t) n_layers * (size_t) n_kv * (size_t) n_head_kv * 2 * (size_t) head_dim * 2;
        const size_t fold_bytes = estimate_total_bytes(geom, cfg, n_layers);

        FoldKvCache cache;
        if (!cache.init(geom, cfg)) {
            printf("%-10d  (init OOM / unsupported)\n", n_kv);
            continue;
        }
        cache.ingest(d_K_hot, d_V_hot, n_kv, nullptr, /*is_ring=*/true);
        cache.decode_attn(d_q, d_K_hot, d_V_hot, nullptr, d_out, n_kv, scale, nullptr, true);
        CK(hipDeviceSynchronize());

        const int iters = 50;
        CK(hipEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            cache.decode_attn(d_q, d_K_hot, d_V_hot, nullptr, d_out, n_kv, scale, nullptr, true);
        }
        CK(hipEventRecord(ev1));
        CK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        CK(hipEventElapsedTime(&ms, ev0, ev1));

        const double f16_mib  = (double) f16_bytes  / (1024.0 * 1024.0);
        const double fold_mib = (double) fold_bytes / (1024.0 * 1024.0);
        const double savings  = 100.0 * (1.0 - fold_mib / f16_mib);
        printf("%-10d %10.1f %10.1f %9.1f%% %12.3f\n",
               n_kv, f16_mib, fold_mib, savings, ms / iters);
    }

    CK(hipEventDestroy(ev0));
    CK(hipEventDestroy(ev1));
    CK(hipFree(d_K_hot)); CK(hipFree(d_V_hot));
    CK(hipFree(d_q));     CK(hipFree(d_out));
    return 0;
}
