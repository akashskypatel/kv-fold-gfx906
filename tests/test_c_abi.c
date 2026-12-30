/* Pure C11 compile, link, and runtime lifecycle smoke test for kvfold_c.h */
#include "kvfold/kvfold_c.h"
#include <stdio.h>

static int g_log_calls = 0;

static void test_logger(const char * msg, void * ctx) {
    (void) ctx;
    if (msg && msg[0] != '\0') {
        g_log_calls++;
    }
}

int main(void) {
    kvfold_geometry_t geom = {0};
    geom.n_head    = 24;
    geom.n_head_kv = 4;
    geom.head_dim  = 256;
    geom.max_ctx   = 4096;
    geom.rope_dims = 64;
    geom.rope_base = 10000000.0f;

    kvfold_config_t cfg = kvfold_default_config();
    if (cfg.k_min != 8 || cfg.k_max != 16 || cfg.use_h32 != 1 || cfg.use_spread != 1 ||
        cfg.use_sparse_pf != 1 || cfg.pf_k != 48 || cfg.use_async_ingest != 1 ||
        cfg.cold_k_gain < 1.01f || cfg.cold_k_gain > 1.02f ||
        cfg.s15_k != 24 || cfg.s15_pair_blend < 0.49f || cfg.s15_pair_blend > 0.51f ||
        cfg.use_slim_pf != 0 || cfg.slim_keep_ratio < 0.49f || cfg.slim_keep_ratio > 0.51f ||
        cfg.slim_start_layer != -1) {
        fprintf(stderr, "FAIL: unexpected kvfold_default_config values\n");
        return 1;
    }

    size_t est = kvfold_estimate_total_bytes(&geom, &cfg, 16);
    if (est == 0) {
        fprintf(stderr, "FAIL: kvfold_estimate_total_bytes returned 0\n");
        return 1;
    }

    kvfold_handle_t h = kvfold_create();
    if (!h) {
        fprintf(stderr, "FAIL: kvfold_create returned NULL\n");
        return 1;
    }

    if (!kvfold_init(h, &geom, &cfg, NULL, test_logger, NULL)) {
        fprintf(stderr, "FAIL: kvfold_init failed\n");
        kvfold_destroy(h);
        return 1;
    }

    size_t alloc_b = kvfold_bytes(h);
    if (alloc_b == 0 || kvfold_packed_chunks(h) != 0) {
        fprintf(stderr, "FAIL: unexpected initial state (bytes=%zu, chunks=%d)\n",
                alloc_b, kvfold_packed_chunks(h));
        kvfold_destroy(h);
        return 1;
    }

    kvfold_wait_prefill_ingest(NULL);
    kvfold_reset(h);
    kvfold_destroy(h);
    printf("PASS C11 ABI smoke test (layer_bytes=%zu, est_16L=%zu)\n", alloc_b, est);
    return 0;
}
