// Fused indexed_mqa_decode vs gather_kv + reference MQA attention test.
// Exercises NoPE skip_radar=true with both hot-ring and cold-archive positions,
// testing both v2bit={false, true} and use_h32={true, false}.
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

static int run_mqa_case(const char * name, bool v2bit, bool use_h32) {
    const int n_heads   = 16;
    const int n_head_kv = 2;
    const int sub_d     = 128;
    const int full_dim  = n_head_kv * sub_d; // 256
    const int n_kv      = 2048;
    const int limit     = 128;               // 4 tiles of 32 positions
    const int tiles     = (limit + 31) / 32;
    const float scale   = 1.0f / sqrtf((float) full_dim);

    std::mt19937 rng(777 + (v2bit ? 1 : 0) + (use_h32 ? 2 : 0));
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<__half> h_K((size_t) n_kv * full_dim);
    std::vector<__half> h_V((size_t) n_kv * full_dim);
    std::vector<float>  h_q((size_t) n_heads * full_dim);
    for (size_t i = 0; i < h_K.size(); ++i) {
        h_K[i] = __float2half(nd(rng));
        h_V[i] = __float2half(nd(rng));
    }
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = nd(rng);

    // Mix sink [0..3], cold [100..1500], and hot tail [1900..2047] positions
    std::vector<int32_t> h_pos((size_t) limit);
    for (int i = 0; i < limit; ++i) {
        if (i < 4)        h_pos[(size_t) i] = i;
        else if (i < 96)  h_pos[(size_t) i] = 64 + (i - 4) * 15;
        else              h_pos[(size_t) i] = n_kv - (limit - i);
    }

    __half  * d_K_lin = nullptr, * d_V_lin = nullptr;
    __half  * d_K_hot = nullptr, * d_V_hot = nullptr;
    __half  * d_K_gth = nullptr, * d_V_gth = nullptr;
    int32_t * d_pos   = nullptr;
    float   * d_q     = nullptr, * d_parts = nullptr;

    const size_t hot_elems = (size_t) HOT_RING_CAP * full_dim;
    const size_t gth_elems = (size_t) limit * full_dim;
    const size_t part_elems = (size_t) n_heads * tiles * (full_dim + 2);

    CK(hipMalloc(&d_K_lin, h_K.size() * sizeof(__half)));
    CK(hipMalloc(&d_V_lin, h_V.size() * sizeof(__half)));
    CK(hipMalloc(&d_K_hot, hot_elems  * sizeof(__half)));
    CK(hipMalloc(&d_V_hot, hot_elems  * sizeof(__half)));
    CK(hipMalloc(&d_K_gth, gth_elems  * sizeof(__half)));
    CK(hipMalloc(&d_V_gth, gth_elems  * sizeof(__half)));
    CK(hipMalloc(&d_pos,   h_pos.size() * sizeof(int32_t)));
    CK(hipMalloc(&d_q,     h_q.size()   * sizeof(float)));
    CK(hipMalloc(&d_parts, part_elems   * sizeof(float)));

    CK(hipMemcpy(d_K_lin, h_K.data(), h_K.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_V_lin, h_V.data(), h_V.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_pos,   h_pos.data(), h_pos.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_q,     h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));

    Geometry geom{};
    geom.n_head    = n_heads;
    geom.n_head_kv = n_head_kv;
    geom.head_dim  = sub_d;
    geom.max_ctx   = n_kv + 256;
    geom.rope_dims = 0;

    Config cfg{};
    cfg.skip_radar = true;
    cfg.v2bit      = v2bit;
    cfg.use_h32    = use_h32;

    FoldKvCache cache;
    if (!cache.init(geom, cfg)) { fprintf(stderr, "FAIL [%s] init\n", name); return 1; }
    cache.ingest_prefill(d_K_lin, d_V_lin, d_K_hot, d_V_hot, 0, n_kv, nullptr);

    // Path A: gather_kv -> host FP16 MQA reference
    cache.gather_kv(d_pos, limit, d_K_hot, d_V_hot, d_K_gth, d_V_gth, n_kv, nullptr, /*is_ring=*/true);

    // Path B: fused indexed_mqa_decode -> reduce partials on host
    if (!cache.indexed_mqa_decode(d_q, d_pos, d_K_hot, d_V_hot, d_parts,
                                  n_heads, full_dim, limit, n_kv, nullptr, /*is_ring=*/true)) {
        fprintf(stderr, "FAIL [%s] indexed_mqa_decode returned false\n", name);
        return 1;
    }
    CK(hipDeviceSynchronize());

    std::vector<__half> h_Kg(gth_elems), h_Vg(gth_elems);
    std::vector<float>  h_parts(part_elems);
    CK(hipMemcpy(h_Kg.data(),    d_K_gth, gth_elems  * sizeof(__half), hipMemcpyDeviceToHost));
    CK(hipMemcpy(h_Vg.data(),    d_V_gth, gth_elems  * sizeof(__half), hipMemcpyDeviceToHost));
    CK(hipMemcpy(h_parts.data(), d_parts, part_elems * sizeof(float),  hipMemcpyDeviceToHost));

    CK(hipFree(d_K_lin)); CK(hipFree(d_V_lin));
    CK(hipFree(d_K_hot)); CK(hipFree(d_V_hot));
    CK(hipFree(d_K_gth)); CK(hipFree(d_V_gth));
    CK(hipFree(d_pos));   CK(hipFree(d_q)); CK(hipFree(d_parts));

    double max_rel = 0.0;
    for (int h = 0; h < n_heads; ++h) {
        // Reference from gathered FP16
        std::vector<float> ref((size_t) full_dim, 0.0f);
        float mx = -INFINITY;
        std::vector<float> sc((size_t) limit);
        for (int i = 0; i < limit; ++i) {
            float dot = 0.0f;
            for (int j = 0; j < full_dim; ++j) {
                dot += h_q[(size_t) h * full_dim + j] * __half2float(h_Kg[(size_t) i * full_dim + j]);
            }
            sc[(size_t) i] = dot * scale;
            mx = std::max(mx, sc[(size_t) i]);
        }
        float sm = 0.0f;
        for (int i = 0; i < limit; ++i) { sc[(size_t) i] = expf(sc[(size_t) i] - mx); sm += sc[(size_t) i]; }
        for (int i = 0; i < limit; ++i) {
            const float w = sc[(size_t) i] / sm;
            for (int j = 0; j < full_dim; ++j) ref[(size_t) j] += w * __half2float(h_Vg[(size_t) i * full_dim + j]);
        }

        // Reduce fused tile partials
        float pm = -INFINITY;
        for (int t = 0; t < tiles; ++t) {
            const float * p = h_parts.data() + ((size_t) h * tiles + t) * (full_dim + 2);
            pm = std::max(pm, p[full_dim]);
        }
        std::vector<float> fused((size_t) full_dim, 0.0f);
        float pl = 0.0f;
        for (int t = 0; t < tiles; ++t) {
            const float * p = h_parts.data() + ((size_t) h * tiles + t) * (full_dim + 2);
            const float w = expf(p[full_dim] - pm);
            pl += w * p[full_dim + 1];
            for (int j = 0; j < full_dim; ++j) fused[(size_t) j] += w * p[j];
        }
        for (int j = 0; j < full_dim; ++j) fused[(size_t) j] /= pl;

        double e2 = 0.0, r2 = 0.0;
        for (int j = 0; j < full_dim; ++j) {
            const double df = (double) fused[(size_t) j] - (double) ref[(size_t) j];
            e2 += df * df;
            r2 += (double) ref[(size_t) j] * ref[(size_t) j];
        }
        max_rel = std::max(max_rel, sqrt(e2 / std::max(r2, 1e-12)));
    }

    const bool pass = max_rel < 2e-3;
    printf("%s [%s] fused indexed_mqa vs gather_kv max_rel_l2=%.5f\n",
           pass ? "PASS" : "FAIL", name, max_rel);
    return pass ? 0 : 1;
}

int main() {
    if (run_mqa_case("k3_v3_h32",   false, true)  != 0) return 1;
    if (run_mqa_case("k3_v2_h32",   true,  true)  != 0) return 1;
    if (run_mqa_case("k3_v3_noh32", false, false) != 0) return 1;
    return 0;
}
