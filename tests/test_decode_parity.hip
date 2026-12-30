// Multi-geometry & feature-flag GPU parity test for Fold-KV v4.4.
// Sweeps d={64,128,256}, G={1,6,8,16}, rope_dims={0,64,128}, v2bit, use_h32,
// use_spread, use_residual, ht_tail, d_sink, d_gate, custom_inv_freq, Allocator, and Logger.
#include "kvfold/cache.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); \
    return 1; } } while (0)

using namespace kvfold;

struct TrackingAlloc {
    int allocs = 0;
    int frees  = 0;
    size_t bytes = 0;
};

static void * track_alloc(size_t nbytes, void * ctx) {
    auto * t = static_cast<TrackingAlloc *>(ctx);
    void * p = nullptr;
    if (hipMalloc(&p, nbytes) != hipSuccess) return nullptr;
    t->allocs++;
    t->bytes += nbytes;
    return p;
}

static void track_free(void * ptr, void * ctx) {
    auto * t = static_cast<TrackingAlloc *>(ctx);
    if (ptr) {
        (void) hipFree(ptr);
        t->frees++;
    }
}

static void count_log(const char * msg, void * ctx) {
    if (msg && *msg && ctx) {
        (*static_cast<int *>(ctx))++;
    }
}

static void apply_rope_host(std::vector<float> & v, int pos, int rope_dims,
                            const std::vector<float> & inv_freq) {
    const int half = rope_dims / 2;
    for (int i = 0; i < half; ++i) {
        const float th = (float) pos * inv_freq[(size_t) i];
        const float cs = cosf(th), sn = sinf(th);
        const float x0 = v[(size_t) i], x1 = v[(size_t) (i + half)];
        v[(size_t) i]        = x0 * cs - x1 * sn;
        v[(size_t) (i + half)] = x0 * sn + x1 * cs;
    }
}

struct CaseSpec {
    const char * name;
    int   n_head;
    int   n_head_kv;
    int   d;
    int   rope_dims;
    float rope_base;
    int   n_kv;
    bool  v2bit;
    bool  use_h32;
    bool  use_spread;
    bool  use_residual;
    int   ht_tail;
    bool  use_sink;
    bool  use_gate;
    bool  use_custom_freq;
    double max_rel_l2;
};

static int run_case(const CaseSpec & sc) {
    const int d         = sc.d;
    const int n_head    = sc.n_head;
    const int n_head_kv = sc.n_head_kv;
    const int G         = n_head / n_head_kv;
    const int n_kv      = sc.n_kv;
    const float scale   = 1.0f / sqrtf((float) d);

    std::vector<float> inv_freq((size_t) std::max(1, sc.rope_dims / 2), 0.0f);
    if (sc.rope_dims > 0) {
        const float ts = powf(sc.rope_base, -2.0f / (float) sc.rope_dims);
        for (int i = 0; i < sc.rope_dims / 2; ++i) {
            float f = powf(ts, (float) i);
            if (sc.use_custom_freq) f *= 0.85f; // simulate YaRN/LongRoPE scaling
            inv_freq[(size_t) i] = f;
        }
    }

    std::mt19937 rng(1234 + d + G * 7);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<__half> h_K((size_t) n_kv * n_head_kv * d);
    std::vector<__half> h_V((size_t) n_kv * n_head_kv * d);
    std::vector<float>  h_q((size_t) n_head * d);
    std::vector<float>  h_gate((size_t) n_head * d, 0.0f);
    std::vector<float>  h_sink((size_t) n_head, 0.0f);

    // Plant a strong synthetic needle at position n_kv / 3 (deep inside cold pages).
    // Concentrate needle_k_pre energy on RoPE-invariant / low-frequency dims so dense
    // attention places >99% mass on the needle across all RoPE geometries (d=64..256),
    // and use a random Gaussian needle_v (with per-token variation across the 8 needle
    // tokens) rather than an alternating +/-1.5 Walsh-Hadamard basis vector (which H32
    // would collapse into a 1-hot Dirac spike under Lloyd-Max quantization).
    const int needle_pos = n_kv / 3;
    const int half_rope  = sc.rope_dims / 2;
    const float delta_pos = (float) ((n_kv - 1) - needle_pos);
    std::vector<float> needle_k_pre((size_t) d, 0.0f), needle_v((size_t) d);
    double k_norm2 = 0.0;
    for (int i = 0; i < d; ++i) {
        const bool is_ir = (i >= sc.rope_dims) ||
                           (delta_pos * inv_freq[(size_t) (i < half_rope ? i : (i - half_rope))] < 0.8f);
        const float kv = is_ir ? (nd(rng) * 3.0f) : (nd(rng) * 0.25f);
        needle_k_pre[(size_t) i] = kv;
        if (is_ir) k_norm2 += (double) kv * (double) kv;
        needle_v[(size_t) i] = nd(rng) * 3.0f;
    }
    const double target_k_norm = sqrt(16.0 * sqrt((double) d));
    const float  k_scale = (k_norm2 > 1e-6) ? (float) (target_k_norm / sqrt(k_norm2)) : 1.0f;
    for (int i = 0; i < d; ++i) needle_k_pre[(size_t) i] *= k_scale;

    std::vector<float> tmp((size_t) d);
    for (int p = 0; p < n_kv; ++p) {
        const bool is_needle = (p >= needle_pos && p < needle_pos + 8);
        for (int h = 0; h < n_head_kv; ++h) {
            if (is_needle) {
                tmp = needle_k_pre;
            } else {
                for (int i = 0; i < d; ++i) tmp[(size_t) i] = nd(rng);
            }
            if (sc.rope_dims > 0) apply_rope_host(tmp, p, sc.rope_dims, inv_freq);
            for (int i = 0; i < d; ++i) {
                const size_t idx = ((size_t) p * n_head_kv + h) * d + i;
                h_K[idx] = __float2half(tmp[(size_t) i]);
                h_V[idx] = __float2half(is_needle ? (needle_v[(size_t) i] + nd(rng) * 1.5f) : nd(rng));
            }
        }
    }

    for (int qh = 0; qh < n_head; ++qh) {
        tmp = needle_k_pre;
        if (sc.rope_dims > 0) apply_rope_host(tmp, n_kv - 1, sc.rope_dims, inv_freq);
        for (int i = 0; i < d; ++i) {
            h_q[(size_t) qh * d + i]    = tmp[(size_t) i];
            h_gate[(size_t) qh * d + i] = 0.5f * sinf(0.1f * (float) (qh + i));
        }
        h_sink[(size_t) qh] = 1.25f;
    }

    // Host dense FP16 reference for head 0
    std::vector<float> ref((size_t) d, 0.0f);
    {
        float mx = sc.use_sink ? h_sink[0] : -INFINITY;
        std::vector<float> scores((size_t) n_kv);
        for (int p = 0; p < n_kv; ++p) {
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) {
                dot += h_q[(size_t) i] * __half2float(h_K[((size_t) p * n_head_kv) * d + i]);
            }
            scores[(size_t) p] = dot * scale;
            mx = std::max(mx, scores[(size_t) p]);
        }
        float sm = sc.use_sink ? expf(h_sink[0] - mx) : 0.0f;
        for (int p = 0; p < n_kv; ++p) {
            scores[(size_t) p] = expf(scores[(size_t) p] - mx);
            sm += scores[(size_t) p];
        }
        for (int p = 0; p < n_kv; ++p) {
            const float w = scores[(size_t) p] / sm;
            for (int i = 0; i < d; ++i) {
                ref[(size_t) i] += w * __half2float(h_V[((size_t) p * n_head_kv) * d + i]);
            }
        }
        if (sc.use_gate) {
            for (int i = 0; i < d; ++i) {
                ref[(size_t) i] *= 1.0f / (1.0f + expf(-h_gate[(size_t) i]));
            }
        }
    }

    __half * d_K = nullptr, * d_V = nullptr;
    float  * d_q = nullptr, * d_out = nullptr, * d_gate = nullptr, * d_sink = nullptr;
    CK(hipMalloc(&d_K, h_K.size() * sizeof(__half)));
    CK(hipMalloc(&d_V, h_V.size() * sizeof(__half)));
    CK(hipMalloc(&d_q, h_q.size() * sizeof(float)));
    CK(hipMalloc(&d_out, (size_t) n_head * d * sizeof(float)));
    CK(hipMemcpy(d_K, h_K.data(), h_K.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_V, h_V.data(), h_V.size() * sizeof(__half), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    if (sc.use_gate) {
        CK(hipMalloc(&d_gate, h_gate.size() * sizeof(float)));
        CK(hipMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float), hipMemcpyHostToDevice));
    }
    if (sc.use_sink) {
        CK(hipMalloc(&d_sink, h_sink.size() * sizeof(float)));
        CK(hipMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    TrackingAlloc talloc{};
    int log_calls = 0;
    {
        Geometry geom{};
        geom.n_head          = n_head;
        geom.n_head_kv       = n_head_kv;
        geom.head_dim        = d;
        geom.max_ctx         = n_kv + 256;
        geom.rope_dims       = sc.rope_dims;
        geom.rope_base       = sc.rope_base;
        geom.custom_inv_freq = sc.use_custom_freq ? inv_freq.data() : nullptr;

        Config cfg{};
        cfg.v2bit        = sc.v2bit;
        cfg.use_h32      = sc.use_h32;
        cfg.use_spread   = sc.use_spread;
        cfg.use_residual = sc.use_residual;
        cfg.ht_tail      = sc.ht_tail;

        Allocator alloc{track_alloc, track_free, &talloc};
        Logger    logger{count_log, &log_calls};

        FoldKvCache cache;
        if (!cache.init(geom, cfg, alloc, logger)) {
            fprintf(stderr, "FAIL [%s]: FoldKvCache::init failed\n", sc.name);
            return 1;
        }
        cache.ingest(d_K, d_V, n_kv, nullptr);
        if (!cache.decode_attn(d_q, d_K, d_V, d_gate, d_out, n_kv, scale, nullptr,
                               /*is_ring=*/false, Layout{}, d_sink)) {
            fprintf(stderr, "FAIL [%s]: decode_attn returned false\n", sc.name);
            return 1;
        }
        CK(hipDeviceSynchronize());
    }

    if (talloc.allocs <= 0 || talloc.allocs != talloc.frees) {
        fprintf(stderr, "FAIL [%s]: allocator leak allocs=%d frees=%d\n",
                sc.name, talloc.allocs, talloc.frees);
        return 1;
    }
    if (log_calls < 1) {
        fprintf(stderr, "FAIL [%s]: expected Logger callback on activation\n", sc.name);
        return 1;
    }

    std::vector<float> h_out((size_t) n_head * d);
    CK(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));
    CK(hipFree(d_K)); CK(hipFree(d_V)); CK(hipFree(d_q)); CK(hipFree(d_out));
    if (d_gate) CK(hipFree(d_gate));
    if (d_sink) CK(hipFree(d_sink));

    double err2 = 0.0, ref2 = 0.0, out2 = 0.0, dot = 0.0;
    for (int i = 0; i < d; ++i) {
        const double r = (double) ref[(size_t) i];
        const double o = (double) h_out[(size_t) i];
        err2 += (o - r) * (o - r);
        ref2 += r * r;
        out2 += o * o;
        dot  += o * r;
    }
    const double rel_l2  = sqrt(err2 / std::max(ref2, 1e-12));
    const double cos_sim = dot / sqrt(std::max(ref2 * out2, 1e-24));
    const double min_cos = sc.v2bit ? 0.970 : 0.985;
    const bool pass = (rel_l2 < sc.max_rel_l2) && (cos_sim > min_cos);
    printf("%s [%s] d=%d G=%d rope=%d rel_l2=%.5f cos=%.5f\n",
           pass ? "PASS" : "FAIL", sc.name, d, G, sc.rope_dims, rel_l2, cos_sim);
    return pass ? 0 : 1;
}

int main() {
    const CaseSpec cases[] = {
        { "qwen38_default_v44",  24, 4, 256,  64, 10000000.0f, 4096, false, true,  true,  false, 0, false, false, false, 0.12 },
        { "qwen38_v2bit_h32",    24, 4, 256,  64, 10000000.0f, 4096, true,  true,  true,  false, 0, false, false, false, 0.25 },
        { "qwen38_no_h32",       24, 4, 256,  64, 10000000.0f, 4096, false, false, false, false, 0, false, false, false, 0.15 },
        { "qwen38_residual_ht2", 24, 4, 256,  64, 10000000.0f, 4096, false, true,  true,  true,  2, false, false, false, 0.15 },
        { "qwen38_sink_gate",    24, 4, 256,  64, 10000000.0f, 4096, false, true,  true,  false, 0, true,  true,  false, 0.12 },
        { "llama_d128_G8",       32, 4, 128, 128,   500000.0f, 2048, false, true,  true,  false, 0, false, false, false, 0.12 },
        { "custom_inv_freq",     32, 4, 128, 128,   500000.0f, 2048, false, true,  true,  false, 0, false, false, true,  0.12 },
        { "nope_d128_G16",       32, 2, 128,   0,    10000.0f, 2048, false, true,  true,  false, 0, false, false, false, 0.12 },
        { "mqa_d64_G1",           4, 4,  64,  64,    10000.0f, 2048, false, true,  true,  false, 0, false, false, false, 0.15 },
    };

    for (const auto & sc : cases) {
        if (run_case(sc) != 0) return 1;
    }
    printf("ALL %zu decode parity cases PASSED\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
}
