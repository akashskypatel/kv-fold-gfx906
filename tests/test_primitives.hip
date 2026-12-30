// GPU unit tests for kvfold device primitives:
//   - H32 involution & norm preservation
//   - Lloyd-Max 3-bit / 2-bit symmetry & monotonicity
//   - ubfe3 / ubfe2 bitfield extraction across all packed slots
//   - sdot4 exact 4-way INT8 dot product
//   - Wave64 & Wave32 reductions
//   - Philox4x32-10 determinism & uniform distribution moments
#include "kvfold/primitives.cuh"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(e_), __FILE__, __LINE__, #x); \
    return 1; } } while (0)

using namespace kvfold;

__global__ void k_test_h32(const float * in, float * mid, float * out) {
    const int tid = threadIdx.x;
    const float x = in[tid];
    const float y = h32(x, tid & 31);
    const float z = h32(y, tid & 31);
    mid[tid] = y;
    out[tid] = z;
}

__global__ void k_test_lm_and_ubfe(int * err_count) {
    if (threadIdx.x != 0) return;
    int errs = 0;

    // LM3 symmetry & monotonicity
    float prev = -1e9f;
    for (uint32_t c = 0; c < 8; ++c) {
        const float v = lm3_dequant(c);
        if (!(v > prev)) ++errs;
        prev = v;
        if (lm3_quant(v) != c) ++errs;
    }
    for (uint32_t c = 0; c < 4; ++c) {
        if (fabsf(lm3_dequant(c) + lm3_dequant(7u - c)) > 1e-6f) ++errs;
    }

    // LM2 symmetry & monotonicity
    prev = -1e9f;
    for (uint32_t c = 0; c < 4; ++c) {
        const float v = lm2_dequant(c);
        if (!(v > prev)) ++errs;
        prev = v;
        if (lm2_quant(v) != c) ++errs;
    }
    for (uint32_t c = 0; c < 2; ++c) {
        if (fabsf(lm2_dequant(c) + lm2_dequant(3u - c)) > 1e-6f) ++errs;
    }

    // ubfe3: pack 10 x 3-bit values
    uint32_t w3 = 0u;
    for (uint32_t k = 0; k < 10; ++k) {
        w3 |= ((k * 5u + 3u) & 7u) << (3u * k);
    }
    for (uint32_t k = 0; k < 10; ++k) {
        if (ubfe3(w3, 3u * k) != ((k * 5u + 3u) & 7u)) ++errs;
    }

    // ubfe2: pack 16 x 2-bit values
    uint32_t w2 = 0u;
    for (uint32_t k = 0; k < 16; ++k) {
        w2 |= ((k * 3u + 1u) & 3u) << (2u * k);
    }
    for (uint32_t k = 0; k < 16; ++k) {
        if (ubfe2(w2, 2u * k) != ((k * 3u + 1u) & 3u)) ++errs;
    }

    // sdot4: signed INT8 4-way dot product
    const int8_t a[4] = { -127, 42, -13, 127 };
    const int8_t b[4] = {  127, -5,  99, -64 };
    int32_t a4 = 0, b4 = 0;
    for (int i = 0; i < 4; ++i) {
        a4 |= ((int32_t) (uint8_t) a[i]) << (8 * i);
        b4 |= ((int32_t) (uint8_t) b[i]) << (8 * i);
    }
    const int32_t ref = 17 + (int32_t) a[0] * b[0] + (int32_t) a[1] * b[1]
                           + (int32_t) a[2] * b[2] + (int32_t) a[3] * b[3];
    if (sdot4(a4, b4, 17) != ref) ++errs;

    *err_count = errs;
}

__global__ void k_test_reductions(float * out_f, int32_t * out_i) {
    const int t = threadIdx.x; // 0..63
    const float vf = (float) (t + 1);
    const int32_t vi = t + 1;
    const float s64   = sum64(vf);
    const float m64   = max64(vf);
    const int32_t i64 = sum64_i32(vi);
    const float s32   = sum32(vf);
    const int32_t i32 = sum32_i32(vi);
    const float mn32  = min32(vf);
    const float mx32  = max32(vf);
    if (t == 0) {
        out_f[0] = s64;
        out_f[1] = m64;
        out_f[2] = s32;
        out_f[3] = mn32;
        out_f[4] = mx32;
        out_i[0] = i64;
        out_i[1] = i32;
    }
}

__global__ void k_test_philox(float * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = philox_u01((uint32_t) i, 12345u, 0x13579BDFu, 0x9E3779B9u);
    }
}

int main() {
    // 1. H32 involution & L2 norm preservation (256 floats = 8 independent 32-blocks)
    {
        const int N = 256;
        std::vector<float> h_in(N), h_mid(N), h_out(N);
        for (int i = 0; i < N; ++i) {
            h_in[i] = sinf(0.37f * (float) i + 0.1f) * 2.5f - cosf(0.13f * (float) i);
        }
        float * d_in = nullptr, * d_mid = nullptr, * d_out = nullptr;
        CK(hipMalloc(&d_in, N * sizeof(float)));
        CK(hipMalloc(&d_mid, N * sizeof(float)));
        CK(hipMalloc(&d_out, N * sizeof(float)));
        CK(hipMemcpy(d_in, h_in.data(), N * sizeof(float), hipMemcpyHostToDevice));

        hipLaunchKernelGGL(k_test_h32, dim3(1), dim3(N), 0, nullptr, d_in, d_mid, d_out);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h_mid.data(), d_mid, N * sizeof(float), hipMemcpyDeviceToHost));
        CK(hipMemcpy(h_out.data(), d_out, N * sizeof(float), hipMemcpyDeviceToHost));
        CK(hipFree(d_in)); CK(hipFree(d_mid)); CK(hipFree(d_out));

        float max_err = 0.0f;
        double n_in = 0.0, n_mid = 0.0;
        for (int i = 0; i < N; ++i) {
            max_err = fmaxf(max_err, fabsf(h_out[i] - h_in[i]));
            n_in  += (double) h_in[i]  * h_in[i];
            n_mid += (double) h_mid[i] * h_mid[i];
        }
        if (max_err > 1e-5f || fabs(n_in - n_mid) / n_in > 1e-5) {
            fprintf(stderr, "FAIL H32: max_err=%.3e norm_diff=%.3e\n", max_err, fabs(n_in - n_mid));
            return 1;
        }
        printf("PASS H32 involution & norm (max_err=%.2e)\n", max_err);
    }

    // 2. Lloyd-Max 3b/2b, ubfe3/2, sdot4
    {
        int * d_errs = nullptr, h_errs = -1;
        CK(hipMalloc(&d_errs, sizeof(int)));
        hipLaunchKernelGGL(k_test_lm_and_ubfe, dim3(1), dim3(64), 0, nullptr, d_errs);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(&h_errs, d_errs, sizeof(int), hipMemcpyDeviceToHost));
        CK(hipFree(d_errs));
        if (h_errs != 0) {
            fprintf(stderr, "FAIL LM/ubfe/sdot4: %d errors\n", h_errs);
            return 1;
        }
        printf("PASS LM3/LM2, ubfe3/ubfe2, sdot4\n");
    }

    // 3. Wave64 / Wave32 reductions
    {
        float * d_f = nullptr, h_f[5] = {};
        int32_t * d_i = nullptr, h_i[2] = {};
        CK(hipMalloc(&d_f, sizeof(h_f)));
        CK(hipMalloc(&d_i, sizeof(h_i)));
        hipLaunchKernelGGL(k_test_reductions, dim3(1), dim3(64), 0, nullptr, d_f, d_i);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(h_f, d_f, sizeof(h_f), hipMemcpyDeviceToHost));
        CK(hipMemcpy(h_i, d_i, sizeof(h_i), hipMemcpyDeviceToHost));
        CK(hipFree(d_f)); CK(hipFree(d_i));

        // sum(1..64)=2080, max=64, sum(1..32)=528, min=1, max=32
        if (fabsf(h_f[0] - 2080.0f) > 1e-3f || fabsf(h_f[1] - 64.0f) > 1e-3f ||
            fabsf(h_f[2] - 528.0f) > 1e-3f || fabsf(h_f[3] - 1.0f) > 1e-3f ||
            fabsf(h_f[4] - 32.0f) > 1e-3f || h_i[0] != 2080 || h_i[1] != 528) {
            fprintf(stderr, "FAIL reductions: f=[%.1f,%.1f,%.1f,%.1f,%.1f] i=[%d,%d]\n",
                    h_f[0], h_f[1], h_f[2], h_f[3], h_f[4], h_i[0], h_i[1]);
            return 1;
        }
        printf("PASS Wave64/Wave32 reductions\n");
    }

    // 4. Philox4x32-10 determinism & uniformity
    {
        const int N = 4096;
        float * d_u = nullptr;
        CK(hipMalloc(&d_u, N * sizeof(float)));
        hipLaunchKernelGGL(k_test_philox, dim3((N + 255) / 256), dim3(256), 0, nullptr, d_u, N);
        CK(hipDeviceSynchronize());
        std::vector<float> u1(N), u2(N);
        CK(hipMemcpy(u1.data(), d_u, N * sizeof(float), hipMemcpyDeviceToHost));

        hipLaunchKernelGGL(k_test_philox, dim3((N + 255) / 256), dim3(256), 0, nullptr, d_u, N);
        CK(hipDeviceSynchronize());
        CK(hipMemcpy(u2.data(), d_u, N * sizeof(float), hipMemcpyDeviceToHost));
        CK(hipFree(d_u));

        double sum = 0.0, sum2 = 0.0;
        for (int i = 0; i < N; ++i) {
            if (u1[i] != u2[i] || u1[i] < 0.0f || u1[i] >= 1.0f) {
                fprintf(stderr, "FAIL Philox at %d: u1=%f u2=%f\n", i, u1[i], u2[i]);
                return 1;
            }
            sum  += u1[i];
            sum2 += (double) u1[i] * u1[i];
        }
        const double mean = sum / N;
        const double var  = sum2 / N - mean * mean;
        if (fabs(mean - 0.5) > 0.03 || fabs(var - 1.0 / 12.0) > 0.02) {
            fprintf(stderr, "FAIL Philox moments: mean=%.4f var=%.4f\n", mean, var);
            return 1;
        }
        printf("PASS Philox4x32-10 (mean=%.4f, var=%.4f)\n", mean, var);
    }

    return 0;
}
