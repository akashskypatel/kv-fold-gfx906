# kv-fold-gfx906

Engine-agnostic, model-agnostic **Fold-KV v4.4** HIP kernel library tuned for **AMD Instinct MI50 (`gfx906` / Wave64)** with portable HIP fallbacks.

## What It Provides
- **Pre-RoPE 3-bit / asymmetric K3-V2 Lloyd-Max cold archive** (`10 x 3-bit` or `16 x 2-bit` codes per `uint32_t`, single-cycle `v_bfe_u32` extraction) with exact inverse-RoPE on ingest and on-the-fly forward-RoPE on decode.
- **Order-32 Sylvester–Hadamard (`H32`) block rotation** on all value dims and NoPE key dims (`[align32(rope_dims), d)`).
- **RoPE-invariant subspace ($M_{\text{IR}}$) 16-token centered INT8 radar** (`v_dot4_i32_i8`) with log-normal within-sub-block variance spread bonus.
- **Z-scored Participation-Ratio adaptive page budget** ($k_{\text{eff}} \in [k_{\min}, k_{\max}]$) + opt-in **Philox4x32-10 systematic PPS Horvitz–Thompson tail survey** + opt-in **zero-drop value moment residual**.
- **GQA-shared Split-K Wave64 FlashDecode** + **fused indexed MQA tile decode** for models with native sparse indexers.
- **Zero engine dependencies**: depends only on ROCm HIP runtime and C++17 STL, with pluggable `Allocator` / `Logger`, explicit `Geometry` / `Config` structs, and a stable C11 ABI (`kvfold/kvfold_c.h`).

## Build & Test (ROCm / MI50 `gfx906`)

### Configure & Build (Library + Tests + Benchmark + Example)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DKVFOLD_HIP_ARCH=gfx906 \
  -DKVFOLD_BUILD_TESTS=ON \
  -DKVFOLD_BUILD_BENCHMARKS=ON \
  -DKVFOLD_BUILD_EXAMPLES=ON
cmake --build build -j
```
*(Add `-G Ninja` if Ninja is installed. Override `-DKVFOLD_HIP_ARCH=...` for non-`gfx906` ROCm targets.)*

### Run Full Test Suite (CTest)
```bash
ctest --test-dir build --output-on-failure
```

### Run Individual Tests
```bash
./build/tests/test_primitives     # H32, LM3/LM2, ubfe3/2, sdot4, reductions, Philox4x32-10
./build/tests/test_decode_parity  # 9-case needle parity across d, G, RoPE/NoPE, v2bit, H32, spread, HT, sink/gate
./build/tests/test_ring_prefill   # Multi-chunk prefill + hot-ring wraparound (>1028 tok) + reset()
./build/tests/test_indexed_mqa    # Fused indexed_mqa_decode vs gather_kv + reference MQA
./build/tests/test_c_abi          # Pure C11 compile/link/lifecycle smoke test
```

### Run Standalone MI50 Latency & VRAM Benchmark
```bash
# Usage: ./build/benchmarks/bench_fold_kv [n_head] [n_head_kv] [head_dim] [rope_dims] [n_layers]
./build/benchmarks/bench_fold_kv 24 4 256 64 16
# Optional env overrides (e.g. asymmetric K3/V2 or HT tail):
KVFOLD_V2=1 ./build/benchmarks/bench_fold_kv 24 4 256 64 16
```

### Run Minimal Example
```bash
./build/examples/minimal_hip_example
```

## Documentation
- [`docs/architecture.md`](docs/architecture.md) — math, ring/archive memory layout, crossover formula, and attributions.
- [`docs/integration-guide.md`](docs/integration-guide.md) — CMake, chunked prefill/decode, custom `Layout`, and C11 FFI guide.
- [`docs/extraction-plan.md`](docs/extraction-plan.md) — extraction architecture and task tracker.
