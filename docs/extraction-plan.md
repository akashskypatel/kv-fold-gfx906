# Fold-KV Kernel Extraction & Portability Plan (`kv-fold-gfx906`)

> **Status**: Phases 0–4 authored (all kernels, C/C++ API, tests, benchmark, docs, and `ruby-gfx906` adapter complete) — ready for MI50 `gfx906` build & CTest run  
> **Source Repo**: `/workspace/ruby-gfx906` (`feat/monoidfoldcache-fold-kv` @ `6481c81`, Fold-KV v4.4)  
> **Target Repo**: `/workspace/kv-fold-gfx906`  
> **Primary Target**: AMD Instinct MI50 / Vega 20 (`gfx906`, Wave64, ROCm/HIP) with portable HIP fallback for other ROCm/CUDA-HIP targets.

---

## 1. Objective & Design Principles

Extract the Fold-KV v4.4 GPU kernel stack out of `ruby-gfx906` into a standalone, zero-dependency, drop-in HIP library (`kv-fold-gfx906`) that is:

1. **Inference-engine agnostic**: Zero dependency on `g9core`, `ggml`, `llama.cpp`, `vLLM`, `SGLang`, or PyTorch. Depends only on ROCm HIP runtime (`hip/hip_runtime.h`, `hip/hip_fp16.h`) and C++17 STL.
2. **Model agnostic**: No hardcoded model names, layer counts, or backend-specific fallback enums. All geometry (`n_head`, `n_head_kv`, `head_dim`, `rope_dims`, `rope_base`, `rope_style`, optional custom `inv_freq`, `layout`, optional `d_sink` / `d_gate`) is passed explicitly via structs.
3. **Drop-in portable**: Consumable via `add_subdirectory`, CMake `FetchContent`, `find_package(kvfold)`, or a stable C ABI (`kvfold_c.h`) for C, Rust, Zig, or Python (`ctypes`/PyTorch custom op) bindings.
4. **Bit-for-bit parity with `ruby-gfx906` v4.4**: Every `gfx906` optimization (`v_bfe_u32`, `v_dot4_i32_i8`, Wave64 DPP/swizzle reductions, `H32` 5-butterfly Hadamard rotation, `-ffp-contract=off` determinism) is preserved verbatim.

---

## 2. Source Inventory (`ruby-gfx906`)

The existing kernel stack is already tightly isolated to 3 core files + 1 standalone GPU test + 1 CMake compile property:

| Source File (`ruby-gfx906`) | Role | Current Coupling to Strip |
| :--- | :--- | :--- |
| `src/kernels/fold_kv.cuh` | Constants, `fold_hot_slot`, `fold_kivi3_words`, `fold_v2_words`, Lloyd-Max 3b/2b quant/dequant, `gfx906` intrinsics (`ubfe`, `sdot4`, DPP/swizzle), `fold_h32`, `fold_philox_u01`. | `namespace g9` -> `namespace kvfold`. Already has zero `g9core` includes. |
| `src/kernels/fold_kv.h` | `FoldKvCache` Pimpl class, `FoldKvConfig`, `FoldKvLayout`, VRAM estimator, auto-routing & fallback helpers. | `namespace g9`, `G9_FOLD_*` `std::getenv` calls, `ruby-gfx906`-specific fallback enum (`FOLD_FALLBACK_TQ4`, `FOLD_FALLBACK_F16_Q8_0`). |
| `src/kernels/fold_kv.hip` | All 13 HIP kernels + `FoldKvCache::Impl` host orchestration (`hipMalloc`/`hipFree`, launch wrappers, env parsing). | `namespace g9`, `G9_FOLD_*` env reads inside `init()`, direct `hipMalloc`/`hipFree` (add pluggable allocator), `fprintf` stderr diagnostics (add optional log callback). |
| `tools/g9-fold-kv-test.hip` | Standalone synthetic needle correctness & latency GPU test. | `namespace g9`, hardcoded Qwen3.8 geometry (`n_head=24, Hkv=4, d=256, rope_dims=64`). Expand into a multi-geometry test suite. |
| `CMakeLists.txt` (line 106) | `set_source_files_properties(src/kernels/fold_kv.hip PROPERTIES COMPILE_OPTIONS -ffp-contract=off)` | Preserve `-ffp-contract=off` on the `kvfold` library target so FMA contraction does not drift KLD/needle logits. |
| `docs/fold-kv.md` | Mathematical formulation, memory crossover math, attributions, MI50 measurements. | Port engine-agnostic math/architecture/attributions into `docs/architecture.md` and keep `ruby-gfx906`-specific CLI flags in `ruby-gfx906`. |

### All 13 HIP Kernels to Extract
1. `k_fold_v4_init_mu` — per-KV-head $M_{\text{IR}}$ baseline $\mu_h$ calibration
2. `k_fold_v4_pack_batch` — inverse-RoPE + `H32` + Welford Lloyd-Max 3-bit K / 3-or-2-bit V + 16-token $M_{\text{IR}}$ INT8 centroids + log-normal spread $v_{\text{sb}}$ + optional page value mean $\bar{v}_c$
3. `k_fold_v4_unpack_cold` — cold archive dequantization + inverse `H32` + forward-RoPE into linear FP16
4. `k_fold_v4_copy_hot_to_lin` — FP16 hot ring (`S + 1024`) to linear FP16 scratch
5. `k_fold_v4_copy_lin_to_hot` — linear FP16 prefill tail back into FP16 hot ring
6. `k_fold_v4_gather_kv` — arbitrary-index FP16 gather from hot ring + cold archive
7. `k_fold_v4_indexed_mqa_tiles` — fused sparse-indexer MQA tile decode (hot FP16 + cold Lloyd-Max + `H32`)
8. `k_fold_v4_prep_q` — query scaling, inverse-RoPE, $M_{\text{IR}}$ INT8 quantization, and norm-squared
9. `k_fold_v4_score_pages` — `v_dot4_i32_i8` sub-block radar + capped log-normal spread bonus
10. `k_fold_v4_select_pages` — z-scored Participation-Ratio adaptive top-$k_{\text{eff}}$ + opt-in Philox4x32-10 systematic PPS Horvitz–Thompson tail survey
11. `k_fold_v4_decode_split` — GQA-shared Split-K Wave64 FlashDecode (hot FP16 + cold Lloyd-Max + `H32` + HT logit shift $\delta_j$)
12. `k_fold_v4_residual_split` — opt-in zero-drop value moment residual over pruned cold pages
13. `k_fold_v4_combine` — online log-sum-exp Split-K merge + optional learned `d_sink` + optional sigmoid `d_gate`

---

## 3. Target Repository Layout (`kv-fold-gfx906`)

```text
kv-fold-gfx906/
├── CMakeLists.txt                  # Standalone + FetchContent/add_subdirectory + install/export
├── cmake/
│   └── kvfoldConfig.cmake.in       # find_package(kvfold) support
├── LICENSE
├── README.md
├── docs/
│   ├── extraction-plan.md          # This plan & task tracker
│   ├── architecture.md             # Math, memory layout, crossover formula, attributions
│   └── integration-guide.md        # How to wire into llama.cpp, vLLM, ruby-gfx906, custom engines
├── include/
│   └── kvfold/
│       ├── primitives.cuh          # Header-only device primitives (H32, LM3/LM2, gfx906 DPP/sdot4/ubfe, Philox)
│       ├── config.hpp              # Config, Geometry, Layout, Allocator, LogCallback, VRAM estimator
│       ├── cache.hpp               # C++17 FoldKvCache Pimpl runtime (single-layer + multi-layer helper)
│       └── kvfold_c.h              # Stable C99/C11 ABI (opaque handle + plain structs) for FFI/C callers
├── src/
│   ├── fold_kv_kernels.hip         # Pure __global__ kernels (compiled with -ffp-contract=off)
│   ├── fold_kv_cache.hip           # FoldKvCache::Impl host runtime & kernel dispatch
│   └── kvfold_c.cpp                # Thin C ABI wrapper over kvfold::FoldKvCache
├── tests/
│   ├── test_primitives.hip         # Unit tests: H32 involution, LM3/LM2 accuracy, Philox determinism, ubfe/sdot4
│   ├── test_decode_parity.hip      # Synthetic needle & dense FP16 parity across d={128,256}, G={1,6,8,16}, NoPE & partial-RoPE
│   ├── test_ring_prefill.hip       # Multi-chunk materialize_prefill -> ingest_prefill -> decode wraparound (>1028 tok)
│   ├── test_indexed_mqa.hip        # Fused indexed_mqa_decode vs gather_kv + reference attention
│   └── test_c_abi.c                # Pure C11 compile & link smoke test against kvfold_c.h
├── benchmarks/
│   └── bench_fold_kv.hip           # Standalone MI50 decode latency & bandwidth microbenchmark (16K..256K)
└── examples/
    ├── minimal_hip_example.hip     # 50-line end-to-end single-layer example
    └── ruby_gfx906_adapter.hpp     # Drop-in g9::FoldKvCache compatibility shim for ruby-gfx906
```

---

## 4. Decoupling & Engine/Model-Agnostic API Design

### 4.1 Explicit `Config` + `Geometry` (Zero Hidden Env Reads)
Replace implicit `std::getenv("G9_FOLD_*")` inside `init()` with explicit structs:
- `kvfold::Geometry`: `n_head`, `n_head_kv`, `head_dim`, `max_ctx`, `rope_dims`, `rope_base`, `rope_style` (`NEOX_HALF_SPLIT` default, `INTERLEAVED` future), optional `const float* custom_inv_freq` (for YaRN / LongRoPE / mRoPE).
- `kvfold::Config`: `k_min=8`, `k_max=16`, `pr_tau=0.7f`, `pr_gamma=1.5f`, `hot_window_pages=4`, `sink_tokens=4`, `skip_radar=false`, `v2bit=false`, `use_h32=true`, `use_spread=true`, `ht_tail=0`, `use_residual=false`, `res_var_scale=0.0f`, `sel_stride=1`.
- Optional helper `kvfold::apply_env_overrides(Config&, const char* prefix = "KVFOLD_")`: host engines opt in and pass their own prefix (e.g., `"G9_FOLD_"` in `ruby-gfx906`).

### 4.2 Pluggable Memory Allocator & Logging
- `kvfold::Allocator`: `{ void* (*alloc)(size_t bytes, void* ctx); void (*free)(void* ptr, void* ctx); void* ctx; }` — defaults to `hipMalloc`/`hipFree` when null. Enables zero-friction integration with `vLLM`, `PyTorch` caching allocator, or `ggml` backend buffers.
- `kvfold::LogFn`: optional callback for one-line activation/diagnostic logs (default: silent, no unsolicited `stderr` spam in library code).

### 4.3 Pure-Math VRAM Crossover Estimator
- Replace `ruby-gfx906`-specific fallback enums (`TQ4`, `F16_Q8_0`) with a generic byte-cost comparison:
  ```cpp
  size_t kvfold::estimate_bytes(const Geometry& geom, const Config& cfg, int n_layers);
  bool   kvfold::should_enable(const Geometry& geom, const Config& cfg, int n_layers,
                               size_t baseline_bytes_per_tok_per_layer);
  ```
- Any host engine passes its own baseline KV bytes/tok/layer (`f16`, `fp8`, `q8_0`, `q4_0`, etc.) and gets an exact crossover decision.

### 4.4 Backwards-Compatible Migration Path for `ruby-gfx906`
- Once `kv-fold-gfx906` passes all unit/parity tests, `ruby-gfx906` can optionally vendor or `FetchContent` `kv-fold-gfx906` and keep a ~60-line `src/kernels/fold_kv.h` shim mapping `g9::FoldKvCache` + `G9_FOLD_*` env vars onto `kvfold::FoldKvCache`, verifying zero KLD or throughput drift via `gpu-fold-kv-eval.yml`.

---

## 5. Task List & Status Tracking

Legend: `[ ]` Not started · `[/]` In progress · `[x]` Complete · `[!]` Blocked

### Phase 0 — Planning & Repo Bootstrap
- [x] **0.1** Audit `ruby-gfx906` Fold-KV v4.4 files, kernel inventory, build flags (`-ffp-contract=off`), and `g9` couplings.
- [x] **0.2** Create `/workspace/kv-fold-gfx906/docs/extraction-plan.md` with architecture and status-tracked task list.
- [x] **0.3** Initialize `kv-fold-gfx906` repository metadata (`README.md`, `LICENSE`, `.gitignore`, base `CMakeLists.txt` targeting `gfx906` with configurable `KVFOLD_HIP_ARCH`).

### Phase 1 — Public Headers & Engine-Agnostic API
- [x] **1.1** Port `src/kernels/fold_kv.cuh` -> `include/kvfold/primitives.cuh` under `namespace kvfold` (keep all `gfx906` intrinsics, `H32`, Lloyd-Max 3b/2b, Philox4x32-10, portable fallbacks).
- [x] **1.2** Create `include/kvfold/config.hpp` (`Geometry`, `Config`, `Layout`, `Allocator`, `Logger`/`LogFn`, `estimate_layer_archive_bytes`, `estimate_total_bytes`, `should_enable`, optional `apply_env_overrides`).
- [x] **1.3** Create `include/kvfold/cache.hpp` (`kvfold::FoldKvCache` Pimpl class with `init(Geometry, Config, Allocator, Logger)`, `reset`, `ingest`, `materialize_prefill`, `ingest_prefill`, `gather_kv`, `indexed_mqa_decode`, `decode_attn`).
- [x] **1.4** Create `include/kvfold/kvfold_c.h` stable C ABI header (`kvfold_handle_t`, `kvfold_geometry_t`, `kvfold_config_t`, `kvfold_layout_t`).

### Phase 2 — Kernel & Runtime Extraction
- [x] **2.1** Split/port `src/kernels/fold_kv.hip` into `src/fold_kv_kernels.cuh` (pure device kernels, single-TU included to avoid `-fgpu-rdc`) and `src/fold_kv_cache.hip` (`FoldKvCache::Impl` using `Config`, `Allocator`, `Logger`, `custom_inv_freq`, zero hardcoded `G9_FOLD_*` env reads).
- [x] **2.2** Implement `src/kvfold_c.cpp` thin C ABI wrapper over `kvfold::FoldKvCache`.
- [x] **2.3** Enforce `-ffp-contract=off` on `src/fold_kv_cache.hip` in `CMakeLists.txt` and add `kvfold::kvfold` exported CMake target + `kvfoldConfig.cmake.in`.

### Phase 3 — Verification Suite & Benchmarks (on MI50 `gfx906`)
- [/] **3.1** Build `tests/test_primitives.hip`: authored (`H32(H32(x)) == x`, LM3/LM2 symmetry, `ubfe3`/`ubfe2`, `sdot4`, Wave64/32 reductions, Philox4x32-10); pending MI50 compile & run.
- [/] **3.2** Port & expand `tools/g9-fold-kv-test.hip` -> `tests/test_decode_parity.hip`: authored (9-case sweep across `d={64,128,256}`, `G={1,6,8,16}`, `rope_dims={0,64,128}`, `v2bit`, `use_h32`, `use_spread`, `use_residual`, `ht_tail`, `d_sink`, `d_gate`, `custom_inv_freq`, `Allocator`, `Logger`); pending MI50 compile & run.
- [/] **3.3** Add `tests/test_ring_prefill.hip`: authored (5-chunk prefill + ring wraparound past `1028` tokens + `reset()` lifecycle); pending MI50 compile & run.
- [/] **3.4** Add `tests/test_indexed_mqa.hip`: authored (fused `indexed_mqa_decode` vs `gather_kv` + reference MQA across `k3_v3_h32`, `k3_v2_h32`, `k3_v3_noh32`); pending MI50 compile & run.
- [/] **3.5** Add `tests/test_c_abi.c`: authored (pure C11 compilation & lifecycle smoke test of `kvfold_c.h`); pending MI50 compile & run.
- [/] **3.6** Add `benchmarks/bench_fold_kv.hip`: authored (`16K..256K` MI50 latency & VRAM crossover sweep); pending MI50 compile & run.

### Phase 4 — Documentation & Integration Adapters
- [x] **4.1** Port engine-agnostic math, memory layout, and verified attributions into `docs/architecture.md`.
- [x] **4.2** Write `docs/integration-guide.md` and `examples/minimal_hip_example.hip`.
- [/] **4.3** Write `examples/ruby_gfx906_adapter.hpp` compatibility shim (authored); pending `ruby-gfx906` CI build & `gpu-fold-kv-eval.yml` parity check.

### Phase 5 — Future Portability Extensions (Post-Extraction)
- [ ] **5.1** Add `RoPEStyle::INTERLEAVED` (`2i, 2i+1`) (`custom_inv_freq` already landed in Phase 1.2/2.1).
- [ ] **5.2** Add `hip_bfloat16` KV input/output overload alongside `__half`.
- [ ] **5.3** Add optional `ggml` / `llama.cpp` or PyTorch C++ extension example bindings.
