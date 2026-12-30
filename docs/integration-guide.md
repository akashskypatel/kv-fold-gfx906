# Integration Guide (`kv-fold-gfx906`)

This guide covers embedding `kv-fold-gfx906` into any HIP/ROCm inference engine (`ruby-gfx906`, `llama.cpp`, `vLLM`, or a custom runtime) via C++17 or C11.

---

## 1. CMake Integration

### Option A: `add_subdirectory` or `FetchContent`
```cmake
set(KVFOLD_HIP_ARCH "gfx906" CACHE STRING "" FORCE)
set(KVFOLD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/kv-fold-gfx906)

target_link_libraries(my_engine PRIVATE kvfold::kvfold)
```

### Option B: Installed `find_package(kvfold)`
```bash
cmake -S kv-fold-gfx906 -B build -DCMAKE_INSTALL_PREFIX=/opt/kvfold -DKVFOLD_HIP_ARCH=gfx906
cmake --build build -j
cmake --install build
```
```cmake
find_package(kvfold CONFIG REQUIRED)
target_link_libraries(my_engine PRIVATE kvfold::kvfold)
```

---

## 2. Engine Wiring Checklist

### Step 1: Decide whether to enable Fold-KV for a model/context
```cpp
kvfold::Geometry geom{};
geom.n_head    = n_head;
geom.n_head_kv = n_head_kv;
geom.head_dim  = head_dim;   // 64, 128, 192, or 256
geom.max_ctx   = max_ctx;
geom.rope_dims = rope_dims;  // 0 for NoPE, or partial/full RoPE dims
geom.rope_base = rope_base;  // or pass geom.custom_inv_freq for YaRN/LongRoPE

kvfold::Config cfg{};
kvfold::apply_env_overrides(cfg, "MYENGINE_FOLD_"); // optional

// Compare against your engine's FP16/Q8/FP8 baseline bytes/token/layer:
const size_t f16_bpt = (size_t) n_head_kv * 2 * head_dim * sizeof(__half);
const bool use_fold  = kvfold::should_enable(geom, cfg, n_layers, f16_bpt);
```

### Step 2: Initialize one `kvfold::FoldKvCache` per folded attention layer
```cpp
kvfold::Allocator alloc{ my_pool_alloc, my_pool_free, my_pool_ctx }; // optional
kvfold::Logger    logger{ my_log_cb, nullptr };                      // optional

std::vector<kvfold::FoldKvCache> caches(n_layers);
for (int l = 0; l < n_layers; ++l) {
    if (!caches[l].init(geom, cfg, alloc, logger)) { /* handle OOM */ }
}
```
Allocate:
- Per-layer FP16 hot ring: `[HOT_RING_CAP, n_head_kv, head_dim]` for `K` and `V` (where `HOT_RING_CAP = 1028`, or `cfg.sink_tokens + HOT_RING_LEN`).
- One shared linear FP16 prefill scratch buffer across all layers: `[max_ctx, n_head_kv, head_dim]` for `K` and `V`.

### Step 3: Chunked Prefill Loop (Ring Mode)
For each layer `l` processing prompt chunk `[pbase, pbase + nt)` (with post-RoPE query `d_q` of shape `[nt, n_head, head_dim]`):
1. Ensure any async `ingest_prefill` from the previous layer has finished reading the shared scratch:
   ```cpp
   kvfold::FoldKvCache::wait_prefill_ingest(stream);
   ```
2. Write the new chunk's post-RoPE `K` and `V` at `[pbase, pbase + nt)` in `d_K_lin` / `d_V_lin`.
3. If `pbase > 0`, materialize the prefix into `d_K_lin` / `d_V_lin`. Use `materialize_sparse_prefill` for block-sparse prefix compaction (falls back automatically to dense `materialize_prefill` when `use_sparse_pf=false`, `skip_radar=true`, or `M <= pf_k`):
   ```cpp
   int pf_pbase = pbase;
   if (pbase > 0) {
       pf_pbase = caches[l].materialize_sparse_prefill(
           d_q, /*q_is_f16=*/false, d_K_lin, d_V_lin, d_K_hot[l], d_V_hot[l],
           pbase, nt, attn_scale, stream
       );
   }
   ```
4. Launch `ingest_prefill` **before** prefill attention so cold-page packing overlaps with attention on the per-device side HIP stream (`use_async_ingest=true`):
   ```cpp
   caches[l].ingest_prefill(
       d_K_lin, d_V_lin, d_K_hot[l], d_V_hot[l], pbase, nt, stream,
       kvfold::Layout{}, kvfold::Layout{},
       (pf_pbase < pbase) ? pf_pbase : -1
   );
   ```
5. Run your engine's FP16 prefill attention over `d_K_lin` / `d_V_lin` with effective prefix length `pf_pbase` (total keys `pf_pbase + nt`).

*(Runtime overrides via `apply_env_overrides`: `PF_SPARSE=0|1` (default `0`, opt-in), `PF_K=8..128`, `ASYNC_INGEST=0|1` (default `1`), `COLD_K_GAIN` (default `1.0172`), `S15_K` (default `48`, `0` to disable), `S15_PAIR` (default `0.50`).)*

### Step 4: Single-Token Decode Loop
1. Write the new token's post-RoPE `K` and `V` into `d_K_hot[l]` / `d_V_hot[l]` at slot `kvfold::hot_slot(pos, cfg.sink_tokens)`.
2. Call `decode_attn`:
   ```cpp
   bool ran = caches[l].decode_attn(
       d_q, d_K_hot[l], d_V_hot[l], d_gate, d_out,
       /*n_kv=*/pos + 1, attn_scale, stream,
       /*is_ring=*/true, kvfold::Layout{}, d_sink
   );
   if (!ran) {
       // n_kv is still in the short-context / hot-window regime -> run dense FP16 decode
   }
   ```

### Step 5: Custom Memory Layouts (`kvfold::Layout`)
If your KV slabs are interleaved (`[slot, 2, Hkv, d]`) or head-major (`[Hkv, slot, d]`):
- Interleaved K/V: `Layout{ .row_stride = 2 * Hkv * d, .head_stride = d }`, passing `d_K = slab` and `d_V = slab + Hkv * d`.
- Head-major: `Layout{ .row_stride = d, .head_stride = max_slots * d }`.

### Step 6: NoPE Models with External Sparse Indexer (`skip_radar = true`)
- Set `cfg.skip_radar = true` and `geom.rope_dims = 0`.
- During decode, either call `caches[l].indexed_mqa_decode(...)` directly into your split-tile partial reduction buffer (zero FP16 gather scratch), or call `caches[l].gather_kv(...)` to materialize selected indices into FP16.

---

## 3. C11 / FFI Usage (`kvfold/kvfold_c.h`)

Include `<kvfold/kvfold_c.h>` from C, Rust (`bindgen`), Zig, or Python (`ctypes`):
- `kvfold_create()` / `kvfold_destroy()`
- `kvfold_default_config()` / `kvfold_apply_env_overrides()`
- `kvfold_init()`, `kvfold_ingest()`, `kvfold_materialize_prefill()`, `kvfold_materialize_sparse_prefill()`, `kvfold_ingest_prefill()`, `kvfold_ingest_prefill_sparse()`, `kvfold_wait_prefill_ingest()`, `kvfold_decode_attn()`, `kvfold_gather_kv()`, `kvfold_indexed_mqa_decode()`, `kvfold_reset()`.

All FP16 device pointers and `hipStream_t` are passed as `void*` / `const void*` so C callers do not need ROCm C++ headers.
