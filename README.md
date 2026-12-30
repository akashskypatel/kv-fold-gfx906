# kv-fold-gfx906

Engine-agnostic, model-agnostic **Fold-KV v4.4** HIP kernel library tuned for **AMD Instinct MI50 (`gfx906` / Wave64)** with portable HIP fallbacks.

## What It Provides
- **Pre-RoPE 3-bit / asymmetric K3-V2 Lloyd-Max cold archive** (`10 x 3-bit` or `16 x 2-bit` codes per `uint32_t`, single-cycle `v_bfe_u32` extraction) with exact inverse-RoPE on ingest and on-the-fly forward-RoPE on decode.
- **Order-32 Sylvester–Hadamard (`H32`) block rotation** on all value dims and NoPE key dims (`[align32(rope_dims), d)`).
- **RoPE-invariant subspace ($M_{\text{IR}}$) 16-token centered INT8 radar** (`v_dot4_i32_i8`) with log-normal within-sub-block variance spread bonus.
- **Z-scored Participation-Ratio adaptive page budget** ($k_{\text{eff}} \in [k_{\min}, k_{\max}]$) + opt-in **Philox4x32-10 systematic PPS Horvitz–Thompson tail survey** + opt-in **zero-drop value moment residual**.
- **Opt-in block-sparse prefill compaction (`materialize_sparse_prefill`, `use_sparse_pf=true`)** using the $M_{\text{IR}}$ INT8 radar to score cold pages across pooled chunk queries and unpack only the top `pf_k` (default `48`) cold pages + hot sinks/tail + new chunk into a compact prefix.
- **Async side-stream `ingest_prefill` overlap (`wait_prefill_ingest`)** executing cold-page quantization and hot-ring updates on a per-device non-blocking HIP stream overlapped with prefill attention.
- **GQA-shared Split-K Wave64 FlashDecode** + **fused indexed MQA tile decode** for models with native sparse indexers.
- **Zero engine dependencies**: depends only on ROCm HIP runtime and C++17 STL, with pluggable `Allocator` / `Logger`, explicit `Geometry` / `Config` structs, and a stable C11 ABI (`kvfold/kvfold_c.h`).

## Verified MI50 (32 GB) 16K–256K Sweep Measurements

Stepped context sweeps (`16K → 256K`, zero OOMs, zero timeouts) comparing dense FP16 KV (`f16`) against Fold-KV (`fold`) on AMD Instinct MI50 32 GB (`gfx906`) across five distinct attention architectures:

### 256K Headline Comparison (`f16` vs `fold`)

| Architecture / Model | Folded Layers & Geometry | Peak VRAM (`f16` → `fold`) | Decode tok/s (`f16` → `fold`) | Prefill tok/s (`f16` → `fold`) |
| :--- | :--- | :--- | :--- | :--- |
| **Qwen3.8-27B** (`UD-IQ3_XXS`) | 16 layers (`H=24, Hkv=4, d=256, rope=64`) | `29.9 → 18.8 GB` (**`-11.1 GB`**) | `20.4 → 31.4` (**`1.54×` / `+53.9%`**) | `66.2 → 65.2` (`-1.5%`) |
| **Flint v1.1** (`Q4_K_XL`) | 14 full NoPE (`H=32, Hkv=4, d=128`, learned `d_sink`) | `33.0 → 28.2 GB` (**`-4.8 GB`**) | `36.3 → 90.2` (**`2.48×` / `+148.5%`**) | `403.1 → 389.3` (`-3.4%`) |
| **Muse-Glimmer-1.5-30B** (`IQ2_XXS`) | 13 global NoPE (`H=32, Hkv=2, d=128`) | `15.5 → 13.4 GB` (**`-2.1 GB`**) | `21.7 → 31.9` (**`1.47×` / `+47.0%`**) | `161.0 → 153.8` (`-4.5%`) |
| **NemoChonk-Nano-95B-A7B** (`IQ2_XXS`) | 8 indexed MQA (`skip_radar=true`) | `29.32 → 28.10 GB` (**`-1.22 GB`**) | `2.29 → 2.49` (**`+8.7%`**) | `66.9 → 67.6` (`+1.0%`) |
| **Cascade-3-30B-A3B** (`IQ4_NL`) | 6 NoPE (`H=32, Hkv=2, d=128`) | `20.0 → 19.2 GB` (**`-0.8 GB`**) | `6.74 → 119.14` (**`17.68×`**) | `54.4 → 50.7` (`-6.8%`) |

### Per-Context Scaling (`16K → 256K`)

| Model | Context | VRAM (`f16` / `fold`) | Prefill tok/s (`f16` / `fold`) | Decode tok/s (`f16` / `fold`) | Decode Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.8-27B** | 16K | `13.8` / `13.3 GB` | `311.9` / `297.2` | `36.4` / `35.5` | `-2.5%` |
| | 32K | `14.9` / `13.7 GB` | `260.6` / `248.8` | `34.7` / `35.1` | `+1.2%` |
| | 64K | `17.0` / `14.5 GB` | `176.7` / `171.5` | `31.7` / `33.8` | `+6.6%` |
| | 128K | `21.3` / `15.9 GB` | `120.2` / `117.4` | `26.4` / `33.4` | `+26.5%` |
| | 256K | `29.9` / `18.8 GB` | `66.2` / `65.2` | `20.4` / `31.4` | **`+53.9%` (`1.54×`)** |
| **Flint v1.1** | 16K | `25.9` / `25.7 GB` | `1880.5` / `1773.8` | `100.0` / `70.6` | `-29.4%` |
| | 32K | `26.4` / `25.9 GB` | `1555.6` / `1482.5` | `89.7` / `106.9` | `+19.2%` |
| | 64K | `27.3` / `26.3 GB` | `1133.2` / `1078.3` | `74.0` / `104.0` | `+40.5%` |
| | 128K | `29.2` / `27.0 GB` | `709.8` / `682.0` | `55.3` / `99.4` | **`+79.7%` (`1.80×`)** |
| | 256K | `33.0` / `28.2 GB` | `403.1` / `389.3` | `36.3` / `90.2` | **`+148.5%` (`2.48×`)** |
| **Muse-Glimmer-1.5-30B** | 16K | `12.2` / `12.1 GB` | `304.6` / `292.7` | `33.6` / `33.5` | `-0.3%` |
| | 32K | `12.4` / `12.2 GB` | `287.1` / `275.8` | `32.6` / `33.4` | `+2.5%` |
| | 64K | `12.9` / `12.4 GB` | `254.8` / `246.9` | `29.9` / `33.2` | `+11.0%` |
| | 128K | `13.7` / `12.7 GB` | `210.0` / `205.3` | `26.5` / `32.7` | `+23.4%` |
| | 256K | `15.5` / `13.4 GB` | `161.0` / `153.8` | `21.7` / `31.9` | **`+47.0%` (`1.47×`)** |
| **NemoChonk-Nano-95B-A7B** | 16K | `26.81` / `26.74 GB` | `215.6` / `216.2` | `22.00` / `23.56` | `+7.1%` |
| | 32K | `26.97` / `26.84 GB` | `186.0` / `187.5` | `14.36` / `14.88` | `+3.6%` |
| | 64K | `27.31` / `27.02 GB` | `147.8` / `149.2` | `8.38` / `8.81` | `+5.1%` |
| | 128K | `27.98` / `27.39 GB` | `105.4` / `106.6` | `4.58` / `4.79` | `+4.6%` |
| | 256K | `29.32` / `28.10 GB` | `66.9` / `67.6` | `2.29` / `2.49` | **`+8.7%`** |
| **Cascade-3-30B-A3B** | 16K | `18.5` / `18.4 GB` | `479.8` / `453.1` | `67.97` / `122.05` | `+79.6%` (`1.80×`) |
| | 32K | `18.6` / `18.5 GB` | `322.2` / `305.6` | `43.03` / `132.08` | `+207.0%` (`3.07×`) |
| | 64K | `18.8` / `18.6 GB` | `191.6` / `184.5` | `24.26` / `130.52` | `+438.0%` (`5.38×`) |
| | 128K | `19.2` / `18.8 GB` | `104.5` / `100.2` | `13.02` / `127.09` | **`9.76×`** |
| | 256K | `20.0` / `19.2 GB` | `54.4` / `50.7` | `6.74` / `119.14` | **`17.68×`** |

### Quality Parity (`g9-kld`, `c=1024`)

| Model | KLD (`f16` → `fold`) | Top-1 Agreement (`f16` → `fold`) | PPL (`f16` → `fold`) |
| :--- | :---: | :---: | :---: |
| **Qwen3.8-27B** | `0.000320` → `0.001693` | `99.217%` → `98.826%` | `5.4274` → `5.4383` |
| **Muse-Glimmer-1.5-30B** | `0.000479` → `0.002070` | `99.315%` → `98.532%` | `5.8412` → `5.8277` |
| **NemoChonk-Nano-95B-A7B** | `0.001424` → `0.003477` | `97.358%` → `96.869%` | `6.0163` → `6.0197` |
| **Cascade-3-30B-A3B** | `0.009916` → `0.022800` | `96.184%` → `95.303%` | `7.6891` → `7.6093` |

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
