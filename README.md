# kv-fold-gfx906

Engine-agnostic, model-agnostic **Fold-KV v4.4** HIP kernel library tuned for **AMD Instinct MI50 (`gfx906` / Wave64)** with portable HIP fallbacks.

## What It Provides
- **Pre-RoPE 3-bit / asymmetric K3-V2 Lloyd-Max cold archive** (`10 x 3-bit` or `16 x 2-bit` codes per `uint32_t`, single-cycle `v_bfe_u32` extraction) with exact inverse-RoPE on ingest, on-the-fly forward-RoPE on decode, and **MMSE Cold-K Temperature Equalization** (`cold_k_gain = 1.0172`).
- **Order-32 Sylvester–Hadamard (`H32`) block rotation** on all value dims and NoPE key dims (`[align32(rope_dims), d)`).
- **RoPE-invariant subspace ($M_{\text{IR}}$) 16-token centered INT8 radar** (`v_dot4_i32_i8`) with log-normal within-sub-block variance spread bonus and **Stage-1.5 exact cold-token + coherent-pair pre-RoPE refinement** (`s15_k = 24`, `s15_pair_weight = 0.50`).
- **Z-scored Participation-Ratio adaptive page budget** ($k_{\text{eff}} \in [k_{\min}, k_{\max}]$) + opt-in **Philox4x32-10 systematic PPS Horvitz–Thompson tail survey** + opt-in **zero-drop value moment residual**.
- **Default-on block-sparse prefill compaction (`materialize_sparse_prefill`, `use_sparse_pf=true`)** using up to 16 XAttention unaveraged strided query probes with Prism spectral RMS energy calibration, bath-centered $M_{\text{IR}}$ INT8 radar + variance protection, FlashPrefill V2 $O(M)$ 64-bin histogram selection with edge pinning, and a zero-order mean-correction summary page covering all unselected cold pages alongside the top `pf_k` (default `48`) exact cold pages + hot sinks/tail + new chunk.
- **Async side-stream `ingest_prefill` overlap (`wait_prefill_ingest`)** executing cold-page quantization and hot-ring updates on a per-device non-blocking HIP stream overlapped with prefill attention.
- **Opt-in Tier-3 SlimInfer $B=64$ dynamic block pruning (`slim_compact_blocks`, `use_slim_pf=false`)** scoring 64-token hidden-state blocks by L2 activation energy after early Preserve layers and compacting active blocks chronologically for single-turn / RAG prefill.
- **In-VRAM block-indexed QSA archive helpers (`pack_pages_range`, `unpack_pages_range`, `unpack_qsa_blocks`)** replacing host-RAM KV offloading with on-demand VRAM KIVI-3/H32 block unpacking.
- **GQA-shared Split-K Wave64 FlashDecode** (with optional sigmoid gate, learned attention sink, and relative-position bias table `d_rel_tbl`) + **fused indexed MQA tile decode** for models with native sparse indexers.
- **Zero engine dependencies**: depends only on ROCm HIP runtime and C++17 STL, with pluggable `Allocator` / `Logger`, explicit `Geometry` / `Config` structs, and a stable C11 ABI (`kvfold/kvfold_c.h`).

## Verified MI50 (32 GB) 16K–256K Sweep Charts

Stepped context sweeps (`16K → 256K`, zero OOMs, zero timeouts) comparing dense FP16 KV (`--kv f16`) against Fold-KV (`--kv fold`) on dual AMD Instinct MI50 32 GB GPUs (`gfx906`) across five distinct attention architectures. For the full numerical tables (256K headline, per-context `16K → 256K` scaling, and `g9-kld` quality parity), see [`docs/benchmarks.md`](docs/benchmarks.md).

### Qwen3.8-27B (`UD-IQ3_XXS`) — 16 Folded Layers (`H=24, Hkv=4, d=256, rope=64`)

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Qwen3.8-27B Decode Speed](docs/charts/qwen38_decode.svg) | ![Qwen3.8-27B Prefill Speed](docs/charts/qwen38_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Qwen3.8-27B VRAM Usage](docs/charts/qwen38_vram.svg) | ![Qwen3.8-27B Needle Recall](docs/charts/qwen38_needle.svg) |

### Flint v1.1 (`UD-Q4_K_XL`) — 14 Full NoPE Layers (`H=32, Hkv=4, d=128`, learned `d_sink`)

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Flint Decode Speed](docs/charts/flint_decode.svg) | ![Flint Prefill Speed](docs/charts/flint_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Flint VRAM Usage](docs/charts/flint_vram.svg) | ![Flint Needle Recall](docs/charts/flint_needle.svg) |

### Muse-Glimmer-1.5-30B (`UD-IQ2_XXS`) — 13 Global NoPE Layers (`H=32, Hkv=2, d=128`)

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Muse-Glimmer Decode Speed](docs/charts/glimmer_decode.svg) | ![Muse-Glimmer Prefill Speed](docs/charts/glimmer_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Muse-Glimmer VRAM Usage](docs/charts/glimmer_vram.svg) | ![Muse-Glimmer Needle Recall](docs/charts/glimmer_needle.svg) |

### NemoChonk-Nano-95B-A7B (`UD-IQ2_XXS`) — 8 Indexed MQA Layers (`skip_radar=true`)

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![NemoChonk Decode Speed](docs/charts/nemochonk_decode.svg) | ![NemoChonk Prefill Speed](docs/charts/nemochonk_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![NemoChonk VRAM Usage](docs/charts/nemochonk_vram.svg) | ![NemoChonk Needle Recall](docs/charts/nemochonk_needle.svg) |

### Nemotron-Labs-Cascade-3-30B-A3B (`IQ4_NL`) — 6 NoPE Layers (`H=32, Hkv=2, d=128`)

| Decode Speed | Prefill Speed |
| :---: | :---: |
| ![Cascade-3 Decode Speed](docs/charts/cascade3_decode.svg) | ![Cascade-3 Prefill Speed](docs/charts/cascade3_prefill.svg) |

| VRAM Usage | Needle Recall |
| :---: | :---: |
| ![Cascade-3 VRAM Usage](docs/charts/cascade3_vram.svg) | ![Cascade-3 Needle Recall](docs/charts/cascade3_needle.svg) |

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
- [`docs/benchmarks.md`](docs/benchmarks.md) — full 16K–256K MI50 sweep measurement tables and `g9-kld` quality parity.
- [`docs/architecture.md`](docs/architecture.md) — math, ring/archive memory layout, crossover formula, and attributions.
- [`docs/integration-guide.md`](docs/integration-guide.md) — CMake, chunked prefill/decode, custom `Layout`, and C11 FFI guide.
- [`docs/extraction-plan.md`](docs/extraction-plan.md) — extraction architecture and task tracker.

## Attributions
Only concepts directly implemented in this library are attributed below (see [`docs/architecture.md`](docs/architecture.md) for mathematical details):

- **Coherence LLM v1.4 & Coherence Lattice** ([`project-89/coherence-llm`](https://github.com/project-89/coherence-llm), [`project-89/coherence-lattice`](https://github.com/project-89/coherence-lattice)) — reversible hot/cold KV split, pre-RoPE $M_{\text{IR}}$ subspace radar, Participation-Ratio adaptive page budget, and Stage-1.5 exact cold-token + coherent-pair pre-RoPE refinement.
- **PhaseAttn v3.0 / v6–v7** ([`jacksonjp0311-gif/phase-attn`](https://github.com/jacksonjp0311-gif/phase-attn)) — pre-RoPE carrier mean subtraction, 8-level (`phase_q3`) / 4-level (`phase_q2`) Gaussian Lloyd-Max quantization with LSQ scale refinement, asymmetric key-dominant rate allocation, and MMSE Cold-K Temperature Equalization ($1/(1 - D_3) \approx 1.0172$).
- **Flat Inference v7.1** ([`sfourdrinier/flat-inference`](https://github.com/sfourdrinier/flat-inference)) — order-32 Sylvester–Hadamard (`H32`) block rotation, log-normal within-sub-block variance spread bonus, and systematic PPS Horvitz–Thompson tail sampling with Philox4x32-10 (J. K. Salmon et al., SC 2011).
- **HorizonKV** ([`ashhart/HKV`](https://github.com/ashhart/HKV)) — opt-in zero-drop value moment residual collapsing pruned cold pages into virtual log-sum-exp splits.
- **RetrievalAttention / RetroInferV2** ([`microsoft/RetrievalAttention`](https://github.com/microsoft/RetrievalAttention)) — optional second-order diagonal key variance correction for pruned pages and fused sparse-attention dequantization.
- **StrideKV** ([`iPPLab/StrideKV`](https://github.com/iPPLab/StrideKV)) — periodic cold-page retrieval-stride reuse across decode steps.
- **FlashPrefill V2** ([arXiv:2608.19758](https://arxiv.org/abs/2608.19758)) — $O(M)$ 64-bin histogram block selection with edge pinning (`k_fold_v4_select_pages_prefill`) and zero-order mean-correction summary page over pruned cold blocks (`k_fold_v4_pack_pf_mean_summary`).
- **XAttention** (R. Xu et al., ICML 2025, [arXiv:2503.16428](https://arxiv.org/abs/2503.16428)) — exact unaveraged strided query probing across prefill chunks (`k_fold_v4_prep_q_prefill`, `PF_QGROUPS = 16`).
- **Prism** (ICML 2026, [arXiv:2602.08426](https://arxiv.org/abs/2602.08426)) — spectral RMS energy calibration ($\alpha_{\text{prism}}$) compensating for RoPE-masked dimensions in $M_{\text{IR}}$ prefill radar scoring.
- **SpargeAttn** (J. Zhang et al., ICML 2025, [arXiv:2502.18137](https://arxiv.org/abs/2502.18137)) & **SageAttention** (J. Zhang et al., ICLR 2025, [arXiv:2410.02367](https://arxiv.org/abs/2410.02367)) — intra-block variance protection and channel-wise mean-centered INT8 key centroids for `v_dot4_i32_i8` scoring.
- **SlimInfer** ([arXiv:2508.06447](https://arxiv.org/abs/2508.06447)) — opt-in Tier-3 $B=64$ dynamic block pruning (`slim_compact_blocks`, `PF_SLIM=1`) preserving prompt-start and final blocks plus top-scoring activation-energy blocks across downstream layers.
- **Lloyd-Max Scalar Quantization** (J. Max, 1960; S. Lloyd, 1982), **KIVI** (Z. Liu et al., ICML 2024), **StreamingLLM** (G. Xiao et al., ICLR 2024), and **FlashDecoding** (T. Dao et al., 2023) — optimal $\mathcal{N}(0, 1)$ centroids, per-channel K / per-token V layout, attention sinks + sliding hot window, and Split-K online softmax combine.
