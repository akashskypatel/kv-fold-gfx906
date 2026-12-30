# kv-fold-gfx906

Engine-agnostic, model-agnostic **Fold-KV v4.4** HIP kernel library tuned for **AMD Instinct MI50 (`gfx906` / Wave64)** with portable HIP fallbacks.

## What It Provides
- **Pre-RoPE 3-bit / asymmetric K3-V2 Lloyd-Max cold archive** (`10 x 3-bit` or `16 x 2-bit` codes per `uint32_t`, single-cycle `v_bfe_u32` extraction) with exact inverse-RoPE on ingest and on-the-fly forward-RoPE on decode.
- **Order-32 Sylvester–Hadamard (`H32`) block rotation** on all value dims and NoPE key dims (`[align32(rope_dims), d)`), cutting 3-bit quantization KLD by 27%–49% at ~1% decode overhead.
- **RoPE-invariant subspace ($M_{\text{IR}}$) 16-token centered INT8 radar** (`v_dot4_i32_i8`) with log-normal within-sub-block variance spread bonus.
- **Z-scored Participation-Ratio adaptive page budget** ($k_{\text{eff}} \in [k_{\min}, k_{\max}]$) + opt-in **Philox4x32-10 systematic PPS Horvitz–Thompson tail survey** + opt-in **zero-drop value moment residual**.
- **GQA-shared Split-K Wave64 FlashDecode** + **fused indexed MQA tile decode** for models with native sparse indexers.
- **Zero engine dependencies**: depends only on ROCm HIP runtime and C++17 STL, with pluggable `Allocator` / `LogFn`, explicit `Geometry` / `Config` structs, and a stable C11 ABI (`kvfold/kvfold_c.h`).

## Quick Build
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Override HIP architectures via `-DKVFOLD_HIP_ARCH=gfx906` (default: `gfx906`).

## Documentation
- [`docs/extraction-plan.md`](docs/extraction-plan.md) — extraction architecture and task tracker.
