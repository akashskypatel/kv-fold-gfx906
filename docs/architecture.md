# Fold-KV v4.4 Architecture & Mathematical Specification

`kv-fold-gfx906` implements a standalone, inference-engine-agnostic HIP runtime for **Fold-KV v4.4**, designed for long-context LLM decoding on AMD Instinct MI50 / Vega 20 (`gfx906`, Wave64, 32 GB HBM2) with portable HIP fallbacks for other targets.

For MI50 `16K → 256K` benchmark tables and `g9-kld` quality parity, see [`benchmarks.md`](benchmarks.md).

---

## 1. Memory Hierarchy (Ring + Cold Archive)

For a sequence of length $n_{\text{kv}}$ with sink budget $S$ (default $4$), page size $B = 64$, and hot window $W$ pages (default $W = 4$, $256$ tokens):

- **Hot FP16 Ring (`S + 1024 = 1028` rows/layer)**:
  - Stores exact FP16 sinks $[0, S)$ and the recent hot tail $[S + M B, n_{\text{kv}})$ via power-of-2 ring indexing:
    $$\text{slot}(p) = \begin{cases} p & p < S \\ S + ((p - S) \bmod 1024) & p \ge S \end{cases}$$
- **Cold Archive ($M = \max(0, \lceil (n_{\text{kv}} - S)/B \rceil - W)$ pages/layer)**:
  - **Pre-RoPE Keys (`K`)**: Inverse-RoPE'd on ingest, optionally `H32`-rotated on unrotated NoPE dimensions $[d_r, d_h)$, quantized per-page per-channel using 3-bit Gaussian Lloyd-Max centroids (`10 x 3b` per `uint32_t`, FP16 mean $\mu_{c,j}$ and std $\sigma_{c,j}$). Forward-RoPE is re-applied on the fly during decode, along with **MMSE Cold-K Temperature Equalization** (`cold_k_gain = 1.0172 = 1 / (1 - D_3)` with 3-bit Gaussian Lloyd-Max distortion $D_3 = 0.0169$) applied only to cold dequantized keys in `k_fold_v4_decode_split` and `k_fold_v4_indexed_mqa_tiles` to compensate for quantization variance shrinkage against exact FP16 hot keys.
  - **Values (`V`)**: Optionally `H32`-rotated in 32-dim blocks, quantized per-token per-32-element group using 3-bit (`10 x 3b`) or asymmetric 2-bit (`16 x 2b`, `v2bit=true`) Gaussian Lloyd-Max centroids with a 1-step LSQ scale refinement.
- **1-Layer Shared Linear Prefill Scratch**:
  - During chunked prefill (`wait_prefill_ingest` -> write new chunk -> `materialize_sparse_prefill` / `materialize_prefill` -> `ingest_prefill` -> engine FP16 prefill attention), only a single layer's linear FP16 `[max_ctx, Hkv, 2, d]` buffer is needed across the entire model.
  - With `use_sparse_pf=true` (enabled by default), `materialize_sparse_prefill` extracts up to `PF_QGROUPS = 16` XAttention exact unaveraged strided pre-RoPE $M_{\text{IR}}$ INT8 query probes per chunk with Prism spectral RMS energy calibration ($\alpha_{\text{prism}} = \operatorname{clamp}(\sqrt{\|q\|^2 / \|q_{\text{IR}}\|^2}, 1.0, 2.5)$), scores all $M$ cold pages via bath-centered `v_dot4_i32_i8` + intra-block variance protection, selects the top `pf_k` (default `48`) cold pages in $O(M)$ via a 64-bin histogram with prompt-start (`0`) and local-boundary (`M-2, M-1`) pinning, and appends a FlashPrefill V2 zero-order mean-correction summary page (up to `64` temporal-bucket mean K/V tokens covering all unselected cold pages) to compact `[Sinks | Top-pf_k Cold Pages | Mean Summary | Hot Tail | New Chunk]` into `[0 .. n_sparse + nt - 1]`. It falls back transparently to dense `materialize_prefill` whenever `use_sparse_pf=false`, $M \le \text{pf\_k}$, `skip_radar=true`, or `n_sparse + nt > pbase` (guaranteeing disjoint compaction so `[pbase .. pbase + nt - 1]` stays intact for hot-ring copies).
  - When `use_async_ingest=true` (default), `ingest_prefill` dispatches cold-page quantization (`k_fold_v4_pack_batch`) and hot-ring updates (`k_fold_v4_copy_lin_to_hot`) onto a per-device non-blocking side HIP stream synchronized via `hipEventDisableTiming` events, overlapping KV packing with prefill attention. `wait_prefill_ingest(stream)` (and all read/decode entry points) emit a GPU-side `hipStreamWaitEvent` before the shared scratch is reused.

### Memory Crossover Formula

Total VRAM across $L$ folded layers at `max_ctx`:
$$V_{\text{fold}}(L, \text{ctx}) = L \cdot \min(\text{ctx}, S + 1024) \cdot R_{\text{f16}} + \text{ctx} \cdot R_{\text{f16}} + L \cdot A_{\text{layer}}(\text{ctx})$$
where $R_{\text{f16}} = 4 H_{\text{kv}} d$ bytes/token/layer and $A_{\text{layer}}$ is computed exactly by `kvfold::estimate_layer_archive_bytes()`. `kvfold::should_enable()` compares $V_{\text{fold}}$ directly against any host engine's baseline KV format (`baseline_bytes_per_tok_per_layer`).

---

## 2. Sub-Block $M_{\text{IR}}$ Radar & Adaptive Page Selection

1. **RoPE-Invariant Subspace ($M_{\text{IR}}$)**:
   $$I = \{ i < d_r / 2 : \theta_i (B - 1) < \pi / 2 \}, \qquad M_{\text{IR}} = I \cup (I + d_r/2) \cup [d_r, d_h)$$
2. **Centered 16-Token Sub-Block Radar**:
   - Each 64-token page is split into 4 sub-blocks of 16 tokens. On ingest, pre-RoPE keys projected onto $M_{\text{IR}}$ are mean-direction/norm summarized, centered against the per-KV-head calibration baseline $\mu_h$ (estimated from up to the first 64 pages), and quantized to symmetric INT8.
   - At decode time, `k_fold_v4_score_pages` scores every cold page with `v_dot4_i32_i8` (`sdot4`) across all $G$ query heads in the GQA group.
3. **Log-Normal Within-Sub-Block Spread Bonus (`use_spread=true`)**:
   - Each sub-block records its isotropic variance $v_{\text{sb}} = \max(\overline{\|x\|^2} - \|\bar{x}\|^2, 0) / |M_{\text{IR}}|$.
   - Radar adds $\min(\tfrac{1}{2} a^2 \|q_{\text{IR}}\|^2 v_{\text{sb}}, 4.0) / a$ (where $a = \text{attn\_scale}$), preventing high-variance needle pages from being under-scored by their mean.
4. **Stage-1.5 Exact Cold-Token + Coherent-Pair Pre-RoPE Refinement (`k_fold_v4_refine_s15`, `s15_k=24`, `s15_pair_weight=0.50`)**:
   - Before PR selection, when $M > k_{\max}$ and `s15_k > 0`, `k_fold_v4_refine_s15` reranks the top $\min(M, \text{s15\_k})$ Stage-1 radar candidates by scanning their exact dequantized 3-bit pre-RoPE $M_{\text{IR}}$ keys across all 64 tokens per page and computing $\max_{t}\!\left(\max(s_t,\; w_{\text{pair}} (s_t + s_{t+1}))\right)$ (where $w_{\text{pair}} = \text{s15\_pair\_weight}$, default `0.50`). This sharpens retrieval of multi-token needles whose mean sub-block radar score is diluted by surrounding filler tokens.
5. **Z-Scored Participation-Ratio Budget (`k_fold_v4_select_pages`)**:
   - Top-$K$ page scores are z-scored ($z_r = (s_r - \bar{s}) / \sigma_s$), converted to softmax weights $p_r \propto \exp((z_r - z_0)/\tau)$, and mapped to an adaptive unfold count:
     $$k_{\text{eff}} = \text{clamp}\!\left(\lceil \gamma / \sum_r p_r^2 \rceil,\; k_{\min},\; k_{\max}\right)$$
6. **Opt-In Systematic PPS Horvitz–Thompson Tail Survey (`ht_tail > 0`)**:
   - Draws $r_{\text{tail}} \le 8$ additional distinct unopened pages using deterministic Philox4x32-10 systematic probability-proportional-to-size (PPS) sampling with defensively floored, capped inclusion probabilities $\pi_j \in (0, 1]$, adding logit offset $\delta_j = -\log \pi_j$ during decode.

---

## 3. Orthogonal `H32` Rotation (`use_h32=true`)

The normalized order-32 Sylvester–Hadamard matrix
$$H_{32} = 2^{-5/2} H_2^{\otimes 5}, \qquad H_{32}^\top = H_{32}, \qquad H_{32}^2 = I_{32}$$
is implemented in 5 register-only `__shfl_xor` butterflies (`kvfold::h32`) with zero shared memory. Because $H_{32}$ is orthogonal and involutory:
- Values `V` are rotated into the `H32` domain on pack and rotated back **once per split accumulator** at the end of `k_fold_v4_decode_split` / `k_fold_v4_indexed_mqa_tiles` (linearity of weighted sums).
- Unrotated NoPE key dimensions $[d_r, d_h)$ are rotated on pack, and the query's NoPE slice is rotated once when loaded into LDS (`(H q)^\top (H k) = q^\top k`), avoiding any per-token inverse transform on keys.

---

## 4. GFX906 (MI50) Hardware Optimizations

- **`-ffp-contract=off`** on `src/fold_kv_cache.hip` to prevent FMA contraction drift across decode splits.
- **`v_bfe_u32`** (`__builtin_amdgcn_ubfe`) for single-cycle 3-bit and 2-bit code unpacking.
- **`v_dot4_i32_i8`** (`__builtin_amdgcn_sdot4`) for 4-way INT8 radar scoring (packing 2 sub-blocks per Wave64 when $d \le 128$).
- **Wave64 DPP & `ds_swizzle`** (`mov_dpp`, `ds_swizzle`) for low-latency butterfly reductions.
- **Zero-copy `indexed_mqa_decode`**: for NoPE models with their own sparse token indexer (`skip_radar=true`), decodes directly over hot FP16 + cold Lloyd-Max K/V in registers without a `gather_kv` round-trip.

---

## 5. Technical Attributions

Only concepts directly implemented in this repository are attributed here:

- **Gaussian Lloyd-Max 3-bit / 2-bit quantization & MMSE Cold-K Temperature Equalization**: J. Max (1960), *"Quantizing for Minimum Distortion"*, IRE Trans. Info. Theory; pre-RoPE Gaussian Lloyd-Max KV codebook (`phase_q3` / `phase_q2`) and MMSE cold-key logit gain $1/(1 - D_3) \approx 1.0172$ from PhaseAttn v6/v7 (`jacksonjp0311-gif/phase-attn`).
- **Pre-RoPE $M_{\text{IR}}$ radar, Participation-Ratio adaptive budget, and Stage-1.5 exact cold-token + coherent-pair refinement**: inspired by Coherence LLM v1.4 (`project-89/coherence-llm`).
- **Per-channel Keys / Per-token Values KV layout**: Z. Liu et al. (2024), *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*.
- **Attention sinks + sliding hot window**: G. Xiao et al. (2024), *Efficient Streaming Language Models with Attention Sinks* (StreamingLLM).
- **Order-32 Hadamard block rotation (`H32`), log-normal sub-block variance radar bonus, and systematic PPS Horvitz–Thompson tail sampling with Philox4x32-10**: inspired by *Flat Inference* (`H32`, log-normal cluster spread, and systematic PPS HT estimators); Philox4x32-10 counter-based PRNG from J. K. Salmon et al. (SC 2011).
