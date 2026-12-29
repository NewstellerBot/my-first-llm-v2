# Experimental Lab Report

All experiments below were run on a single **NVIDIA RTX 4090 (24 GB)** using pure JAX (`bfloat16` + `cudnn` flash attention).

---

## Part 1 — Frontier Pretraining v2 (`mHC + Engram + MTP`)

### 1.1 Controlled `tiny` Architecture Tournament
- **Model base**: `6L × 3H × 384W`, `ctx=1024`, `bs=16 × acc=4` (`65,536 tok/step`), `2,000` steps (`131.1M` tokens).
- **Dataset**: Balanced 3-domain mixture (`50%` ClimbMix + `25%` FineWeb-Edu + `25%` EAI-Code); `val_loss` is pure **1-token next-token cross-entropy** across `4.2M` tokens from each domain (MTP loss excluded).

| Run | Architecture | Params | Final `val_loss` | Δ vs Base | ClimbMix / FineWeb / Code | `tok/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `a0_baseline` | 1-stream baseline | 35.8M | `3.7032` | `0.0000` | `3.7769 / 3.8926 / 3.4469` | `309,166` |
| `a1_mhc4` | `mHC(4)` | 36.3M | `3.6702` | `-0.0330` | `3.7432 / 3.8591 / 3.4133` | `198,196` |
| `a2_engram32k` | `Engram(32K)` | 61.9M | `3.6627` | `-0.0405` | `3.7343 / 3.8520 / 3.4105` | `295,265` (-4.5%) |
| `a3_mtp2` | `MTP(2, w=0.3)` | 37.9M | `3.6927` | `-0.0105` | `3.7663 / 3.8818 / 3.4355` | `185,091` |
| `a5_mhc2_engram32k_mtp2` | `mHC(2) + Engram(32K) + MTP(2)` | 64.0M | `3.6126` | `-0.0906` | `3.6835 / 3.8004 / 3.3629` | `154,394` |
| `a4_mhc4_engram32k_mtp2` | `mHC(4) + Engram(32K) + MTP(2)` | 64.4M | `3.6018` | **`-0.1014`** | `3.6722 / 3.7912 / 3.3526` | `133,333` |

Individual gains sum to `-0.0840` (`-0.0330 - 0.0405 - 0.0105`), while combining all three reached **`-0.1014`** (+21% super-additive synergy across every domain).

### 1.2 Hyperparameter & Engram Scaling Sweep (`tiny`, 2,000 steps)
Adding unrolled log-space Sinkhorn-Knopp (`12` iters) and lowering `MHC_RES_OFF_DIAG` from `-8.0` (which trapped `H_res` near identity) to `-3.0` (`~0.87` initial diagonal):

| Run | Variant | Params | Final `val_loss` | Δ vs Base | Final `grad_norm` | `tok/s` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `h1_resoff3_m4` | `a4` + unrolled Sinkhorn + `off_diag=-3.0` | 64.4M | `3.6014` | `-0.1018` | `1.63` | `145,239` (+9%) |
| **`h2_engram64k_m4`** | **`mHC(4) + Engram(64K) + MTP(2, w=0.3)`** | **89.6M** | **`3.5902`** | **`-0.1130`** | **`1.34`** | **`144,609` (-0.4%)** |
| `h3_lr_high_calm_vec` | `mat_lr=0.035, vec_lr=0.008, head_lr=0.005` | 64.4M | `3.6177` | `-0.0855` | `2.64` *(spike `11.97`)* | `144,495` |
| `h4_low_wd_mtp05` | `muon_wd=0.02, mtp_w=0.5` | 64.4M | `3.6019` | `-0.1013` | `1.65` | `145,137` |
| `h5_resoff3_m2_e64k` | `mHC(2) + Engram(64K) + MTP(2, w=0.3)` | 89.2M | `3.6057` | `-0.0975` | `1.20` | `162,427` (+12%) |

### 1.3 Full-Scale RTX 4090 Benchmarks (`20L × 8H × 1024W`, `65,536 tok/step`)
Replacing broadcasted `h_res[..., None] * x[..., None, :, :]` with `jnp.matmul(h_res, x)` eliminated a ~10 GiB 5D intermediate tensor in `keep` mode, allowing `20L × 1024W` + `mHC(4)` + `Engram(128K)` + `MTP(2)` to train in `keep` mode at `XLA_PYTHON_CLIENT_MEM_FRACTION=0.90`:

| Config | Total Params | Active Infer Params | Context | Mode | `tok/s` | 9B ETA |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `m4_e64k_m2_ctx1024` | `478.2M` | `329.3M` | `1024` | `keep` (`bs=4, acc=16`) | `24,419` | `102.4h` |
| `m4_e64k_m2_ctx2048` | `478.2M` | `329.3M` | `2048` | `keep` (`bs=2, acc=16`) | `23,660` | `105.7h` |
| `m4_e128k_m2_ctx1024` | `612.4M` | `329.3M` | `1024` | `keep` (`bs=4, acc=16`) | `24,433` | `102.3h` |
| **`m4_e128k_m2_ctx2048`** | **`612.4M`** | **`329.3M`** | **`2048`** | **`keep` (`bs=2, acc=16`)** | **`23,609`** | **`105.9h`** |
| `m2_e128k_m2_ctx2048` | `609.1M` | `327.0M` | `2048` | `keep` (`bs=2, acc=16`) | `27,708` | `90.2h` |
| `m4_e64k_m2_ctx2048` | `478.2M` | `329.3M` | `2048` | `recompute` (`bs=4, acc=8`) | `20,888` | `119.7h` |

### 1.4 Live `full-v2` Progression vs Previous `full` Baseline
`full-v2` trains on `8.99B` tokens (`27.3×` active inference params, `50%` ClimbMix / `30%` FineWeb-Edu / `20%` EAI-Code):

| Step (Tokens) | Previous `full` (`100%` ClimbMix, `ctx=1024`) | `full-v2` `val_climbmix` (`50%` ClimbMix, `ctx=2048`) | `full-v2` `val_fineweb-edu` | `full-v2` `val_eai-code` | `full-v2` Combined `val_loss` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1,000 (65.5M) | `3.7557` | `3.7459` | `3.8436` | `3.4792` | `3.7218` |
| 5,000 (327.7M) | `3.4877` | `3.3081` | `3.4128` | `2.9556` | `3.2689` |
| 7,000 (458.8M) | `3.4675` | `3.2779` (`-0.190`) | `3.3829` | `2.9227` | `3.2383` |
| 52,500 (3.44B) | `3.3798` *(52k)* | `3.1383` (`-0.242`) | `3.2433` | `2.7569` | `3.0934` |
| 64,500 (4.23B) | — | `3.0917` | `3.1992` | `2.7127` | `3.0480` |

Inspection of the step 52,000 checkpoint confirmed healthy utilization of both new modules:
- **mHC static `H_res`**: moved from `0.87` diagonal init to `mean diag = 0.757` (`min = 0.039`, `max = 0.992`, `mean off-diag = 0.081`).
- **Engram (layers 1 & 6)**: output projection norms grew from `0.0` to `[85.82, 85.61]` (`table_std = [2.09, 2.38]`).

---

## Part 2 — Post-Training, Fast Inference & Verifiable RL (319M v1 Base)

Starting from a 319M 16K-extended base checkpoint (`20L × 8H × 1024W`), we ran weight surgery, 11 SFT ablations, KV-cache inference optimization, and Dr.GRPO/GRPO RL across four domains.

### 2.1 Overall Progression

| Stage / Checkpoint | PyMath L1–L4 (200) | HardMath L5–L7 (150) | GSM8K Full (1,319) | OpenCode (200) | ARC Avg (400) | LM Val (Climb / Code) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base-16k-repaired` | 0.0% | 2.7% | — *(0.0% / 200)* | — *(0.0% / 50)* | 19.5% | **2.8919 / 2.3519** |
| `sft_claude5` (best pure Code SFT) | 0.0% | — | — *(5.5% / 200)* | **42.5%** (85/200) | 26.0% | 3.2519 / 2.7887 |
| `sft_full_traces` (4K + traces + 5% replay) | 72.5% | 2.7% | 2.27% (30/1319) | 37.5% (75/200) | 23.2% | **3.0863 / 2.5862** |
| `rl_arith_zeroshot` *(0% → 100% zero-shot!)* | **100.0%** | — | — *(2.0% / 200)* | — *(35.0% / 100)* | **27.0%** | 3.2609 / 2.8398 |
| `rl_arith_clean` (`kl=0.08`, 60 steps) | **100.0%** | 3.3% | — *(1.5% / 200)* | 37.5% (75/200) | **27.0%** | 3.0985 / 2.6042 |
| `rl_arith_pure_outcome` (`fbonus=0.0`, `kl=0.08`) | **100.0%** | — | 3.79% (50/1319) | — *(29.0% / 100)* | 26.8% | 3.0956 / 2.5913 |
| `rl_gsm8k_pure` (pure GSM8K Dr.GRPO) | 96.5% | — | 3.49% (46/1319) | 30.5% (61/200) | 25.0% | 3.1304 / 2.6304 |
| `sft_reasoning_warm` (cold-start SFT, 16.4M tok) | 91.5% | **96.7%** | 4.32% (57/1319) | 40.0% (80/200) | 25.5% | 3.2841 / 2.7682 |
| **`rl_champion`** (unified multi-task Dr.GRPO) | **100.0%** | 94.7% | **4.40%** (58/1319) | 38.5% (77/200) | 25.8% | 3.2486 / 2.7388 |

### 2.2 Weight Repair (`scripts/repair_weights.py`)
Reinitializing 15 decayed special tokens (`~1e-28` embedding norm, `-47.16` head bias), folding extreme `mlp_gain` (`61.7`), and reviving dead ReLU² neurons preserved LM val loss to `0.0001` (`2.8813` vs `2.8813`) while improving downstream SFT at identical `0.15×` LR:
- SFT val loss: `1.1327` vs `1.1425` (unrepaired)
- Final `grad_norm`: `0.719` vs `1.027` (**-30%** gradient noise)
- LM catastrophic forgetting: `3.293 / 2.807` vs `3.426 / 3.063` (**-0.133 / -0.256** nats less forgetting)

### 2.3 Batched KV-Cache Inference (`scripts/infer.py`, 319M, RTX 4090 `bf16/cudnn`)

| Engine | Batch Size | Context | Latency / Step | Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `generate.py` (full recompute) | 1 | 2048 | `12.75 ms` | `78.4 tok/s` | `1.0×` |
| `infer.py` (KV-cached) | 1 | 512 | **`2.05 ms`** | **`489 tok/s`** | **6.2× latency** |
| `infer.py` (KV-cached) | 16 | 512 | `2.53 ms` | `6,329 tok/s` | `80.7×` |
| `infer.py` (KV-cached) | 64 | 512 | `5.15 ms` | `12,435 tok/s` | `158.6×` |
| `infer.py` (KV-cached) | 128 | 512 | `8.64 ms` | **`14,812 tok/s`** | **188.9× throughput** |

### 2.4 Key RLVR Findings
1. **Preventing GRPO Length-Imbalance Collapse**: Summing `-adv * mask` over tokens without per-sequence normalization allowed 350-token failing rollouts to out-vote 100-token passing rollouts by 3.5× (positive `pg_loss` → NLL ascent → model collapse), while `/ std` amplified tiny `format_bonus` rewards by 40× on all-fail groups. Switching to **per-sequence token-mean normalization** + **Dr.GRPO centered advantages** (`r - mean`, no `/ std`) + `format_bonus = 0.0` completely eliminated collapse (`pg_loss = 0.0000`, `kl ~ 0.02`, `grad_norm ~ 0.13`).
2. **Causal Value of Live Python Execution on Full GSM8K (1,319 problems)**:
   - `rl_gsm8k_pure`: `0.76%` (tool OFF) → **`3.49%`** (tool ON, **4.6×** lift, `93.5%` tool execution OK)
   - `rl_champion`: `1.59%` (tool OFF) → **`4.40%`** (tool ON, **2.8×** lift, `97.6%` tool call rate)
3. **Long-Context Needle Retention (2K–16K)**: 4K-context SFT erased 16K needle recall (`70% → 0%`) while preserving 2K–8K (`60–90%`); tight-KL RL (`kl=0.08`) caused zero additional long-context decay. Retaining 16K through SFT requires mixing 5–10% packed 16K-length replay sequences.

### 2.5 Selected Verbatim Transcripts (`rl_champion`)
- **Arithmetic**:
  - User: `Compute: 234 / 23 + 2 - 2/sqrt(2)`
  - Assistant: `<|python_start|>234 / 23 + 2 - 2 / math.sqrt(2)<|python_end|><|output_start|>10.7596994811<|output_end|>The answer is 10.7596994811.\n#### 10.7596994811`
- **Level 6 Modular Fibonacci (held-out)**:
  - User: `Let F(0) = 0, F(1) = 1, and F(n) = F(n - 1) + F(n - 2) for n >= 2. Compute F(34) mod 5807.`
  - Assistant executes a 4-line iterative modulo loop → `<|output_start|>413<|output_end|>` → `#### 413`
- **Multi-Step GSM8K Tool Use**:
  - User: `James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?`
  - Assistant: `He runs 3*60=<|python_start|>3*60<|python_end|><|output_start|>180<|output_end|>180 meters a week\nThat means he runs 180*3=<|python_start|>180*3<|python_end|><|output_start|>540<|output_end|>540 meters a week\n#### 540`
