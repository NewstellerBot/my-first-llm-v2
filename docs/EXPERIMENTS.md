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

### 1.4 Completed `full-v2` Pretraining Run vs v1 Baselines
`full-v2` trained to completion over **108h 52m** (`137,219` steps = `8.99B` tokens = `27.3×` active inference params, zero-copy `50%` ClimbMix / `30%` FineWeb-Edu / `20%` EAI-Code, `23,614 tok/s`).

**Training Progression (logged balanced 4.19M-token evals):**

| Step (Tokens) | Previous `full` (`100%` ClimbMix, `ctx=1024`) | `full-v2` `val_climbmix` (`50%` ClimbMix, `ctx=2048`) | `full-v2` `val_fineweb-edu` | `full-v2` `val_eai-code` | `full-v2` Combined `val_loss` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1,000 (65.5M) | `3.7557` | `3.7459` | `3.8436` | `3.4792` | `3.7218` |
| 7,000 (458.8M) | `3.4675` | `3.2779` (`-0.190`) | `3.3829` | `2.9227` | `3.2383` |
| 52,500 (3.44B) | `3.3798` *(52k)* | `3.1383` (`-0.242`) | `3.2433` | `2.7569` | `3.0934` |
| 96,500 (6.32B) | — | `2.9823` | `3.0918` | `2.5910` | `2.9368` |
| 116,000 (7.60B) | `3.0928` | `2.8827` (`-0.210`) | `2.9953` | `2.4787` | `2.8356` |
| **137,219 (8.99B)** | `2.7846` | **`2.6637`** (`-0.121`) | **`2.7786`** | **`2.2492`** | **`2.6152`** |

**Apples-to-Apples Final Validation Comparison (identical 2.1M-token evals across all domains):**

| Model | Total Tokens | `climbmix @ 1k` | `climbmix @ 2k` | `fineweb-edu` | `eai-code` | `code-mix` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` (`319M`, 100% ClimbMix, `ctx=1024`) | `9.0B` | `2.7937` | — | `2.9687` | `3.3124` | `3.1360` |
| `full-code` (`319M`, +1.1B CodeMix, `ctx=2048`) | `10.1B` | `2.8504` | `2.8011` | `2.9336` | `2.3931` | `2.5291` |
| **`full-v2` (`612M` / `329M-act`, `ctx=2048`)** | **`9.0B`** | **`2.7114`** | **`2.6637`** | **`2.7740`** | **`2.3423`** | **`2.4440`** |
| **Δ `full-v2` vs `full-code`** | `-1.1B` | **`-0.1390`** | **`-0.1374`** | **`-0.1596`** | **`-0.0508`** | **`-0.0851`** |

**Final `full-v2` Weight Audit & GPU Speed:**
- **mHC static `H_res`**: moved from `0.87` diagonal init to `mean diag = 0.732` (`min = 0.017`, `max = 0.990`, `mean off-diag = 0.089`).
- **Engram (layers 1 & 6)**: `out_norm = [34.13, 32.77]`, `table_std = [2.443, 2.901]`.
- **Health vs v1**: Unused special token embeddings stayed healthy (`30.9–33.4` vs `1e-28` collapse in v1), max RMSNorm gains stayed at `31–35` (half of v1's `61.7`), `head_bias = -20.10` (vs `-47.16`), and ReLU² dead MLP neurons were `24.1%` (`19,758 / 81,920`).
- **GPU `bs=1` decode speed (`infer.py`, `bf16/cudnn`)**: **`248.2 tok/s`** (`200` tokens in `0.81s`).

### 1.5 Post-Training & Verifiable Dr.GRPO RL on `full-v2` (`v2_rl_champion`)
Running `repair_weights.py` (preserving `climbmix` CE `2.5487 → 2.5478`) → `v2_sft_full_traces` (1,000 steps, `65.5M` tok, `ctx=2048`) → `v2_sft_warm` (250 steps, `16.4M` tok) → `v2_rl_champion` (150 steps unified `all_math` Dr.GRPO, `kl=0.08`, `format_bonus=0.0`):

| Stage / Checkpoint | SFT Val | PyMath L1–L4 (200) | HardMath L5–L7 (150) | GSM8K Full (1,319) | OpenCode (200) | ARC Avg (400) | LM Val (`climbmix @ 1k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v1 sft_full_traces` (`10.1B` base) | `1.1956` | `72.5%` | `2.7%` | `2.27%` (30/1319) | `37.5%` | `23.2%` | `3.0863` |
| **`v2_sft_full_traces`** (`9.0B` base) | **`1.1626`** | **`84.0%`** *(100% tool)* | — | — *(2.5% / 200)* | `34.0%` | **`28.0%`** | **`2.8601`** (`-0.226`) |
| `v2_sft_warm` (250-step cold-start) | `1.0430` *(best)* | — | `96.7%` (145/150) | — | — | — | — |
| `v1 rl_champion` (unified Dr.GRPO) | — | `100.0%` | `94.7%` (142/150) | `4.40%` (58/1319) | **`38.5%`** | `25.8%` | `3.2486` |
| **`v2_rl_champion`** (unified Dr.GRPO) | — | **`100.0%`** *(100% ok!)* | **`97.3%` (146/150; 50/50 L7!)** | **`4.93%` (65/1319; `4.65×` lift!)** | `34.5%` | **`27.5%`** *(Easy `31.0%`)* | **`2.9299`** (`-0.319`!) |

- **Causal tool lift on `v2_rl_champion` (full 1,319 GSM8K)**: `1.06%` (14/1,319, tool OFF) → **`4.93%`** (65/1,319, tool ON, **`4.65×`** lift, `89.0%` tool call rate, `93.0%` tool execution ok).
- **LM retention**: After full SFT + cold-start + 150 steps of Dr.GRPO, `v2_rl_champion` retained `climbmix @ 1k = 2.9299` — **`-0.319` nats better** than `v1 rl_champion` (`3.2486`), nearly matching v1's raw pretrained base (`2.8919`).

---

## Part 2 — Post-Training, Fast Inference & Verifiable RL Ablations (319M v1 Base)

Starting from a 319M 16K-extended base checkpoint (`20L × 8H × 1024W`), we ran weight surgery, 11 SFT ablations, KV-cache inference optimization, and Dr.GRPO/GRPO RL across four domains.

### 2.1 Overall Progression (v1)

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

### 2.3 Batched KV-Cache Inference (`scripts/infer.py`, RTX 4090 `bf16/cudnn`)

| Engine & Model | Batch Size | Context | Latency / Step | Throughput | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `generate.py` (319M v1, full recompute) | 1 | 2048 | `12.75 ms` | `78.4 tok/s` | `1.0×` |
| `infer.py` (319M v1, KV-cached) | 1 | 512 | **`2.05 ms`** | **`489 tok/s`** | **6.2× latency** |
| `infer.py` (319M v1, KV-cached) | 16 | 512 | `2.53 ms` | `6,329 tok/s` | `80.7×` |
| `infer.py` (319M v1, KV-cached) | 64 | 512 | `5.15 ms` | `12,435 tok/s` | `158.6×` |
| `infer.py` (319M v1, KV-cached) | 128 | 512 | `8.64 ms` | **`14,812 tok/s`** | **188.9× throughput** |
| `infer.py` (612M `full-v2`, `mHC(4)+Engram(128K)`) | 1 | 512 | `4.03 ms` | **`248.2 tok/s`** | **3.2× vs v1 uncached** |

### 2.4 Key RLVR Findings
1. **Preventing GRPO Length-Imbalance Collapse**: Summing `-adv * mask` over tokens without per-sequence normalization allowed 350-token failing rollouts to out-vote 100-token passing rollouts by 3.5× (positive `pg_loss` → NLL ascent → model collapse), while `/ std` amplified tiny `format_bonus` rewards by 40× on all-fail groups. Switching to **per-sequence token-mean normalization** + **Dr.GRPO centered advantages** (`r - mean`, no `/ std`) + `format_bonus = 0.0` completely eliminated collapse (`pg_loss = 0.0000`, `kl ~ 0.01–0.02`, `grad_norm ~ 0.13–0.25`).
2. **Causal Value of Live Python Execution on Full GSM8K (1,319 problems)**:
   - `v1 rl_gsm8k_pure`: `0.76%` (tool OFF) → **`3.49%`** (tool ON, **4.6×** lift, `93.5%` tool ok)
   - `v1 rl_champion`: `1.59%` (tool OFF) → **`4.40%`** (tool ON, **2.8×** lift, `97.6%` tool call rate)
   - `v2_rl_champion`: `1.06%` (tool OFF) → **`4.93%`** (tool ON, **4.65×** lift, `93.0%` tool ok)
3. **Long-Context Needle Retention (2K–16K)**: 4K-context SFT erased 16K needle recall (`70% → 0%`) while preserving 2K–8K (`60–90%`); tight-KL RL (`kl=0.08`) caused zero additional long-context decay. Retaining 16K through SFT requires mixing 5–10% packed 16K-length replay sequences.

### 2.5 Selected Verbatim Transcripts (`v2_rl_champion` & `v1 rl_champion`)
- **Arithmetic (`v2_rl_champion`)**:
  - User: `Compute: 234 / 23 + 2 - 2/sqrt(2)`
  - Assistant: `<|python_start|>234 / 23 + 2 - 2 / math.sqrt(2)<|python_end|><|output_start|>10.7596994811<|output_end|>The answer is 10.7597.\n#### 10.7597`
- **Nested Transcendentals (`v2_rl_champion`)**:
  - User: `Compute: (exp(2.5) + sqrt(17)) / (cos(1.2) + 3)`
  - Assistant: `<|python_start|>(math.exp(2.5) + math.sqrt(17)) / (math.cos(1.2) + 3)<|python_end|><|output_start|>4.84945409649<|output_end|>The answer is 4.8494.\n#### 4.8494`
- **Python Coding (`v2_rl_champion`)**:
  ```python
  def is_palindrome(s):
      s = ''.join(c for c in s if c.isalnum()).lower()
      return s == s[::-1]
  ```
- **Level 6 Modular Fibonacci (held-out)**:
  - User: `Let F(0) = 0, F(1) = 1, and F(n) = F(n - 1) + F(n - 2) for n >= 2. Compute F(34) mod 5807.`
  - Assistant executes a 4-line iterative modulo loop → `<|output_start|>413<|output_end|>` → `#### 413`
