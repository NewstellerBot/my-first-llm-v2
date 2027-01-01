# my-first-llm-v2

An end-to-end **from-scratch LLM** built in **pure JAX + Python stdlib** (only 5 dependencies: `jax`, `numpy`, `matplotlib`, `pyarrow`, `regex`) trained and post-trained on a single **RTX 4090 (24 GB)**.

It covers the entire modern frontier stack from BPE tokenizer training to live tool-calling web chat:

1. **Frontier Pretraining Architecture (`scripts/model.py`, `scripts/train.py`)**
   - **DeepSeek mHC** *(Manifold-Constrained Hyper-Connections, arXiv:2512.24880)* — `n`-stream residual routing projected onto the Birkhoff polytope via unrolled, checkpointed log-space Sinkhorn-Knopp (`12` iters) with `matmul` stream mixing.
   - **DeepSeek Engram N-Gram Conditional Memory** — NFKC+lowercase canonical vocabulary compression (`32,768 → 22,749` canonical IDs, keeping special tokens distinct), 8-head causal bigram + trigram Murmur-avalanche hashing injected at layers `(1, L // 3)`, context-gated residual write, and zero-init output projection (`+268M` sparse lookup capacity for `<0.5%` FLOP/throughput cost).
   - **DeepSeek-V3 Sequential Multi-Token Prediction (MTP)** — horizon-`k` training heads sharing `embedding` and `head` with zero inference overhead.
   - **Muon + AdamW Optimizer (`scripts/optim.py`)** — Newton-Schulz orthogonalized Muon for 2D trunk/Engram-projection/MTP matrices; AdamW for embeddings, output head, sparse Engram tables, mHC routers, and 1D gains/biases.
   - **Zero-Copy Multi-Source Weighted Streaming** — memmaps multiple `.bin` corpora directly with smooth weighted round-robin, phase-shifted multi-epoch wrapping, per-source validation logging, and bit-exact (`0.00e+00`) checkpoint resume.
2. **Weight Surgery & Masked SFT (`scripts/repair_weights.py`, `scripts/prepare_sft.py`, `scripts/sft.py`)**
   - Weight-space repair for unused special tokens, dead ReLU² MLP neurons, and extreme RMSNorm gains (works across both v1 1-stream and v2 mHC + Engram + MTP models).
   - Assistant-only loss-masked SFT packing (`SmolTalk`, `GSM8K`, `ARC`, `CodeAct`, `OpenCodeInstruct`, `OpenTraces`, `OpenThoughts`, procedural Python-tool math, and pretraining replay).
3. **Verifiable RL (`scripts/rl_grpo.py`, `scripts/rl_code.py`, `scripts/math_env.py`, `scripts/hard_math_env.py`)**
   - **Dr.GRPO / GRPO** with per-sequence token-mean normalization (preventing length-imbalanced NLL collapse), centered advantages, tight KL anchoring, live in-loop Python tool execution, and isolated 16-worker unit-test sandboxing.
4. **Fast Batched KV-Cache Inference & Web Chat (`scripts/infer.py`, `scripts/chat.py`, `scripts/chat_ui.html`)**
   - `jax.lax.fori_loop` KV-cached engine with buffer donation, full mHC + Engram support, and an AST-whitelisted Python sandbox (**489 tok/s** `bs=1` / **14,812 tok/s** `bs=128` on 319M v1; **248 tok/s** `bs=1` on 612M `mHC(4)+Engram(128K)` v2).
   - Zero-dependency streaming web chat UI (desktop + mobile bottom-sheet controls, checkpoint switcher, live tool-execution cards).
5. **Live Terminal Observability (`scripts/plot.py`)**
   - Live training dashboard rendered directly inside terminals supporting the Kitty graphics protocol (e.g., `rex`, Kitty, Ghostty).

---

## Headline Results (Single RTX 4090)

### 1. Completed Frontier Pretraining v2 (`mHC(4) + Engram(128K) + MTP(2)`)
- **Controlled `tiny` ablation (131.1M mixed tokens, pure 1-token `val_loss`)**: `baseline` `3.7032` → `+ mHC(4)` `3.6702` → `+ Engram(32K)` `3.6627` → **`mHC(4) + Engram(64K) + MTP(2)` `3.5902`** (**`-0.1130` nats**, super-additive synergy across all 3 domains).
- **Completed `full-v2` (108.9h, 137,219 steps / `8.99B` tokens, `612.4M` total / `329.3M` active params, native `ctx=2048`, zero-copy `50/30/20` ClimbMix / FineWeb-Edu / EAI-Code, `23,614 tok/s`)** — beats both v1 `full` (`9.0B`) and `full-code` (`10.1B`) on **every single domain** (apples-to-apples 2.1M-token evals):

| Model | Tokens | `climbmix @ 1k` | `climbmix @ 2k` | `fineweb-edu` | `eai-code` | `code-mix` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` (`319M`, 100% ClimbMix) | `9.0B` | `2.7937` | — | `2.9687` | `3.3124` | `3.1360` |
| `full-code` (`319M`, +1.1B CodeMix) | `10.1B` | `2.8504` | `2.8011` | `2.9336` | `2.3931` | `2.5291` |
| **`full-v2` (`612M` / `329M-act`)** | **`9.0B`** | **`2.7114`** | **`2.6637`** | **`2.7740`** | **`2.3423`** | **`2.4440`** |

### 2. Post-Training & Verifiable Dr.GRPO RL (`v2_rl_champion` vs `v1 rl_champion`)
Applying `repair_weights.py` → masked SFT (`ds_full_traces` + reasoning cold-start) → 150-step unified `all_math` Dr.GRPO (`kl=0.08`, `format_bonus=0.0`):

| Benchmark | `v1 rl_champion` (`319M`, `10.1B` pretrain) | **`v2_rl_champion` (`full-v2`, `9.0B` pretrain)** |
| :--- | :---: | :---: |
| **PyMath L1–L4 (200)** | `100.0%` *(also `0%→100%` zero-shot RL)* | **`100.0%` (200/200, 100% tool ok)** |
| **HardMath L5–L7 (150)** | `94.7%` (142/150) | **`97.3%` (146/150; `50/50` on L7!)** |
| **GSM8K Full (1,319)** | `4.40%` (58/1,319; `2.8×` tool lift) | **`4.93%` (65/1,319; `4.65×` tool lift, `93%` tool ok)** |
| **ARC Avg (400)** | `25.8%` | **`27.5%`** *(Easy `31.0%`)* |
| **OpenCodeInstruct (200)** | **`38.5%`** (`42.5%` pure code SFT) | `34.5%` *(no extra `full-code` tail pass)* |
| **ClimbMix LM Val (`@1k`)** | `3.2486` | **`2.9299` (`-0.319` nats less forgetting!)** |

- **Inference speedup**: `78.4 tok/s` (`generate.py`) → **`489 tok/s`** (`bs=1`, **6.2×** latency) and **`14,812 tok/s`** (`bs=128`, **189×** throughput) on 319M v1; **`248.2 tok/s`** (`bs=1`) on 612M `mHC(4)+Engram(128K)` v2.

See **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** for full tables, ablations, weight-health audits, failure-mode postmortems, and verbatim model transcripts.

---

## Architecture Overview

```mermaid
flowchart TB
    Tok["Input Token IDs (B, T)"] --> Emb["Token Embedding + RMSNorm Gain"]
    Tok --> Canon["NFKC+Lower Canonical Map (32,768 → 22,749)"]
    Canon --> Hash["8-Head Causal Bigram+Trigram Murmur Hash"]
    Emb --> Broadcast["Broadcast to n=4 Residual Streams (B, T, 4, W)"]
    Broadcast --> L0["Block 0: mHC(4) Attn + mHC(4) MLP (ReLU²)"]
    L0 --> E1["Layer 1: Engram(128K) Lookup + Context Gate"]
    Hash --> E1
    E1 --> L1["Blocks 1..5: mHC(4) Attn (RoPE + QK-Norm) + MLP"]
    L1 --> E6["Layer 6: Engram(128K) Lookup + Context Gate"]
    Hash --> E6
    E6 --> L6["Blocks 6..19: mHC(4) Attn + mHC(4) MLP"]
    L6 --> Mean["Stream Average → Final RMSNorm → Shared LM Head"]
    Mean --> MainLoss["Main Next-Token Loss (t+1)"]
    Mean --> MTP["Sequential MTP Block (train-only): Concat(h, Emb(t+1)) → Shared LM Head"]
    MTP --> MTPLoss["0.3 × MTP Loss (t+2)"]
```

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `scripts/bpe.py`, `train_tokenizer.py` | Byte-level BPE tokenizer training and encoding/decoding (32,768 vocab + 16 special chat/tool/think tokens) |
| `scripts/tokenize_data.py`, `mix_tokens.py` | Parallel Parquet → `uint16` token binary packer and offline document mixer |
| `scripts/model.py` | Transformer with QK-Norm, RoPE, ReLU², DeepSeek mHC, DeepSeek Engram, and DeepSeek-V3 sequential MTP |
| `scripts/optim.py` | Muon (Newton-Schulz orthogonalization) + AdamW |
| `scripts/train.py` | Pretraining loop with zero-copy multi-source weighted streaming, MTP loss, and atomic checkpoint/resume |
| `scripts/plot.py` | Live Kitty-graphics terminal chart (`--watch`) and static PNG export (`--png`) |
| `scripts/infer.py` | Batched KV-cached JAX inference engine (mHC + Engram compatible) with AST-whitelisted Python tool sandbox |
| `scripts/generate.py` | Minimal reference single-sequence generator |
| `scripts/repair_weights.py` | Weight-space surgery: revive dead MLP neurons, re-init unused special tokens, fold extreme RMSNorm gains |
| `scripts/prepare_sft.py`, `sft.py` | Assistant-only loss-masked SFT dataset packer and trainer |
| `scripts/math_env.py`, `hard_math_env.py` | Procedural L1–L4 arithmetic and L5–L7 programmatic Python-math RL environments + chat formatting |
| `scripts/rl_grpo.py`, `rl_code.py` | Dr.GRPO / GRPO verifier RL trainers for math tool-use and unit-tested Python coding |
| `scripts/eval_sft.py` | Multi-benchmark evaluator (PyMath, HardMath, GSM8K, ARC, OpenCodeInstruct, LM val loss) |
| `scripts/chat.py`, `chat_ui.html` | Streaming HTTP web chat server & responsive dark-mode UI with live Python tool execution |
| `dvc.yaml` | Reproducible data download, tokenization, and pretraining stages (`tiny`, `full`, `code-pass`, `full-v2`) |
| `CLAUDE.md` | Project coding conventions (all CLI flags required, fail-fast validation, named constants, one-line comments) |
| `docs/EXPERIMENTS.md` | Full pretraining, SFT, RL, and inference experimental lab report |

---

## Quickstart

### 1. Environment Setup
Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/) (CUDA 13 GPU recommended for training/flash attention; CPU works for testing and inference with `JAX_PLATFORMS=cpu`).

```bash
uv sync
```

### 2. Download & Tokenize Data
`dvc.yaml` defines the exact revisions for ClimbMix, FineWeb-Edu, and EAI-Code (`~19.7B` tokens total):

```bash
dvc repro climbmix fineweb-edu eai-code tokenize
```

### 3. Frontier v2 Pretraining (`mHC(4) + Engram(128K) + MTP(2)`)
Streams directly from all 3 tokenized `.bin` directories with zero disk duplication:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 uv run scripts/train.py \
  --data data/tokens/climbmix data/tokens/fineweb-edu data/tokens/eai-code \
  --data-weights 0.50 0.30 0.20 \
  --tokenizer tokenizer.json \
  --output data/models/full-v2 \
  --num-layers 20 --num-heads 8 --width 1024 \
  --residual-streams 4 --engram-slots 131072 --mtp-tokens 2 --mtp-weight 0.3 \
  --context-len 2048 --rotary-base 2048 --attention-scale 0.1372 \
  --start scratch --batch-size 2 --accumulate 16 --steps 137219 \
  --precision bfloat16 --attention cudnn --block-memory keep \
  --matrix-lr 0.025 --embedding-lr 0.7 --head-lr 0.004 --vector-lr 0.015 \
  --muon-weight-decay 0.05 --adam-weight-decay 0.001 --grad-clip 1.0 \
  --warmup-steps 500 --cooldown-steps 96053 \
  --log-every 25 --eval-every 500 --val-tokens 4194304 --seed 0 \
  --checkpoint data/checkpoints/full-v2.npz --checkpoint-every 1000
```

Monitor live in any terminal supporting the Kitty graphics protocol:

```bash
uv run scripts/plot.py --run data/models/full-v2 --theme dark --watch 2
```

### 4. Weight Repair, Masked SFT & Dr.GRPO RL
```bash
# Repair unused special tokens / dead MLP neurons before SFT
uv run scripts/repair_weights.py \
  --input data/models/full-v2 --output data/models/full-v2-repaired \
  --tokenizer tokenizer.json --reset-unused-tokens yes --rescale-gains yes \
  --revive-threshold 0.05 --seed 0

# Pack assistant-only masked SFT data, then run SFT (scripts/sft.py)
# Run verifiable Dr.GRPO Python-tool math RL (scripts/rl_grpo.py) or unit-test coding RL (scripts/rl_code.py)
uv run scripts/rl_grpo.py --help
```

### 5. Fast Batched Inference & Interactive Web Chat
```bash
# CLI batched KV-cached generation with live Python tool execution
uv run scripts/infer.py \
  --model data/models/v2_rl_champion --tokenizer tokenizer.json \
  --prompt "Compute: 234 / 23 + 2 - 2/sqrt(2)" \
  --max-tokens 256 --batch-size 1 --temperature 0.0 --top-k 1 --seed 0 \
  --precision bfloat16 --attention cudnn --python-tool on --max-tool-calls 4

# Streaming web chat UI (accessible locally or over Tailscale via --host 0.0.0.0)
uv run scripts/chat.py \
  --model data/models/v2_rl_champion \
  --models-root data/models \
  --tokenizer tokenizer.json \
  --host 127.0.0.1 --port 8765 --max-len 2048 \
  --precision bfloat16 --attention cudnn
```
