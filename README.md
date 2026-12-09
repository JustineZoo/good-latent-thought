# What Makes a Good Latent Thought for Reasoning?

Research codebase studying continuous and discrete latent reasoning codecs, latent autoregressive generators, step-decodability probes, and prompt-shortcut diagnostics across GSM8K-Aug, OOD math (SVAMP, GSM-Hard, MultiArith), natural-language ProntoQA, ProsQA, and controlled synthetic reasoning benchmarks.

## Key Ideas

1. **Compute-Aware Chunk-Local Latent Codec (`dlm.models.llm_codec`, `dlm.train.train_llm_codec`)**
   Separates CoT reasoning steps into arithmetic expressions vs. intermediate results (`--chunk-strategy compute_aware`), encoding each local chunk into continuous latent thoughts with exact whole-trace reconstruction gating (`--gate-threshold 0.95`).
2. **Stage-2 Codec-Target CoLaR Generator (`dlm.models.codec_colar_gen`, `dlm.train.train_colar_codec_gen`)**
   Freezes the validated Stage-1 chunk-local codec and trains a Llama-3.2-1B-Instruct LoRA generator (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`) with continuous latent prediction + answer supervision (`Route B`).
3. **Mechanistic & Decodability Diagnostics (`dlm.eval`, `scripts/`)**
   - **Unified 4-Layer Step-Decodability Probe (`dlm.eval.colar_probe`, `dlm.eval.eval_phase2_suite`, `dlm.eval.eval_codi_probe`):** Measures Reconstruction Ceiling, Teacher-Forced (`TF`), Free-Running (`FR`), `StepFullDecod`, per-problem `ProbAllSteps`, and `ValidStep` across compressed CoLaR, Codec-Target CoLaR, and CODI (`dlm.models.codi`).
   - **Prompt-Only Shortcut Audits (`scripts/audit_prontoqa_shortcut.py`, `scripts/audit_prosqa_shortcut.py`):** Verifies ProntoQA and ProsQA splits against majority-class, negation-cue, and surface entity-mention shortcuts.
   - **Synthetic Concept-Reasoning Suite (`reproduce/`, `dlm.concept`, `dlm.generators`):** Controlled BBH Shuffled Objects, ProntoQA, Function Composition, and Graph Reachability diagnostics (AR, AR + Iterative Refinement, Uniform Masked Diffusion).

## Repository Layout

```text
.
├── configs/                 # Manifest and model configs for the synthetic Phase 0 suite
├── dlm/
│   ├── analysis/            # Scaling law fitting helpers
│   ├── concept/             # Discrete VQ/FSQ & continuous concept autoencoders
│   ├── data/                # GSM8K-Aug, OOD math, ProntoQA-NL, ProsQA, chunking, synthetic tasks
│   ├── eval/                # Step-decodability probes, GSM8K scoring, KV/latency/suite evaluators
│   ├── generators/          # Concept AR, iterative refinement, diffusion, token baselines
│   ├── models/              # Backbone, Codec-Target CoLaR, CoLaR, CODI, Token-MTP, DiT/heads
│   └── train/               # Stage-1 codec, Stage-2 CoLaR/CodecGen/CODI/Token-MTP/SFT trainers
├── reproduce/               # Standalone Phase 0 synthetic benchmark evaluation & training wrappers
├── scripts/                 # Shortcut audits, unified probes, OOD & efficiency eval, plotting
└── tests/                   # Unit and integration tests
```

## Installation

Python `>= 3.10` is required.

```bash
# Minimal install (data loaders, metrics, shortcut audits — no torch)
pip install -e ".[dev]"

# Run full CPU/synthetic test suite (requires torch from [train])
pip install -e ".[train,dev]"
pytest -q

# Full LLM codec / CoLaR / CODI / LoRA experiments & LLM tests (GPU recommended)
pip install -e ".[train,llm,dev]"
pytest -q
```

> **Note:** `data/` is gitignored and not bundled in this repository. GSM8K-Aug, SVAMP, GSM-Hard, MultiArith, and ProsQA download from Hugging Face (`whynlp/gsm8k-aug`, `ChilleD/SVAMP`, `reasoning-machines/gsm-hard`, `ChilleD/MultiArith`, `whynlp/prosqa`), while natural-language ProntoQA expects Coconut-format JSON splits at `data/prontoqa/prontoqa_{train,valid,test}.json` (or explicit `--prontoqa-{train,val,test}` paths).

## Quick Start

### 1. Shortcut Audits (ProsQA / ProntoQA)

```bash
# ProsQA (downloads whynlp/prosqa unless --local-path is provided)
python -m scripts.audit_prosqa_shortcut --split test

# ProntoQA (requires Coconut prontoqa_test.json locally)
python -m scripts.audit_prontoqa_shortcut --split test --local-path data/prontoqa/prontoqa_test.json
```

### 2. Route B: Stage-1 Compute-Aware Chunk-Local Codec

```bash
python -m dlm.train.train_llm_codec \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --R 5 --d-z 256 \
  --chunk-strategy compute_aware --c-expr 12 --c-res 4 \
  --chunk-local --chunk-local-decode \
  --gate-threshold 0.95 \
  --epochs 3 --batch-size 256 --micro-batch-size 4 --lr 1e-4 --seed 0 \
  --out-dir outputs/route_b_codec_s0
```

### 3. Route B: Stage-2 Codec-Target CoLaR Generator

```bash
python -m dlm.train.train_colar_codec_gen \
  --codec-ckpt outputs/route_b_codec_s0/codec_final.pt \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --max-n-latent-forward 64 \
  --epochs 3 --batch-size 256 --micro-batch-size 4 --lr 1e-4 --seed 0 \
  --out-dir outputs/route_b_gen_s0
```

### 4. Matched CoLaR, CODI, & SFT Baselines

```bash
# CoLaR with compute-aware chunking (7-module LoRA, mean-pool compression)
python -m dlm.train.train_phase2_colar \
  --system colar_compute_aware \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --c-expr 12 --c-res 4 --epochs 3 --seed 0 \
  --out-dir outputs/colar_ca_s0

# CoLaR fixed compression (c=4 or c=5)
python -m dlm.train.train_phase2_colar \
  --system colar --c 4 \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --epochs 3 --seed 0 \
  --out-dir outputs/colar_c4_s0

# CODI baseline (n_latents=6 continuous self-distillation)
python -m dlm.train.train_codi \
  --dataset gsm8k --n-latents 6 --epochs 3 --seed 0 \
  --out-dir outputs/codi_3ep_s0

# Standard CoT / No-CoT SFT baselines
python -m dlm.train.train_llm_baseline --mode cot --epochs 3 --seed 0 --out-dir outputs/sft_cot_s0
python -m dlm.train.train_llm_baseline --mode no_cot --epochs 3 --seed 0 --out-dir outputs/sft_nocot_s0
```

### 5. Unified 4-Layer Probe, OOD Math, & Synchronized `bs=1` Latency Suite

```bash
# 4L probe, snapshots & efficiency suite (CoLaR / Token-MTP)
python -m dlm.eval.eval_phase2_suite \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --run-dirs outputs/colar_ca_s0 outputs/colar_c4_s0

# 4L step-decodability probe for CODI checkpoints
python -m dlm.eval.eval_codi_probe \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --run-dirs outputs/codi_3ep_s0

# OOD math + bs=1 KV/latency benchmark (loads meta-llama/Llama-3.2-1B-Instruct from HF Hub/cache)
python -m scripts.eval_m3_efficiency_ood \
  --colar-dirs outputs/colar_ca_s0 \
  --codec-gen-dirs outputs/route_b_gen_s0
```

*(For non-GSM8K datasets, pass `--dataset prosqa` or `--dataset prontoqa` to the training scripts in §§2–4 with `--{prosqa,prontoqa}-{train,val,test}` pointing to Coconut-format JSON splits; `eval_phase2_suite`, `eval_codi_probe`, and `eval_m3_efficiency_ood` read `data/{prosqa,prontoqa}/{prosqa,prontoqa}_{train,test}.json` by default.)*

## Summary of Verified Results

All results below are on **Llama-3.2-1B-Instruct** with `LoRA r=128, alpha=32` (`q,k,v,o,gate,up,down`), using `batch_size=256`, `lr=1e-4` (`CODI`: `lr=8e-4`, `kd_weight=20.0`, `n_latents=6`; `Route B` Stage-2: `--max-n-latent-forward 64`; ProntoQA/ProsQA: `epochs=15`):

### GSM8K-Aug (`whynlp/gsm8k-aug`, Test `n=1,319`, 3 Epochs, 3 Training Seeds `s0..s2`)

| Method | `#L` | Test Acc | SVAMP | GSM-Hard | MultiArith | Probe `TF` / `FR` | `StepFullDecod` | `ProbAllSteps` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Route B** (`compute_aware 12/4` Codec + Gen) | 6.43 | **35.76 ± 0.39%** | **53.89%** | **8.09%** | **92.41%** | **87.93%** / **43.69%** | **27.92%** | **13.62 ± 0.57%** |
| **CODI** (`k=6`, `s0`) | 6.00 | 33.81% | 43.00% | 7.81% | 58.89% | — / 14.06% | 0.40% | 0.00% |
| **CoLaR + CA** (`12/4` mean-pool) | 6.18 | 33.28 ± 1.34% | 53.67% | 7.48% | **92.41%** | 69.34% / 36.79% | 11.36% | 0.03 ± 0.04% |
| **CoLaR** (`c=4`) | 7.16 | 27.80 ± 0.57% | 47.67% | 6.19% | 90.37% | 60.73% / 34.67% | 10.68% | 1.49 ± 0.31% |
| **CoLaR** (`c=5`) | 5.82 | 25.73 ± 0.44% | 45.89% | 5.56% | 82.41% | 49.62% / 31.36% | 10.76% | 0.99 ± 0.08% |

### GSM8K-Aug (`10 Epochs`, Completed & Ongoing)

| Method | Seeds | `#L` | Test Acc | SVAMP | GSM-Hard | MultiArith | Probe `TF` / `FR` | `StepFullDecod` | `ProbAllSteps` |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **CoT SFT** | 1 (`s0`) | — | 56.86% | 66.33% | 14.71% | 99.44% | — | — | — |
| **Route B** (`CA 12/4` Codec + Gen) | 3 (`s0..s2`) | 6.47 | **41.88 ± 0.66%** | 55.33% | **9.63%** | **97.04%** | **89.53%** / **46.09%** | **31.17%** | **17.06%** |
| **Token-MTP** (`c=5`) | 1 (`s0`) | 5.71 | 40.79% | **56.67%** | 9.10% | 96.11% | — | — | — |
| **CoLaR + CA** (`12/4` mean-pool) | 3 (`s0..s2`) | 6.32 | 39.95 ± 0.42% (`40.41%, 39.58%, 39.88%`) | 54.67% | 9.00% | 94.26% | 73.39% / 42.16% | 14.00% | 0.10% |
| **CoLaR** (`c=5`) | 1 (`s0`) | 5.88 | 34.42% | 51.00% | 8.04% | 88.89% | 54.04% / 36.08% | 14.22% | 1.59% |
| **CoLaR** (`c=4`) | 1 (`s0`) | 6.80 | 33.97% | 50.00% | 7.81% | 92.78% | 63.88% / 38.51% | 13.22% | 2.20% |
| **No-CoT SFT** | 1 (`s0`) | — | 28.28% | 42.33% | 6.07% | 60.56% | — | — | — |

*(Remaining 10-epoch GSM8K 3-seed baselines — `CoLaR` `c=4`/`c=5`, `Token-MTP`, `CoT`/`No-CoT SFT` `s1..s2`, and `CODI` — are currently running; the 3-seed Logic matrix below is complete.)*

### Logic Reasoning: ProntoQA (`n=800`, 15 Ep) & ProsQA (`n=500`, 15 Ep)

Both test splits pass prompt-only shortcut audits (`ProntoQA`: majority `50.50%`, negation-cue `53.50%`; `ProsQA`: 1st/2nd candidate `52.00%/48.00%`).

| Dataset | Method | Seeds | `#L` | E2E Ans | `TF` Step | `FR` Step | `StepFullDecod` | `ProbAllSteps` | `ValidStep` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA | **Route B** (`CA 12/4`) | 3 (`s0..s2`) | 14.47 | **99.92 ± 0.07%** (`100.00%, 99.88%, 99.88%`) | **99.89%** | **99.83%** | **99.83%** | **98.58 ± 0.38%** (`98.50%, 98.25%, 99.00%`) | **99.99%** |
| ProntoQA | **Route A′** (`chunk_local R=5`) | 3 (`s0..s2`) | 16.55 | **99.96 ± 0.07%** (`100.00%, 100.00%, 99.88%`) | **99.97%** | 99.73% | 99.73% | 97.29 ± 0.19% | 99.97% |
| ProntoQA | **CoLaR + CA** (`12/4`) | 3 (`s0..s2`) | 14.48 | 99.88 ± 0.00% | 77.86% | 76.31% | 76.31% | 15.17 ± 8.19% | 95.00% |
| ProntoQA | **CoLaR** (`c=5`) | 3 (`s0..s2`) | 16.95 | 98.58 ± 0.47% (`98.38%, 98.25%, 99.13%`) | 99.42% | 88.07% | 88.07% | 12.17 ± 5.01% | 90.03% |
| ProntoQA | **CODI** (`k=6`) | 1 (`s0`) | 6.00 | 49.50% | — | 0.37% | 0.38% | 0.00% | 50.29% |
| ProsQA | **Route B** (`CA 12/4`) | 3 (`s0..s2`) | 8.15 | **96.73 ± 1.17%** (`97.20%, 95.40%, 97.60%`) | 89.28% | **72.95%** | **72.27%** | **63.27 ± 0.99%** (`62.60%, 62.80%, 64.40%`) | **99.68%** |
| ProsQA | **Route A′** (`chunk_local R=5`) | 3 (`s0..s2`) | 7.37 | 96.60 ± 0.92% (`95.60%, 97.40%, 96.80%`) | 88.02% | 70.55% | 70.30% | 59.07 ± 1.21% | 99.59% |
| ProsQA | **CoLaR + CA** (`12/4`) | 3 (`s0..s2`) | 8.72 | 95.60 ± 1.06% (`94.40%, 96.40%, 96.00%`) | **94.95%** | 69.52% | 68.91% | 2.73 ± 0.12% | 92.06% |
| ProsQA | **CoLaR** (`c=5`) | 3 (`s0..s2`) | 7.45 | 95.07 ± 0.92% (`94.00%, 95.60%, 95.60%`) | 84.14% | 60.83% | 59.74% | 1.87 ± 0.64% | 82.52% |
| ProsQA | **CODI** (`k=6`) | 1 (`s0`) | 6.00 | 96.40% | — | 0.00% | 0.00% | 0.00% | 72.57% |
