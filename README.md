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
├── configs/                 # Manifest and claim-to-model configs for the synthetic benchmark suite
├── dlm/
│   ├── analysis/            # Scaling law fitting helpers
│   ├── concept/             # Discrete VQ/FSQ & continuous concept autoencoders
│   ├── data/                # GSM8K-Aug, OOD math, ProntoQA-NL, ProsQA, chunking, synthetic tasks
│   ├── eval/                # Step-decodability probes, GSM8K scoring, KV/latency/suite evaluators
│   ├── generators/          # Concept AR, iterative refinement, diffusion, token baselines
│   ├── models/              # Backbone, Codec-Target CoLaR, CoLaR, CODI, Token-MTP, DiT/heads
│   └── train/               # Stage-1 codec, Stage-2 CoLaR/CodecGen/CODI/Token-MTP/SFT trainers
├── reproduce/               # Standalone synthetic benchmark evaluation, probes & training wrappers
├── scripts/                 # Checkpoint downloader, shortcut audits, probes, OOD & efficiency eval
└── tests/                   # Unit and integration tests
```

## Installation

Python `>= 3.10` is required.

```bash
# Minimal install (data loaders, metrics, shortcut audits — no torch)
pip install -e ".[dev]"

# Run CPU/synthetic test suite & reproduce/ workflows (requires torch from [train])
pip install -e ".[train,dev]"
pytest -q

# Full LLM codec / CoLaR / CODI / LoRA experiments & LLM tests (GPU recommended)
pip install -e ".[train,llm,hub,dev]"
pytest -q
```

> **Note:** `data/` is gitignored and not bundled in this repository. GSM8K-Aug, SVAMP, GSM-Hard, MultiArith, and ProsQA download from Hugging Face (`whynlp/gsm8k-aug`, `ChilleD/SVAMP`, `reasoning-machines/gsm-hard`, `ChilleD/MultiArith`, `whynlp/prosqa`), while natural-language ProntoQA expects Coconut-format JSON splits at `data/prontoqa/prontoqa_{train,valid,test}.json` (or explicit `--prontoqa-{train,val,test}` paths).

## Quick Start: LLM Latent Reasoning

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

### 4. Matched CoLaR, CODI, Token-MTP, & SFT Baselines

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

# Token-MTP baseline (c=5)
python -m dlm.train.train_phase2_token_mtp \
  --c 5 --epochs 10 --seed 0 --out-dir outputs/mtp_c5_10ep_s0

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

# OOD math + bs=1 KV/latency benchmark
python -m scripts.eval_m3_efficiency_ood \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --colar-dirs outputs/colar_ca_s0 \
  --codec-gen-dirs outputs/route_b_gen_s0

# Re-evaluate saved checkpoints (Stage-1, Stage-2, CoLaR, or CODI)
python -m scripts.refresh_affected_evals \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --stage2-dirs outputs/route_b_gen_s0 \
  --colar-dirs outputs/colar_ca_s0
```

*(For non-GSM8K datasets, pass `--dataset prosqa` or `--dataset prontoqa` to the training scripts in §§2–4 with `--{prosqa,prontoqa}-{train,val,test}` pointing to Coconut-format JSON splits; `eval_phase2_suite`, `eval_codi_probe`, `eval_m3_efficiency_ood`, and `refresh_affected_evals` read `data/{prosqa,prontoqa}/{prosqa,prontoqa}_{train,test}.json` by default.)*

## Synthetic Concept-Reasoning Benchmark (`reproduce/`)

Data are generated procedurally with exact oracles; no dataset download is needed for synthetic tasks.

### Checkpoints & Claim Evaluation

The companion [Hugging Face repository](https://huggingface.co/yingheng/what-makes-a-good-latent-thought-checkpoints) hosts **16 representative models and 10 codecs (~3.62 GB)** verified against [configs/checkpoints.json](configs/checkpoints.json):

```bash
# Download and verify checkpoints for a specific claim (or --claim all)
python -m scripts.checkpoints download --claim compression \
  --repo-id yingheng/what-makes-a-good-latent-thought-checkpoints --root checkpoints

# Evaluate a claim (add --n 2 --depths 2 --T 2 --device cpu for a fast CPU smoke check)
python -m reproduce.evaluate --claim compression \
  --checkpoint-root checkpoints --out outputs/compression.json
```

Supported claims in [configs/main.json](configs/main.json): `compression`, `structure`, `capacity`, `refinement`, `walker`.

```bash
# Mechanism probes & retraining on synthetic tasks
python -m reproduce.probe --model s5_ar_r32_k8 --probe prefix \
  --checkpoint-root checkpoints --out outputs/prefix.json
python -m reproduce.probe --model walker_diffusion_r3 --probe context \
  --checkpoint-root checkpoints --out outputs/context.json
python -m reproduce.train --model s5_ar_r16_k4 --seed 1 \
  --checkpoint-root checkpoints --out outputs/s5_ar_r16_k4_s1.pt
```

## Summary of Verified Results

All results below are on **Llama-3.2-1B-Instruct** with `LoRA r=128, alpha=32` (`q,k,v,o,gate,up,down`), using `batch_size=256`, `lr=1e-4` (`CODI`: `lr=8e-4`, `kd_weight=20.0`, `n_latents=6`; `Route B` Stage-2: `--max-n-latent-forward 64`; ProntoQA/ProsQA: `epochs=15`). Standard deviations (`±`) are sample standard deviations across training seeds (`s0..s2`).

### GSM8K-Aug (`whynlp/gsm8k-aug`, Test `n=1,319`, 3 Epochs)

| Method | Seeds | Val E2E | Test E2E | Recon Ceiling | Probe `TF / FR` | `StepFull / ProbAll / Valid` | `#L` | KV Cache | Lat (Batch / `bs=1`, ms/ex) | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Route B** (`CA 12/4` Codec + Gen) | 3 (`s0..s2`) | **42.27 ± 0.31%** | **35.86 ± 0.46%** (36.16, 35.33, 36.09) | **99.85%** (99.80–99.88%) | **88.00% / 43.79%** | **27.95% / 13.62 ± 0.52% / 58.51%** | 6.45 | 2628.6 KB (82.2 tok) | — / 314.3 | **53.89%** | **8.06%** | **92.41%** |
| `CODI` (`k=6`) | 1 (`s0`) | 34.60% | 33.81% | — | — / 14.06% | 0.40% / 0.00% / 11.87% | 6.00 | 2486.3 KB (77.7 tok) | — / 330.1 | 43.00% | 7.81% | 58.89% |
| `CoLaR + CA` (`12/4` mean-pool) | 3 (`s0..s2`) | 39.07 ± 0.61% | 33.41 ± 1.31% (33.97, 31.92, 34.34) | 85.17% (4L) | 69.06% / 36.82% | 11.39% / 0.05 ± 0.04% / 23.16% | 6.18 | 2615.4 ± 2.7 KB (`bs=1`) | — / 307.9 ± 3.3 | 53.78% | 7.38% | **92.41%** |
| `Route A′` (`chunk_local R=5`) | 1 (`s0`) | 32.40% | 29.04% | 99.66% | 58.34% / 35.49% | 20.83% / 7.13% / 45.53% | 5.69 | 2604.2 KB (81.4 tok) | 111.4 / 308.5 | 47.67% | 6.97% | 87.22% |
| `CoLaR` (`c=4`) | 3 (`s0..s2`) | 30.80 ± 1.31% | 27.65 ± 0.43% (27.29, 28.13, 27.52) | 80.71% (4L) | 60.94% / 34.64% | 10.65% / 1.57 ± 0.16% / 22.50% | 7.16 | 2648.9 ± 9.4 KB (`bs=1`) | — / 336.5 ± 6.9 | 47.44% | 6.22% | 90.93% |
| `CoLaR` (`c=5`) | 3 (`s0..s2`) | 28.67% | 25.57 ± 0.24% (25.40, 25.47, 25.85) | 74.01% (4L) | 49.71% / 31.31% | 10.75% / 1.04 ± 0.19% / 22.06% | 5.80 | 2602.8 KB (81.3 tok) | — / 303.7 | 46.00% | 5.53% | 83.15% |
| `Route A` (`residual λ=0.02`) | 1 (`s0`) | 25.60% | 23.43% | 99.92% | 57.06% / 33.68% | 12.31% / 3.79% / 26.05% | 5.60 | 2601.5 KB (81.3 tok) | 76.0 (`bs=16`+TF) / — | 40.00% | 4.85% | 80.56% |
| `Route A` (`residual λ=0.10`) | 1 (`s0`) | 24.20% | 24.41% | 99.89% | 56.85% / 32.25% | 12.63% / 3.79% / 27.06% | 5.66 | 2603.4 KB (81.4 tok) | 75.6 / 308.1 | 40.00% | 5.31% | 81.67% |
| `Route A` (`residual λ=0.50`) | 1 (`s0`) | 25.40% | 23.05% | 99.54% | 53.05% / 29.98% | 9.39% / 2.35% / 22.89% | 5.63 | 2602.5 KB (81.3 tok) | 76.1 (`bs=16`+TF) / — | 41.00% | 4.85% | 83.33% |

*(Additional 3-epoch `s0` baselines: `M1 chunk_local R=1` Stage 2 reaches **47.16%** GSM8K Test [`53.60%` Val, `#L=25.07`, `TF=85.48%`, `FR=49.82%`, `StepFullDecod=34.91%`, `ProbAllSteps=19.86%`, `ValidStep=80.85%`, `KV=3224.4 KB / 100.8 tok`, `Lat=191.7 ms/ex`, `SVAMP=61.33%`, `GSM-Hard=10.77%`, `MultiArith=95.56%`], vs. `M1 Flow-AR` `8.87%` [`FR Step=22.04%`, `#L=52.84`, `Lat=405.6 ms/ex`].)*

### GSM8K-Aug (`10 Epochs`, Completed & Ongoing)

| Method | Seeds | GSM8K Test | `#L` | Probe `TF / FR` | `StepFull / ProbAll / Valid` | `bs=1` Lat (ms/ex) / KV Cache | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoT SFT` | 3 (`s0..s2`) | 56.31 ± 0.90% (56.86, 55.27, 56.79; Step 52.86%) | — | — / — | — / — / — | 933.6 / 2985.4 KB (2882.5 pre-ans) | 62.89% | 14.71% | 98.52% |
| **Route B** (`CA 12/4` Codec + Gen) | 3 (`s0..s2`) | **42.00 ± 0.77%** (41.85, 41.32, 42.84) | 6.48 | **89.53% / 46.05%** | **31.25% / 17.16% / 69.96%** | **311.8 / 2626.6 KB** | 55.89% | **9.65%** | **97.04%** |
| `Token-MTP` (`c=5`) | 3 (`s0..s2`) | 40.66 ± 0.80% (40.79, 39.80, 41.39) | 5.68 | — / — | — / — / — | 330.7 / 3225.2 KB | **56.56%** | 9.15% | 93.33% |
| `CoLaR + CA` (`12/4` mean-pool) | 3 (`s0..s2`) | 39.93 ± 0.31% (40.26, 39.65, 39.88) | 6.32 | 73.48% / 42.06% | 14.02% / 0.15% / 26.89% | 307.0 / 2621.2 KB | 54.56% | 8.90% | 94.26% |
| `CoLaR` (`c=5`) | 3 (`s0..s2`) | 33.74 ± 0.50% (34.27, 33.66, 33.28) | 5.75 | 54.37% / 36.31% | 14.23% / 1.44% / 27.92% | 337.7 / 2604.1 KB | 51.44% | 7.86% | 86.67% |
| `CoLaR` (`c=4`) | 1 (`s0`) | 34.27% | 6.83 | 63.94% / 38.49% | 13.22% / 2.27% / 29.25% | 324.6 / 2641.4 KB | 50.00% | 8.04% | 92.78% |
| `No-CoT SFT` | 3 (`s0..s2`) | 28.20 ± 0.42% (28.28, 27.75, 28.58) | — | — / — | — / — / — | 143.8 / 2176.2 KB (2040.5 pre-ans) | 43.56% | 6.72% | 57.78% |

*(Remaining 10-epoch GSM8K 3-seed baselines — `CoLaR` `c=4` `s1..s2` and `CODI` — are currently running; the 3-seed Logic baselines below are complete except ProsQA `No-CoT SFT`.)*

### Logic Reasoning: ProntoQA (`n=800`, 15 Ep) & ProsQA (`n=500`, 15 Ep)

Both test splits pass prompt-only shortcut audits (`ProntoQA`: majority `50.50%`, negation-cue `53.50%`; `ProsQA`: 1st/2nd candidate `52.00%/48.00%`).

| Dataset | Method | Seeds | Test E2E Ans | Recon Ceiling | `TF / FR` Step | `StepFull / ProbAll / Valid` | `#L` | KV Cache | Lat (Batch / `bs=1`, ms/ex) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA | `CoT SFT` | 3 (`s0..s2`) | **100.00 ± 0.00%** (Step 100.00%) | — | — / — | — / — / — | — | 9155.8 KB (9091.8 pre-ans) | — / 2708.3 |
| ProntoQA | `No-CoT SFT` | 3 (`s0..s2`) | **100.00 ± 0.00%** | — | — / — | — / — / — | — | 6577.0 KB (6481.0 pre-ans) | — / 92.6 |
| ProntoQA | **Route B** (`CA 12/4`) | 3 (`s0..s2`) | **99.92 ± 0.07%** (100.00, 99.88, 99.88) | **100.00%** | **99.89% / 99.82%** | **99.82% / 98.58 ± 0.38% / 99.99%** | 14.47 | 7337.2 KB (7328.2 `bs=1`) | 239.5 / 584.1 |
| ProntoQA | `Route A′` (`chunk_local R=5`) | 3 (`s0..s2`) | **100.00 ± 0.00%** (100.00, 100.00, 100.00) | 100.00% | **99.97%** / 99.72% | 99.72% / 97.33 ± 0.14% / 99.97% | 16.55 | 7403.6 KB (231.4 tok) | 251.6 / 623.6 |
| ProntoQA | `CoLaR + CA` (`12/4`) | 3 (`s0..s2`) | 99.88 ± 0.00% | 73.56% | 78.00% / 76.58% | 76.58% / 15.21 ± 7.74% / 95.06% | 14.48 | 7328.4 KB (229.0 tok) | — / 584.7 |
| ProntoQA | `CoLaR` (`c=5`) | 3 (`s0..s2`) | 98.58 ± 0.51% (98.12, 98.50, 99.12) | 100.00% | 99.43% / 88.07% | 88.07% / 12.08 ± 5.13% / 90.01% | 16.95 | 7407.6 KB (`bs=1`) | — / 703.7 |
| ProntoQA | `Token-MTP` (`c=5`) | 3 (`s0..s2`) | **100.00 ± 0.00%** | — | — / — | — / — / — | 17.18 | 9525.8 KB (9517.4 `bs=1`) | 90.7 / 726.0 |
| ProntoQA | `CODI` (`k=6`) | 3 (`s0..s2`) | 50.54 ± 1.00% (49.50, 51.50, 50.62) | — | — / 0.28% | 0.28% / 0.00% / 54.04% | 6.00 | 6929.0 KB (`bs=1`) | 34.6 / 259.9 |
| ProsQA | `CoT SFT` | 3 (`s0..s2`) | 96.53 ± 0.61% (Step 72.63%) | — | — / — | — / — / — | — | 11880.1 KB (11669.4 pre-ans) | — / 1445.2 |
| ProsQA | **Route B** (`CA 12/4`) | 3 (`s0..s2`) | 96.60 ± 1.06% (97.00, 95.40, 97.40) | **100.00%** | 89.03% / **72.85%** | **72.22% / 63.07 ± 0.83% / 99.68%** | 8.09 | 11103.8 KB (347.0 tok) | 288.1 / 614.9 |
| ProsQA | `Route A′` (`chunk_local R=5`) | 3 (`s0..s2`) | 97.00 ± 1.11% (95.80, 98.00, 97.20) | 100.00% | 87.89% / 70.51% | 70.23% / 58.87 ± 1.33% / 99.60% | 7.35 | 11080.1 KB (346.3 tok) | 277.8 / 608.1 |
| ProsQA | `CoLaR + CA` (`12/4`) | 3 (`s0..s2`) | 95.60 ± 1.06% (94.80, 96.80, 95.20) | 98.45% | **94.99%** / 69.63% | 69.01% / 2.73 ± 0.23% / 92.11% | 8.71 | 11158.8 KB | — / 652.7 |
| ProsQA | `CoLaR` (`c=5`) | 3 (`s0..s2`) | 94.27 ± 1.29% (92.80, 94.80, 95.20) | 97.54% | 84.06% / 60.82% | 59.69% / 1.93 ± 0.58% / 82.46% | 7.46 | 11103.7 KB (`bs=1`) | — / 559.7 |
| ProsQA | `Token-MTP` (`c=5`) | 3 (`s0..s2`) | 96.27 ± 1.22% (95.20, 96.00, 97.60) | — | — / — | — / — / — | 8.33 | 12083.3 KB (12136.8 `bs=1`) | 98.5 / 608.6 |
| ProsQA | `CODI` (`k=6`) | 3 (`s0..s2`) | **98.47 ± 1.79%** (96.40, 99.60, 99.40) | — | — / 0.06% | 0.07% / 0.00% / 70.36% | 6.00 | 10920.6 KB (`bs=1`) | 49.9 / 389.6 |
