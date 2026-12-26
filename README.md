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

# CODI baseline (recipe="faithful", eff_bs=128, n_latents=6 continuous self-distillation)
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

> **Credit boundary:** The synthetic concept-reasoning suite (`reproduce/`, `dlm/concept/`, `dlm/generators/`, `configs/`, and synthetic `tests/`) builds on the base repository `isjakewong/what-makes-a-good-latent-thought`. The LLM latent-reasoning tracks (`dlm/models/{llm_codec,codec_colar_gen,phase2_colar,codi,phase2_token_mtp}.py`, `dlm/data/{gsm8k_aug,ood_math,prontoqa_nl,prosqa,chunking}.py`, `dlm/eval/{colar_probe,eval_phase2_suite,eval_codi_probe,gsm8k_metrics}.py`, `scripts/audit_*_shortcut.py`, and Track M LLM trainers/results below) are new additions built on top of that base.

Data are generated procedurally with exact oracles; no dataset download is needed for synthetic tasks.

### Checkpoints & Claim Evaluation

<!-- TODO(double-blind): Replace the non-anonymous Hugging Face handle (`yingheng/...`) on the lines below and rewrite git commit author metadata before any anonymous/double-blind submission. -->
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

All results below use **Llama-3.2-1B-Instruct** with `LoRA r=128, alpha=32` (`q,k,v,o,gate,up,down`), `batch_size=256`, `lr=1e-4` (`CODI`: `recipe="faithful"`, `eff_bs=128`, `lr=8e-4`, `kd_weight=20.0`, `n_latents=6`, pending re-run; `Route B` Stage-2: `--max-n-latent-forward 64`). Multi-seed entries report `mean ± std` (`ddof=1`, sample std) across `s0..s2`; `bs=1 Lat` and `KV` are measured at `bs=1` (`n=200`). Note: OOD math splits use `SVAMP` test `n=300` (vs. `1,000` in upstream CODI/CoLaR), `GSM-Hard` `n=1,319` (`reasoning-machines/gsm-hard` `train`, fields `input`/`target`, `ov_test=329`, vs. `juyoung-trl/gsm-hard` `instruction`/`response` in upstream `codi/test.py`; `[PENDING: exact-Decimal rescore]`), and `MultiArith` test `n=180` (`178` unique; matches upstream `codi/test.py:114-115`, while CODI Table A2 prints `500`). **Device/dtype disclosures:** training mixes `V100 FP16` (e.g., 10-ep GSM8K `CoLaR c=5`, `CoT SFT`, `No-CoT SFT`, `Token-MTP`, `Route B s1`; ProsQA `Route B`/`Route A′`/`CoLaR c=5`/`No-CoT` `s0`; ProntoQA v2 runs) and `A100 BF16` (e.g., ProsQA `CoT SFT`/`Token-MTP` `s0`); all matched latency/KV benchmarks in the 10-epoch GSM8K and ProsQA tables run on `A100 80GB PCIe BF16` (`bs=1`, `n=200`), whereas 3-epoch GSM8K latencies are mixed-device and ProntoQA v2 currently shows `V100` batch timings. Non-faithful legacy CODI entries, pre-fix `CoT SFT` / proxy metrics, and pre-EOS M1 `bs=1` latency have been removed pending replacement.

### GSM8K-Aug (`whynlp/gsm8k-aug`, Test `n=1,319`, 3 Epochs)

| Method | Seeds | Val / Test E2E | `#L` | Ceiling | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) | SVAMP (`n=300`) | GSM-Hard (`n=1,319`) `[PENDING: exact-Decimal rescore]` | MultiArith (`n=180`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **Route B** (`CA 12/4`) | 3 | **42.27% / 35.86 ± 0.46%** | 6.45 | **99.85%** | **88.00% / 43.79%** | **27.95% / 13.62% / 58.51%** | 2624.6 KB (314.3 ms) | **53.89%** | **8.06%** | **92.41%** |
| `CODI` (`k=6`) | 3 | `[PENDING — faithful CODI re-run]` | — | — | — | — | — | — | — | — |
| `CoLaR + CA` (`12/4`)$^\dagger$ | 3 | 39.07% / 33.41 ± 1.31% | 6.18 | 85.17% | 69.06% / 36.82% | 11.39% / 0.05% / 23.16% | 2615.4 KB (307.9 ms) | 53.78% | 7.38% | **92.41%** |
| `Route A′` (`R=5` local) | 1 | 32.40% / 29.04% | 5.69 | 99.66% | 58.34% / 35.49% | 20.83% / 7.13% / 45.53% | 2603.8 KB (308.5 ms) | 47.67% | 6.97% | 87.22% |
| `CoLaR` (`c=4`)$^\dagger$ | 3 | 30.80% / 27.65 ± 0.43% | 7.16 | 80.71% | 60.94% / 34.64% | 10.65% / 1.57% / 22.50% | 2648.9 KB (336.5 ms) | 47.44% | 6.22% | 90.93% |
| `CoLaR` (`c=5`)$^\dagger$ | 3 | 28.67% / 25.57 ± 0.24% | 5.80 | 74.01% | 49.71% / 31.31% | 10.75% / 1.04% / 22.06% | 2602.8 KB (303.7 ms) | 46.00% | 5.53% | 83.15% |
| `Route A` (`λ=0.10`) | 1 | 24.20% / 24.41% | 5.66 | 99.89% | 56.85% / 32.25% | 12.63% / 3.79% / 27.06% | 2602.2 KB (308.1 ms) | 40.00% | 5.31% | 81.67% |

*(3-epoch `s0` ablations: `Route A` `λ=0.02/0.50` get `23.43%/23.05%`; `M1 chunk_local R=1` Stage 2 gets **47.16%** [`#L=25.07`, `TF=85.48%`, `FR=49.82%`, `ProbAll=19.86%`, `bs=1 KV`: `3200.3 KB`, batch `191.7 ms`, `SVAMP=61.33%`, `GSM-Hard=10.77%`, `MultiArith=95.56%`] vs. `M1 Flow-AR` `8.87%`. $^\dagger$**Probe caveat:** `CoLaR` / `CoLaR+CA` `ProbAll` and `Valid` columns are **pending EOS-supervised 4L probe re-evaluation** because the current aligned probe omits `<eos>` supervision and decodes unmasked tail tokens; do **not** treat current `ProbAll`/`Valid` ratios vs. `Route B` as final.)*

### GSM8K-Aug (`10 Epochs`; Matched Full-A100 80GB PCIe BF16 `bs=1`, `n=200`)

| Method | Seeds | Test E2E | `#L` | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) | SVAMP | GSM-Hard `[PENDING: exact-Decimal rescore]` | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoT SFT` | 3 | 56.79 ± 0.95% | — | — | — | 2987.5 KB (695.8 ms) | 63.11% | 14.73% | 98.15% |
| **Route B** (`CA 12/4`) | 3 | **42.00 ± 0.77%** | 6.48 | **89.53% / 46.05%** | **31.25% / 17.16% / 69.96%** | 2626.7 KB (267.4 ms) | 55.89% | **9.65%** | **97.04%** |
| `CODI` (`k=6`) | 3 | `[PENDING — faithful CODI re-run]` | — | — | — | — | — | — | — |
| `Token-MTP` (`c=5`) | 3 | 40.66 ± 0.80% | 5.68 | — | — | 3226.4 KB (245.1 ms) | **56.56%** | 9.15% | 93.33% |
| `CoLaR + CA` (`12/4`)$^\dagger$ | 3 | 39.93 ± 0.31% | 6.32 | 73.48% / 42.06% | 14.02% / 0.15% / 26.89% | 2621.1 KB (256.7 ms) | 54.56% | 8.90% | 94.26% |
| `CoLaR` (`c=4`)$^\dagger$ | 3 | 35.10 ± 0.72% | 6.77 | 63.93% / 39.03% | 14.04% / 2.20% / 29.88% | 2638.4 KB (271.7 ms) | 53.00% | 8.29% | 94.81% |
| `CoLaR` (`c=5`)$^\dagger$ | 3 | 33.74 ± 0.50% | 5.75 | 54.37% / 36.31% | 14.23% / 1.44% / 27.92% | 2602.6 KB (256.9 ms) | 51.44% | 7.86% | 86.67% |
| `No-CoT SFT` | 3 | 28.20 ± 0.42% `[PENDING: fixed-regex rescore]` | — | — | — | 2176.2 KB (102.8 ms) | 43.56% | 6.72% | 57.78% |

*(SFT pre-answer KV: `CoT` `2883.9 KB`, `No-CoT` `2040.5 KB`. Optional Stage-1 decode+check on `Route B` adds `+24.6 ms/ex` [`292.1 ms`, `2.38×`]. Paired per-example verify-then-fallback at `valid_frac == 1.00` [`46.60 ± 1.76%` coverage]: `Route B` `71.55 ± 0.98%` accepted / `16.14 ± 0.22%` flagged vs. paired `CoT SFT` `75.49 ± 2.01%` accepted / `40.39 ± 1.28%` flagged → empirical cascade **`54.92 ± 0.73%`** [`663.6 ms`, `1.05×` w/ verify; `639.0 ms`, `1.09×` without check; weighted KV `2819.4 KB`]. `CoT SFT` GSM8K/OOD scores updated after fixing the optional-`$` regex in `gsm8k_metrics.py`. $^\dagger$`CoLaR` / `CoLaR+CA` `ProbAll` and `Valid` are **pending EOS-supervised 4L probe re-evaluation**; do **not** treat current ratios vs. `Route B` as final.)*

### Logic Reasoning: ProntoQA-NL (`n=800`, Clean Disjoint v2) & ProsQA (`n=500`, 15 Epochs, 3 Seeds)

> **Audit notice (2026-12-26):** Previous ProntoQA-NL rows (from tiled Dec 4 local `data/prontoqa/` files) have been replaced by clean disjoint **ProntoQA-NL v2** splits (`9,000/200/800`, `0` cross-split overlaps, `100.00%` unique train, shortcut audit `PASS`, `gap=+2.38 pp`). `7/8` non-CODI ProntoQA-NL v2 systems are complete (V100 FP16 training/batch timings shown while matched full-A100 BF16 `bs=1` timing is `[PENDING: A100 BF16 bs=1]`). Faithful `CODI k=6` (`recipe="faithful"`, `eff_bs=128`) runs are pending replacement of non-faithful legacy runs across GSM8K, ProntoQA v2, and ProsQA. **ProsQA** (`17,886/300/500`, official Coconut data) is strictly disjoint (`0` cross-split overlaps, `100.00%` unique train) but **fails** the updated prompt-only shortcut audit: inverted premise-frequency (`min_freq_acc`), object-count (`min`), and out-minus-in degree (`max`) all reach **`66.20%`** on test (**`+16.20 pp`** above 50% chance; `66.67%` valid, `67.82%` train; whole-word latest first-mention `59.00%` test, `58.00%` valid, `57.92%` train). This **retracts** the prior `"shortcut-free"` claim (which checked only max premise frequency = `33.80%`), while noting that a `66.20%` linear cue does not by itself fully explain `No-CoT SFT = 99.87%`. ProsQA latency/KV cells use matched full-A100 BF16 `bs=1` (`n=200`; training mixed V100 FP16 / A100 BF16 across baselines).

| Dataset | Method | Test E2E | `#L` | Ceiling | Probe `TF / FR` | `StepFull / ProbAll / Valid` | KV (`bs=1` Lat) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA v2 | **Route B** (`CA 12/4`) | **99.88 ± 0.00%** | 14.54 | **100.00%** | **99.78% / 99.55%** | **99.55% / 97.75% / 99.99%** | 7344.7 KB batch (157.3 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `CoT SFT` | 99.79 ± 0.07% | — | — | — | — | `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 | `Token-MTP` (`c=5`) | 99.79 ± 0.07% | 17.17 | — | — | — | 9534.7 KB batch (88.9 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `Route A′` (`R=5` local) | 99.67 ± 0.19% | 16.54 | **100.00%** | 99.72% / 98.89% | 98.89% / 92.83% / 99.89% | 7408.8 KB batch (162.1 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `CoLaR` (`c=5`)$^\dagger$ | 99.58 ± 0.26% | 17.03 | 99.38% | 96.93% / 83.01% | 83.01% / 8.54% / 92.14% | 7424.4 KB batch (75.7 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `CoLaR + CA` (`12/4`)$^\dagger$ | 99.08 ± 0.69% | 14.51 | 92.34% | 87.76% / 82.20% | 82.20% / 21.96% / 95.17% | 7344.0 KB batch (74.8 ms V100 batch; `[PENDING: A100 BF16 bs=1]`) |
| ProntoQA v2 | `No-CoT SFT` | 95.96 ± 1.13% | — | — | — | — | `[PENDING: A100 BF16 bs=1]` |
| ProntoQA v2 | `CODI` (`k=6`) | `[PENDING — faithful CODI re-run]` | — | — | — | — | `[PENDING: A100 BF16 bs=1]` |
| ProsQA | `No-CoT SFT` | **99.87 ± 0.12%** | — | — | — | — | 10719.0 KB (183.3 ms) |
| ProsQA | `CODI` (`k=6`) | `[PENDING — faithful CODI re-run]` | — | — | — | — | — |
| ProsQA | `Route A′` (`R=5` local) | 97.00 ± 1.11% | 7.35 | 100.00% | 87.89% / 70.51% | 70.23% / 58.87% / 99.60% | 11103.4 KB (403.2 ms) |
| ProsQA | **Route B** (`CA 12/4`) | 96.60 ± 1.06% | 8.09 | **100.00%** | 89.03% / **72.85%** | **72.22% / 63.07% / 99.68%** | 11119.9 KB (414.2 ms) |
| ProsQA | `CoT SFT` | 96.53 ± 0.61% | — | — | — | — | 11881.0 KB (1023.7 ms) |
| ProsQA | `Token-MTP` (`c=5`) | 96.27 ± 1.22% | 8.33 | — | — | — | 12120.0 KB (433.6 ms) |
| ProsQA | `CoLaR + CA` (`12/4`)$^\dagger$ | 95.60 ± 1.06% | 8.71 | 98.45% | **94.99%** / 69.63% | 69.01% / 2.73% / 92.11% | 11162.4 KB (446.6 ms) |
| ProsQA | `CoLaR` (`c=5`)$^\dagger$ | 94.27 ± 1.29% | 7.46 | 97.54% | 84.06% / 60.82% | 59.69% / 1.93% / 82.46% | 11104.8 KB (390.3 ms) |

*(SFT Step Exact: `ProntoQA v2` `99.47%`, `ProsQA` `72.63%`; pre-answer KV: `ProsQA` `11670.2 / 10472.6 KB`, `ProntoQA v2` `[PENDING: A100 BF16 bs=1]`. $^\dagger$`CoLaR` / `CoLaR+CA` `ProbAll` and `Valid` are **pending EOS-supervised 4L probe re-evaluation**; do **not** treat current ratios vs. `Route B` as final.)*
