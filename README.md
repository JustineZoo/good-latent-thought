# What Makes a Good Latent Thought for Reasoning?

This repository studies how to compress a reasoning trace into latent steps that a language model can generate and a decoder can recover. It includes training code, evaluation tools and controlled synthetic tasks.

## Results status

**No benchmark scores are currently cleared for citation.** Earlier tables have been withdrawn while we check the saved weights, evaluation code and supporting records.

| Evaluation | Status |
| --- | --- |
| GSM8K-Aug, SVAMP, GSM-Hard and MultiArith | Full-split evaluation of saved models and matched GSM8K-Aug timing are pending. |
| CODI on GSM8K-Aug | Training and probing under protocol v2 are pending. Earlier checkpoints use a different protocol. |
| ProntoQA v2 | Answer accuracy and matched timing are pending for the non-CODI models. CODI is excluded pending investigation of training instability. |
| ProsQA | Prompt-only heuristics performed well enough to fail the shortcut audit. Accuracy alone cannot establish that a model followed the reasoning steps. |
| Synthetic controls, earlier codec experiments and probe comparisons | Historical measurements remain outside the current comparison. |

## Key Ideas

1. **Compute-Aware Codec-Gen** encodes each chunk independently. On arithmetic traces, it uses different compression rates for expressions and intermediate results. Stage 2 trains a generator against the frozen codec only after Stage 1 meets the development reconstruction threshold.
2. **Step decodability** asks how much of the reference trace can be recovered from generated latents. The CoLaR probe separates reconstruction, teacher-forced generation and free-running generation. The CODI probe measures free-running decodability.
3. **Shortcut audits** test whether simple features of the prompt predict the answer without using a reasoning trace. The [ProntoQA](scripts/audit_prontoqa_shortcut.py) and [ProsQA](scripts/audit_prosqa_shortcut.py) checks use task-specific heuristics.

## Evaluation protocol

- **Accuracy.** Count every example in the full test split, including unparseable predictions. Use the [numeric and text graders](dlm/eval/gsm8k_metrics.py) and report parse counts alongside accuracy.
- **Comparisons.** Use three training seeds, list each seed's result and report the mean and sample standard deviation (`ddof=1`). Select checkpoints using validation data only. For CODI v2, evaluate the fixed final checkpoint and keep validation peaks for diagnosis.
- **Efficiency.** Report generated latent steps, KV-cache size, synchronized single-example latency and batched latency separately. Identify the device, precision and batch size.
- **Baseline scope.** The controlled comparison uses Llama-3.2-1B-Instruct with seven LoRA targets. Fixed-compression CoLaR uses greedy decoding. These choices limit direct comparisons with published scores.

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

The commands below illustrate individual runs. They use different training budgets and do not constitute a matched comparison. Use a fresh output directory for each protocol and seed.

### 1. Shortcut Audits (ProsQA / ProntoQA)

```bash
# ProsQA (downloads whynlp/prosqa unless --local-path is provided)
python -m scripts.audit_prosqa_shortcut --split test

# ProntoQA (requires Coconut prontoqa_test.json locally)
python -m scripts.audit_prontoqa_shortcut --split test --local-path data/prontoqa/prontoqa_test.json
```

### 2. Compute-Aware Codec-Gen — train the chunk-local codec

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

### 3. Compute-Aware Codec-Gen — train the generator

Proceed only if the codec passed the development reconstruction gate (`gate_passed` is `true` in the checkpoint).

```bash
python -m dlm.train.train_colar_codec_gen \
  --codec-ckpt outputs/route_b_codec_s0/codec_final.pt \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --max-n-latent-forward 64 \
  --epochs 3 --batch-size 256 --micro-batch-size 4 --lr 1e-4 --seed 0 \
  --out-dir outputs/route_b_gen_s0
```

### 4. CoLaR, CODI, Token-MTP and SFT examples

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

# CODI v2 on GSM8K-Aug, one training seed
python -m dlm.train.train_codi \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k --recipe faithful --protocol v2 --n-latents 6 --kd-weight 20 \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --epochs 10 --batch-size 128 --micro-batch-size 8 --eval-batch-size 32 \
  --lr 8e-4 --no-grad-ckpt --seed 0 --out-dir outputs/codi_v2_10ep_s0

# Token-MTP baseline (c=5)
python -m dlm.train.train_phase2_token_mtp \
  --c 5 --epochs 10 --seed 0 --out-dir outputs/mtp_c5_10ep_s0

# Standard CoT / No-CoT SFT baselines
python -m dlm.train.train_llm_baseline --mode cot --epochs 3 --seed 0 --out-dir outputs/sft_cot_s0
python -m dlm.train.train_llm_baseline --mode no_cot --epochs 3 --seed 0 --out-dir outputs/sft_nocot_s0
```

### 5. Unified 4-Layer Probe, OOD Math, & Synchronized `bs=1` Latency Suite

```bash
# CoLaR probe with EOS stopping, snapshots and efficiency measurements
python -m dlm.eval.eval_phase2_suite \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --dataset gsm8k \
  --probe-eos-stop --run-dirs outputs/colar_ca_s0 outputs/colar_c4_s0

# Free-running probe on the fixed final CODI v2 weights
python -m dlm.eval.eval_codi_probe \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --eos-fixed --probe-steps 20000 --batch-size 16 --max-cot-len 192 \
  --run-dirs outputs/codi_v2_10ep_s0

# OOD math + bs=1 KV/latency benchmark
python -m scripts.eval_m3_efficiency_ood \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --colar-dirs outputs/colar_ca_s0 \
  --codec-gen-dirs outputs/route_b_gen_s0

# Re-evaluation writes metrics in the run directories. Use copies to preserve prior files.
python -m scripts.refresh_affected_evals \
  --model-name meta-llama/Llama-3.2-1B-Instruct \
  --stage2-dirs outputs/route_b_gen_s0 \
  --colar-dirs outputs/colar_ca_s0
```

*(For non-GSM8K datasets, pass `--dataset prosqa` or `--dataset prontoqa` to the training scripts in §§2–4 with `--{prosqa,prontoqa}-{train,val,test}` pointing to Coconut-format JSON splits; `eval_phase2_suite`, `eval_codi_probe`, `eval_m3_efficiency_ood`, and `refresh_affected_evals` read `data/{prosqa,prontoqa}/{prosqa,prontoqa}_{train,test}.json` by default.)*

## Synthetic Concept-Reasoning Benchmark (`reproduce/`)

> **Credit boundary:** The synthetic concept-reasoning suite (`reproduce/`, `dlm/concept/`, `dlm/generators/`, `configs/`, and synthetic `tests/`) builds on the prior synthetic concept-reasoning codebase. The LLM latent-reasoning tracks (`dlm/models/{llm_codec,codec_colar_gen,phase2_colar,codi,phase2_token_mtp}.py`, `dlm/data/{gsm8k_aug,ood_math,prontoqa_nl,prosqa,chunking}.py`, `dlm/eval/{colar_probe,eval_phase2_suite,eval_codi_probe,gsm8k_metrics}.py`, `scripts/audit_*_shortcut.py`, and the LLM training scripts) are new additions built on top of that base.

The synthetic tasks generate data procedurally and use exact oracles.

### Checkpoints and evaluation

External checkpoint release is pending. If you already have local weights, verify them against [configs/checkpoints.json](configs/checkpoints.json) before evaluation.

```bash
# Verify local checkpoints for the compression experiment
python -m scripts.checkpoints verify --claim compression --root checkpoints

# Evaluate a claim (add --n 2 --depths 2 --T 2 --device cpu for a fast CPU smoke check)
python -m reproduce.evaluate --claim compression \
  --checkpoint-root checkpoints --out outputs/compression.json
```

The `--claim` option selects an experiment group in [configs/main.json](configs/main.json). Available groups are `compression`, `structure`, `capacity`, `refinement`, `walker`.

```bash
# Mechanism probes & retraining on synthetic tasks
python -m reproduce.probe --model s5_ar_r32_k8 --probe prefix \
  --checkpoint-root checkpoints --out outputs/prefix.json
python -m reproduce.probe --model walker_diffusion_r3 --probe context \
  --checkpoint-root checkpoints --out outputs/context.json
python -m reproduce.train --model s5_ar_r16_k4 --seed 1 \
  --checkpoint-root checkpoints --out outputs/s5_ar_r16_k4_s1.pt
```
