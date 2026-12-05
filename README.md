---
title: Medical Finance Moe
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---

# Medical · Finance Mixture of Experts

## Overview

This project is a Mixture-of-Experts system that classifies each user query
with a fine-tuned DeBERTa router and sends it to a specialized medical or
finance language model. It was built to demonstrate accurate domain routing,
specialized answers, and transparent expert-load monitoring when terminology
overlaps across professional fields.

## Architecture

```text
Query → Router (DeBERTa-v3-base, 86M) → Medical Expert (Meditron3-Gemma2-2B)
                                       → Finance Expert (Qwen2.5-3B-Instruct)
```

The router returns a domain, confidence, and both domain scores. The selected
expert then generates the final response while the system tracks how many
queries each expert has handled.

## Why Medical + Finance

Medical and finance questions often share terminology, making keyword-only
routing unreliable. Words such as exposure, yield, margin, discharge, stress,
bond, and premium can describe either a clinical concept or a financial
concept depending on the surrounding query. A trained router is therefore
needed to use context rather than simply matching domain-specific words.

## Hardware Requirements

All three models run simultaneously on a single NVIDIA T4 GPU (16 GB VRAM)
using 4-bit quantisation.

| Component | Model | Size | Precision | VRAM |
|---|---|---:|---|---:|
| Router | DeBERTa-v3-base | 86M | FP16 | 0.38 GB |
| Medical Expert | Meditron3-Gemma2-2B | 2B | 4-bit | ~2.5 GB |
| Finance Expert | Qwen2.5-3B-Instruct | 3B | 4-bit | ~2.0 GB |
| Overhead | — | — | — | ~0.5 GB |
| **Total** | | | | **~4.92 GB** |

Without 4-bit quantisation, FP16 footprint would reach ~10 GB, risking OOM errors.

## Validation

- 80/20 stratified train/validation split
- Validation every epoch; best checkpoint selected on F1 macro
- Best checkpoint: epoch 8, validation F1 = 0.950
- Separate held-out benchmark: 40 queries (15 medical, 15 finance, 10 ambiguous)

## Results

### Router Benchmark (40 held-out queries)

| Metric | Value |
|---|---|
| Overall Accuracy | 97.5% (39/40) |
| F1 Macro | 0.975 |
| Medical Precision | 1.00 |
| Medical Recall | 0.95 |
| Medical F1 | 0.97 |
| Finance Precision | 0.95 |
| Finance Recall | 1.00 |
| Finance F1 | 0.98 |

One failure: "How is the premium for a health insurance plan calculated?" was
routed to finance — explainable since "premium" is primarily a finance term.

### Full Pipeline Benchmark

| Metric | Value |
|---|---|
| Correct routing + response | 39/40 (97.5%) |
| Average medical expert latency | 4.65s |
| Average finance expert latency | 10.65s |
| Peak VRAM (all 3 models loaded) | 4.92 GB / 16 GB |

### Comparison Study: Dataset Size vs Accuracy

| Dataset | Accuracy | F1 Macro | Med F1 | Fin F1 |
|---|---|---|---|---|
| 50 examples | 85.0% | 0.850 | 0.850 | 0.850 |
| 100 examples | **97.5%** | **0.975** | **0.970** | **0.980** |
| 200 examples | 85.0% | 0.849 | 0.833 | 0.864 |

Key finding: 100 examples is the sweet spot. 200 examples introduced noise —
validation loss oscillated and generalisation dropped. Data quality > data quantity.

## How to Run

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Train and save the router:

   ```bash
   python router/train_router.py
   ```

3. Run the held-out benchmark:

   ```bash
   python benchmark.py
   ```

4. Launch the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Models

| Model | Size | Domain | HuggingFace |
|---|---:|---|---|
| DeBERTa-v3-base | 86M | Router | [microsoft/deberta-v3-base](https://huggingface.co/microsoft/deberta-v3-base) |
| Meditron3-Gemma2-2B | 2B | Medical | [EPFLiGHT/Meditron3-Gemma2-2B](https://huggingface.co/EPFLiGHT/Meditron3-Gemma2-2B) |
| Qwen2.5-3B-Instruct | 3B | Finance | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |

## Router Training Dataset

Hosted on Kaggle: [sarveshg2005/moe-router-final](https://www.kaggle.com/datasets/sarveshg2005/moe-router-final)

## Live Demo

Deployed on Streamlit Community Cloud. Router runs live on CPU. Expert answers
served from pre-generated cache (20 answers from Kaggle T4).