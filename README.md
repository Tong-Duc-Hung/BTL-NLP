# Structured Knowledge Graph Construction from English Text

- **Author:** Tong Duc Hung
- **Student ID:** 23021570
- **Class:** NLP (`2627I_INT3406_1`)
- **Dataset:** WebNLG+ 2020 English (`GEM/web_nlg`)

## Overview

This repository contains the source code, execution logs, and final report for end-to-end **Text-to-Triples** extraction and **Knowledge Graph (KG) construction** from English text, comparing two approaches:

1. **Track 1 — From-Scratch Transformer Encoder–Decoder (Pure PyTorch):** Implements a Vaswani et al. Base model (`6L–512`) and an improved compact Pre-LN architecture (`4L–384`) with a Dedicated Pointer-Generator Copy Head, De-camelCase predicate mapping, Source-Order linearization, Dynamic Delexicalization, and R-Drop.
2. **Track 2 — Compact Pretrained LLM (`< 3B`):** Fine-tunes `openbmb/MiniCPM5-2B` (`2.54B` parameters) using Source-Order linearization, All-Linear LoRA, NEFTune, on-policy NLL-Regularized DPO, and Beam-4 decoding.
3. **Global KG Merging:** Deduplicates and merges document-level test predictions into a unified directed multi-relational Knowledge Graph.

## Repository Structure

```text
BTL-NLP/
├── README.md
├── Nhom20.pdf                         # Final IEEE-format report
├── track1_transformer_scratch.ipynb   # Track 1 code, logs & evaluation outputs
└── track2_minicpm_sft_dpo.ipynb       # Track 2 code, logs & evaluation outputs
```

*(Full training logs, evaluation metrics, error analysis, and plots are preserved directly in the notebook cell outputs.)*

## Generated Outputs & Artifacts (Google Drive)

Due to GitHub file-size limits, all generated checkpoints, LoRA adapters, prediction files, figures, and merged Knowledge Graphs are hosted separately by track on Google Drive: **[Download Outputs from Google Drive](https://drive.google.com/drive/folders/1FtmuEz_h62DbjvlEgKcFxj3d-im7ixKc?usp=sharing)**

- **`track1_output.zip` (Track 1 — From-Scratch Transformer):** Includes `tokenizer_bpe.json`, `predicate_mapper.json`, model checkpoints (`best_single.pt`), test predictions (`test_predictions.jsonl`), evaluation summaries (`result_summary.json`, `track1_complete_report.json`, `ieee_track1_complete_summary.md`), `qualitative_examples.json`, 5 figures (`fig1`–`fig5`), and merged KG exports (`merged_kg_test.graphml`, `merged_kg_test.json`).
- **`track2_output.zip` (Track 2 — MiniCPM5-2B SFT + DPO):** Includes `config.json`, `webnlg_core.py`, DPO preference pairs, LoRA adapters (including the selected DPO adapter at step 81), test/validation predictions, evaluation reports, figures, and merged KG exports (TSV & JSON).

## Summary of Main Results (Official Test Set)

- **Track 1 (From-Scratch Transformer):** Improved strict Full-Triple Micro-F1 from **26.97%** (Baseline `6L–512`) to **45.64%** (Proposed `4L–384` + Pointer Copy) with 60.45% fewer parameters.
- **Track 2 (`MiniCPM5-2B`):** Improved strict Full-Triple Micro-F1 from **47.76%** (M0 Baseline SFT) to **61.35%** (M3 SFT + DPO + Beam-4).
- **Merged Global KG (M3):** Consolidated test predictions into **1,630 unique triples** across **1,008 entities** and **353 predicates** (70.19% duplicate reduction).

## How to Run

1. **Track 1:** Upload `track1_transformer_scratch.ipynb` to Kaggle (`1x Tesla T4`, Internet ON) and run all cells sequentially.
2. **Track 2:** Upload `track2_minicpm_sft_dpo.ipynb` to Kaggle (`2x Tesla T4`, Internet ON) and run all cells sequentially.