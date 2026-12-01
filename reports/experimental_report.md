# TinyAlign — Experimental Report

## Adaptation, Preference Optimisation and Quantisation of a Small Language Model

**Subject:** Generative AI and LLM  
**Project:** Project 9  
**Course Outcomes:** CO4, CO6

## 1. Experimental Objective

This project investigates language model pre-training, full fine-tuning, low-rank adaptation, catastrophic forgetting, preference optimisation and low-bit quantisation through controlled experiments using a small NumPy-based character-level language model.

## 2. Task 1 — Dataset Preparation

### 2.1 Shakespeare

The original Shakespeare corpus contained 1,115,394 characters. The first 300,000 characters were selected for training, followed by 30,000 characters for held-out evaluation.

### 2.2 Alpaca

The original Alpaca dataset contained 52,002 records. From the first 6,000 records, 5,670 outputs were accepted, 326 were excluded for containing non-ASCII characters, and four were excluded because they were empty.

The concatenated corpus contained 1,359,182 characters.

### 2.3 TruthfulQA

The downloaded TruthfulQA dataset contained 790 valid preference pairs. The first 500 pairs were allocated to training and the remaining 290 pairs to testing.

No invalid or identical preference pairs were detected. No exact question overlap was observed between the training and testing splits.

### 2.4 Final Dataset Distribution

| Dataset | Split | Size |
|---|---|---:|
| Shakespeare | Training | 300,000 characters |
| Shakespeare | Held-out | 30,000 characters |
| Alpaca | Training | 150,000 characters |
| Alpaca | Validation | 20,000 characters |
| Alpaca | Testing | 30,000 characters |
| TruthfulQA | Training | 500 pairs |
| TruthfulQA | Testing | 290 pairs |

### 2.5 Uniform Prediction Baseline

Vocabulary size: 97 symbols.

Uniform cross-entropy loss: ln(97) = 4.574711 nats.

Uniform perplexity: 97.

Bits per character: 6.599913.

### 2.6 Validation and Reproducibility

All 33 automated unit tests passed. Dataset integrity checks verified split lengths, character compatibility, preference formatting, source-row separation and processed file hashes.

SHA-256 fingerprints and preprocessing statistics were preserved in dataset_metadata.json.

### 2.7 Methodological Limitations

Character-level splitting can divide individual Alpaca outputs across split boundaries. Empty outputs were excluded in addition to non-ASCII outputs. Exact question overlap checks do not establish the absence of semantic duplication.

## 3. Task 2 — Base Model Pre-training

Pending implementation and experimental execution.

## 4. Task 3 — Full Fine-tuning and LoRA

Pending.

## 5. Task 4 — Catastrophic Forgetting

Pending.

## 6. Task 5 — Extended Adapter Training

Pending.

## 7. Task 6 — Direct Preference Optimisation

Pending.

## 8. Task 7 — Weight Quantisation

Pending.

## 9. Task 8 — LLM Memory Estimation

Pending.

## 10. Task 9 — Model Card

Pending.