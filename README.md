# TinyAlign

An experimental framework for language model adaptation, preference optimisation and quantisation using a small character-level language model implemented in NumPy.

## Overview

TinyAlign investigates the fundamental mechanisms behind efficient language model development through controlled CPU-based experiments.

The project uses an instructor-provided language model containing approximately 26,000 parameters.

## Research Objectives

- Character-level language model pre-training
- Full fine-tuning
- Low-Rank Adaptation (LoRA)
- Catastrophic forgetting analysis
- Extended training and generalisation
- Direct Preference Optimisation (DPO)
- Low-bit weight quantisation
- Large language model memory estimation

## Datasets

| Dataset | Purpose |
|---|---|
| Tiny Shakespeare | Base model pre-training |
| Stanford Alpaca | Modern English domain adaptation |
| TruthfulQA | Preference optimisation |

## Technology Stack

- Python 3.12
- NumPy
- Pandas
- Matplotlib
- uv
- pytest
- Ruff

## Getting Started

Install the project dependencies:

```bash
uv sync
```

Verify the development environment:

```bash
uv run python scripts/00_verify_environment.py
```

Run automated tests:

```bash
uv run pytest
```

## Project Status

Under active development.

## Academic Context

Subject: Generative AI and LLM

Course Outcomes: CO4, CO6

Project 9: Adaptation, Preference Optimisation and Quantisation of a Small Language Model.

## Limitations

The model is intended for educational and experimental purposes. Its limited parameter count does not support reliable factual reasoning or production-grade language generation.# TinyAlign
