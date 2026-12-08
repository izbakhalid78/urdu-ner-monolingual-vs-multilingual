# Monolingual vs. Multilingual Transformers for Urdu Named Entity Recognition (NER)

## Overview
This project investigates whether a **monolingual Urdu Transformer** (`farahadeeba/urdu-bert-64k`) outperforms a **multilingual Transformer** (`xlm-roberta-base`) on everyday Urdu Named Entity Recognition (NER). Using the `mirfan899/urdu-ner` corpus, both models were fine-tuned under identical hyperparameters and evaluated with entity-level precision, recall, and F1, followed by a qualitative linguistic error analysis.

## Dataset
- **Corpus:** [`mirfan899/urdu-ner`](https://huggingface.co/datasets/mirfan899/urdu-ner) (33,748 annotated sentences: 18,172 train / 7,788 validation / 7,788 test)
- **Entity Classes (8):** `PERSON`, `ORGANIZATION`, `LOCATION`, `DESIGNATION`, `DATE`, `TIME`, `NUMBER`, and `O`

## Experimental Setup
To ensure a controlled comparison, both models were fine-tuned on a T4 GPU with identical settings:
- **Learning Rate:** `2e-5`
- **Batch Size:** `16`
- **Epochs:** `3`
- **Max Sequence Length:** `128` (first-subword label alignment)
- **Evaluation Metric:** Entity-level Precision, Recall, and F1 via `seqeval`

## Results

| Model | Pretraining Scope | Precision | Recall | F1 Score | Training Time (3 Epochs) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`xlm-roberta-base`** | Multilingual (100 languages) | **0.7771** | **0.8102** | **0.7933** | ~15m 46s |
| **`farahadeeba/urdu-bert-64k`** | Monolingual (Urdu) | 0.7707 | 0.8098 | 0.7897 | **~7m 40s** |

### Key Findings
1. **Competitive Cross-Lingual Transfer:** `xlm-roberta-base` slightly outperforms `farahadeeba/urdu-bert-64k` by **+0.0036 F1** (`0.7933` vs. `0.7897`), demonstrating that multilingual representations transfer effectively to Urdu token classification.
2. **Compute Efficiency:** `urdu-bert-64k` achieves nearly identical recall (`0.8098` vs. `0.8102`) in **roughly half the training time** (~7.7 min vs. ~15.8 min) due to a smaller, language-specific vocabulary (`64k` vs. `250k`).

## Linguistic Error Analysis
Inspecting model disagreements on the test set highlights three core challenges in Urdu NER:
- **Transliterated English Entities & Token Fragmentation:** When English brand names are written in Perso-Arabic script and split across characters (e.g., `و اٹس ایپ` for *WhatsApp*), `xlm-roberta-base` accurately identifies `ORGANIZATION`, whereas `urdu-bert-64k` misses the entity (`O`).
- **Occupational & Administrative Designations:** `urdu-bert-64k` shows stronger lexical sensitivity to Urdu administrative roles (e.g., tagging `وکیل` / *lawyer* and `ایجنٹ` / *agent* as `DESIGNATION`), whereas `xlm-roberta-base` occasionally fragments multi-word titles (`پولیٹکل ایجنٹ` → `ORGANIZATION` + `O`).
- **Corpus Annotation Noise:** Gold-standard inconsistencies (such as non-entities like `دیدہ زیب ماسک` tagged as `PERSON`, or split initialisms like `ایف ا ئی ا ر` for *FIR*) create an empirical ceiling around ~0.79 F1 for both architectures.

## Repository Structure
- `urdu_ner_experiment.ipynb` — End-to-end Google Colab notebook covering dataset inspection, subword label alignment, fine-tuning, evaluation, and error analysis.
- `README.md` — Experimental design, benchmark results, and linguistic analysis.

## Related Work
- Zafar, A., Ashraf, S., & Nowaczyk, S. (2025). *From Courtroom to Corpora: Building a Name Entity Corpus for Urdu Legal Texts*. In Proceedings of RANLP 2025 (pp. 1396–1405).
