# 🛡️ Rakshaka-AI: Morphologically Shielded Cross-Lingual Toxicity Moderation

Official repository for **Rakshaka-AI: A Morphologically Shielded Cross-Lingual Transformer Architecture for Real-Time Adversarial Toxicity Moderation in Code-Mixed Dravidian Discourse** (Accepted at **ICADCML 2027**, Springer LNNS).

[![Conference](https://img.shields.io/badge/Conference-ICADCML%202027%20(Springer%20LNNS)-blue.svg)]()
[![Model](https://img.shields.io/badge/Model-XLM--RoBERTa--Base-orange.svg)]()
[![Languages](https://img.shields.io/badge/Languages-Tenglish%20|%20Tanglish%20|%20Manglish%20|%20Kanglish-green.svg)]()

---

## 📌 Overview

Standard multilingual transformers degrade sharply on Romanized code-mixed Dravidian social media comments (**Tenglish, Tanglish, Manglish, and Kanglish**) when users apply orthographic evasion attacks—such as whitespace injection (`d e n g e y`), punctuation delimiters (`v.e.d.a.v.a`), homoglyph/leetspeak substitution (`d3ng3y`), and vowel flooding (`pukuuuuu`).

**Rakshaka-AI** resolves sub-word tokenizer fragmentation by placing a low-latency **Phase-1 Morphological Pre-Defense Shield** in front of a fine-tuned **`xlm-roberta-base`** classifier and a precision-calibrated decision gate ($\tau = 0.70$).

### Architecture Pipeline
1. **Phase-1 Morphological Shield (`8.2 ms` mean latency):**
   - Lookahead RegEx normalization for URLs, mentions, zero-width characters, and vowel floods.
   - Prefix-indexed Levenshtein fuzzy reconstruction ($\tau_{\text{lev}} \le 0.25$) against a curated 450-root regional abusive lexicon ($V_{\text{abuse}}$).
   - **Safe-Slang Banter Guard** to protect positive regional fandom expressions (e.g., *thala, mass, kidu, adipoli, champesav*).
2. **Phase-2 Cross-Lingual Core (`52.6 ms` GPU inference):**
   - Fine-tuned `xlm-roberta-base` with SentencePiece tokenization.
3. **Precision-Calibrated Triaging ($\tau = 0.70$):**
   - `P(toxic) >= 0.70` (without Safe-Slang override) → **Auto-Delete** via Meta Instagram Graph API (`v21.0`).
   - `0.35 <= P(toxic) < 0.70` (or Safe-Slang override) → **Creator Review Queue**.
   - `P(toxic) < 0.35` → **Approve**.

---

## 📊 Experimental Results & Benchmarks

### 1. Overall Model Comparison (Held-Out Test Set, $n = 10,500$, 5 Seeds)

| Model Architecture | Clean F1 (%) | Adversarial Acc. (%) | Robustness Drop ($\Delta$) | Precision (%) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | 96.30 ± 0.05 | 51.14 ± 0.18 | -45.12% | 95.41 ± 0.08 |
| CNN-BiLSTM Baseline | 96.85 ± 0.22 | 58.40 ± 0.35 | -38.45% | 96.12 ± 0.18 |
| IndicBERT Baseline | 97.10 ± 0.19 | 62.75 ± 0.40 | -34.35% | 96.80 ± 0.15 |
| mBERT Baseline | 99.09 ± 0.08 | 68.30 ± 0.32 | -30.80% | 99.59 ± 0.04 |
| XLM-R Vanilla (No Shield) | 99.05 ± 0.09 | 71.15 ± 0.28 | -27.90% | 99.25 ± 0.06 |
| **Rakshaka-AI (Proposed)** | **98.43 ± 0.12** | **94.82 ± 0.24** | **-3.63%** | **99.39 ± 0.08** |

### 2. Per-Language Breakdown ($\tau = 0.70$, $n = 12,741$ Evaluation Split)

| Language Variety | Samples ($n$) | Precision (%) | Recall (%) | F1-Score (%) | Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Telugu-English (TEL) | 5,280 | 99.57% | 96.34% | 97.93% | 99.26% |
| English / General (ENG) | 3,491 | 98.45% | 93.76% | 96.05% | 94.76% |
| Tamil-English (TAM) | 2,485 | 99.83% | 98.10% | 98.96% | 98.47% |
| Malayalam-English (MAL)* | 1,485 | 100.00% | 100.00% | 100.00% | 100.00% |

*\*Near-saturated Malayalam scores reflect upsampling and repetition during class balancing.*

### 3. Triaging & Decision Gate Distribution ($n = 12,741$)

| Ground Truth Label | Approved | Auto-Delete ($\tau \ge 0.70$) | Creator Review Queue | Total |
| :--- | :---: | :---: | :---: | :---: |
| Non-Toxic ($y = 0$) | 6,313 | 42 | 16 | 6,371 |
| Toxic ($y = 1$) | 168 | 6,152 | 50 | 6,370 |
| **Total Intercepted** | **6,481** | **6,194** | **66** | **12,741** |

### 4. Normalization & Adversarial Ablation ($n = 1,000$ Perturbed Subset)
- **Unshielded XLM-R (Raw Adversarial):** `95.30%`
- **Basic RegEx-Only Normalization + XLM-R:** `90.60%`
- **Shield Normalization (RegEx + Levenshtein) + XLM-R:** `93.40%` (`+2.80%` gain over RegEx-only)
- **Naturally Obfuscated Subset ($n = 3,803$):** Unshielded XLM-R achieves `95.85%` vs. `89.27%` with shield normalization, evidencing an over-normalization trade-off on benign colloquial expressions.

### 5. Burst-Load Concurrency & Real-Time Deployment Profiling
- **Concurrent Request Benchmark (Local GPU, 100 requests, 0 errors):**
  - Concurrency = 1: `94.37 req/s` | Mean: `10.5 ms` | P95: `13.4 ms`
  - Concurrency = 10: `65.29 req/s` | Mean: `150.1 ms` | P95: `173.7 ms`
  - Concurrency = 25: `70.94 req/s` | Mean: `324.4 ms` | P95: `514.7 ms`
- **Live AWS `ap-south-1` + Meta Instagram Graph API (`v21.0`):**
  - End-to-end turnaround: `181.2 ± 16.5 ms` (P95: `218.2 ms`; local compute: `60.8 ms`).
  - Live Validation Safety ($n = 500$): `0` false deletions across 342 non-toxic comments (exact one-sided 95% Clopper-Pearson upper bound: $\le 0.87\%$).

### 6. Zero-Shot External Transfer (DravidianCodeMix, $n = 1,000$)
- **Recall:** `86.50%` | **Precision:** `29.22%` | **F1-Score:** `43.69%` | **Accuracy:** `38.90%`
*(Reflects cross-domain label mapping divergence and distribution shift).*

---

## 📂 Dataset Summary

A class-balanced **70,000-comment** Pan-South Indian corpus (`35,000` toxic / `35,000` non-toxic) partitioned strictly **pre-augmentation** into a **70:15:15** Train/Validation/Test split:

| Language Variety | Total | Train (70%) | Val (15%) | Test (15%) |
| :--- | :---: | :---: | :---: | :---: |
| Tenglish (Telugu-English) | 25,000 | 17,500 | 3,750 | 3,750 |
| Tanglish (Tamil-English) | 20,000 | 14,000 | 3,000 | 3,000 |
| Manglish (Malayalam-English) | 15,000 | 10,500 | 2,250 | 2,250 |
| Kanglish (Kannada-English) | 10,000 | 7,000 | 1,500 | 1,500 |
| **Total** | **70,000** | **49,000** | **10,500** | **10,500** |

- **Inter-Annotator Agreement:** $\kappa_{\text{macro}} = 0.855$ across a 7,000-comment double-annotated pool.
- **Privacy & Ethics:** All PII (usernames, profile URLs, handles) was stripped and salted via SHA-256 hashing.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/Ammani28/Toxic-Comment-Detection.git](https://github.com/Ammani28/Toxic-Comment-Detection.git)
cd Toxic-Comment-Detection

# 2. Install dependencies
pip install torch transformers pandas scikit-learn requests datasets

# 3. Configure environment variables (for live Instagram moderation)
export META_ACCESS_TOKEN="YOUR_META_GRAPH_API_TOKEN"
export IG_MEDIA_ID="YOUR_INSTAGRAM_MEDIA_ID"
