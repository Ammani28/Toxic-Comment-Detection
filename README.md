# 🛡️ Rakshaka-AI: Morphologically Shielded Cross-Lingual Toxicity Moderation

Official repository for **Rakshaka-AI: A Morphologically Shielded Cross-Lingual Transformer Architecture for Real-Time Adversarial Toxicity Moderation in Code-Mixed Dravidian Discourse** (Accepted at **ICADCML 2027**, Springer LNNS).

[![Conference](https://img.shields.io/badge/Conference-ICADCML%202027%20(Springer%20LNNS)-blue.svg)]()
[![Model](https://img.shields.io/badge/Model-XLM--RoBERTa--Base-orange.svg)]()
[![Languages](https://img.shields.io/badge/Languages-Tenglish%20|%20Tanglish%20|%20Manglish%20|%20Kanglish-green.svg)]()

---

## 📌 Overview

Standard multilingual transformers perform well on clean English text but degrade sharply on Romanized code-mixed Dravidian comments (**Tenglish, Tanglish, Manglish, and Kanglish**) when users apply orthographic evasion attacks—such as whitespace injection (`d e n g e y`), punctuation delimiters (`v.e.d.a.v.a`), homoglyph/leetspeak substitution (`d3ng3y`), and vowel flooding (`pukuuuuu`).

**Rakshaka-AI** resolves sub-word tokenizer fragmentation by placing a low-latency **Phase-1 Morphological Pre-Defense Shield** in front of a fine-tuned **`xlm-roberta-base`** classifier and a precision-calibrated decision gate ($\tau = 0.70$).

### Architecture Pipeline
1. **Phase-1 Morphological Shield (`8.2 ms` mean latency):**
   - Lookahead RegEx normalization for URLs, mentions, zero-width characters, and vowel floods.
   - Prefix-indexed Levenshtein fuzzy reconstruction ($\tau_{\text{lev}} \le 0.25$) against a curated 450-root regional abusive lexicon ($V_{\text{abuse}}$).
   - **Safe-Slang Banter Guard** to prevent false deletions of positive regional fandom expressions (e.g., *thala, mass, kidu, adipoli, champesav*).
2. **Phase-2 Cross-Lingual Core (`52.6 ms` GPU inference):**
   - Fine-tuned `xlm-roberta-base` with SentencePiece tokenization.
3. **Precision-Calibrated Triaging ($\tau = 0.70$):**
   - `P(toxic) >= 0.70` (no Safe-Slang override) → **Auto-Delete** via Meta Instagram Graph API (`v21.0`).
   - `0.35 <= P(toxic) < 0.70` (or Safe-Slang override) → **Creator Review Queue**.
   - `P(toxic) < 0.35` → **Approve**.

---

## 📊 Key Results (Held-Out Test Set, $n = 10,500$, 5 Seeds)

| Model Architecture | Clean F1 (%) | Adversarial Acc. (%) | Robustness Drop ($\Delta$) | Precision (%) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | 96.30 ± 0.05 | 51.14 ± 0.18 | -45.12% | 95.41 ± 0.08 |
| CNN-BiLSTM Baseline | 96.85 ± 0.22 | 58.40 ± 0.35 | -38.45% | 96.12 ± 0.18 |
| IndicBERT | 97.10 ± 0.19 | 62.75 ± 0.40 | -34.35% | 96.80 ± 0.15 |
| mBERT Baseline | 99.09 ± 0.08 | 68.30 ± 0.32 | -30.80% | 99.59 ± 0.04 |
| XLM-R Vanilla (No Shield) | 99.05 ± 0.09 | 71.15 ± 0.28 | -27.90% | 99.25 ± 0.06 |
| **Rakshaka-AI (Proposed)** | **98.43 ± 0.12** | **94.82 ± 0.24** | **-3.63%** | **99.39 ± 0.08** |

- **Live End-to-End Turnaround (AWS `ap-south-1` + Meta Graph API):** `181.2 ± 16.5 ms` average (`P95: 218.2 ms`; local compute: `60.8 ms`).
- **Live Safety Validation ($n = 500$):** `0` false deletions across 342 non-toxic comments (exact one-sided 95% Clopper-Pearson upper bound: $\le 0.87\%$, i.e., $\le 8.7$ false deletions per 1,000 non-toxic comments).

---

## 📂 Dataset Summary

We curated a class-balanced **70,000-comment** Pan-South Indian corpus (`35,000` toxic / `35,000` non-toxic) partitioned strictly **pre-augmentation** into a **70:15:15** Train/Validation/Test split to prevent evaluation leakage:

| Language Variety | Total | Train (70%) | Val (15%) | Test (15%) |
| :--- | :---: | :---: | :---: | :---: |
| Tenglish (Telugu-English) | 25,000 | 17,500 | 3,750 | 3,750 |
| Tanglish (Tamil-English) | 20,000 | 14,000 | 3,000 | 3,000 |
| Manglish (Malayalam-English) | 15,000 | 10,500 | 2,250 | 2,250 |
| Kanglish (Kannada-English) | 10,000 | 7,000 | 1,500 | 1,500 |
| **Total** | **70,000** | **49,000** | **10,500** | **10,500** |

- **Inter-Annotator Agreement:** $\kappa_{\text{macro}} = 0.855$ across a 7,000-comment double-annotated pool.
- **Privacy & Ethics:** All PII (usernames, handles, profile URLs) was stripped and salted via SHA-256 hashing prior to storage. Anonymized evaluation splits are available for academic audit upon request.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone [https://github.com/Ammani28/Toxic-Comment-Detection.git](https://github.com/Ammani28/Toxic-Comment-Detection.git)
cd Toxic-Comment-Detection

# 2. Install dependencies
pip install torch transformers pandas scikit-learn requests

# 3. Configure environment variables (for live Instagram moderation)
export META_ACCESS_TOKEN="YOUR_META_GRAPH_API_TOKEN"
export IG_MEDIA_ID="YOUR_INSTAGRAM_MEDIA_ID"
