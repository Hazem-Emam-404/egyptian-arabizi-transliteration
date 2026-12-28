<div align="center">

# Egyptian Arabizi to Egyptian Arabic Transliteration

**From-scratch neural sequence-to-sequence pipeline trained on 542,947 documents — zero external data, zero pretrained weights.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Try_it_Now-2563EB?style=for-the-badge&logo=streamlit&logoColor=white)](https://egyptian-arabizi-transliteration-gn56bixdbq8xfusvbpabxc.streamlit.app/)
[![Final Competition CER](https://img.shields.io/badge/Final_Competition_CER-0.02194_(2.19%25)-2E7D5B?style=for-the-badge)](./assets/cer_progression.png)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging_Face-Model_Weights-D97706?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/HazemEmam404/egyptian-arabizi-transliteration)
[![PyTorch](https://img.shields.io/badge/PyTorch-From_Scratch-1F3A5F?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-542k_Docs_(Zero_External)-4A7FB5?style=for-the-badge)](#)

</div>

---

This project builds an **Egyptian Arabizi (Franco-Arabic) to Egyptian Arabic transliteration system**. Because Egyptian speakers often type online using Latin letters, sound numerals (`2, 3, 5, 6, 7, 9`), inconsistent spellings (`7abibi / 7abiby / habibi`), and mixed English words, the system converts raw Arabizi text—from short chat messages to long multi-line documents—into clean **Egyptian Arabic script** while keeping the original colloquial dialect, punctuation, and English acronyms intact (rather than translating into Modern Standard Arabic).

**How it works:** Input text is cleaned without dropping Arabizi cues, split safely at sentence/word boundaries, tokenized with a custom **16k Subword SentencePiece BPE** model (`0%` OOV), and decoded by a **2-stage bidirectional ensemble**. First, a **Macaron Conformer** and a **Deep Pre-LN Transformer** jointly generate top candidate beams Left-to-Right; then a **Right-to-Left Conformer** rescores those beams in parallel so right-side context fixes early decoding mistakes.

**How it was trained:** Developed for a competitive NLP benchmark under strict from-scratch rules (**`542,947` paired documents, zero external data, zero pretrained weights**). Each model was trained in stages—starting from full-scale line-split training (`4.54M` pairs), followed by flattened single-line document fine-tuning with EMA and low label smoothing, plus differential-LR training for the R2L reranker—reaching a **final competition CER of `0.02194` (2.194%)**.

---

## ⚡ Demo Showcase

**[Try the Live Interactive Demo &rarr;](https://egyptian-arabizi-transliteration-gn56bixdbq8xfusvbpabxc.streamlit.app/)**

<div align="center">
  <img src="assets/demo_animation.gif" alt="Animated Egyptian Arabizi to Egyptian Arabic Demo" width="100%"/>
</div>

<br/>

<table align="center" width="100%">
  <thead>
    <tr>
      <th align="left">Input (Egyptian Arabizi / Franco)</th>
      <th align="right">Model Output (Egyptian Arabic)</th>
      <th align="center">Highlight</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>ana 3ayz aroo7 el gam3a</code></td>
      <td dir="rtl" align="right">&#x200F;أنا عايز أروح الجامعة</td>
      <td align="center">Keeps Egyptian dialect</td>
    </tr>
    <tr>
      <td><code>enta 3amel eh?</code></td>
      <td dir="rtl" align="right">&#x200F;انت عامل ايه؟</td>
      <td align="center">Maps <code>?</code> &rarr; <code>؟</code></td>
    </tr>
    <tr>
      <td><code>ana mesh fahm el mawdoo3</code></td>
      <td dir="rtl" align="right">&#x200F;أنا مش فاهم الموضوع</td>
      <td align="center">Maps <code>3</code> &rarr; ع</td>
    </tr>
    <tr>
      <td><code>momken tesa3edny?</code></td>
      <td dir="rtl" align="right">&#x200F;ممكن تساعدني؟</td>
      <td align="center">Exact match</td>
    </tr>
    <tr>
      <td><code>el PDF da feeh kol el tafaseel 3an el project bta3na</code></td>
      <td dir="rtl" align="right">&#x200F;الـPDF ده فيه كل التفاصيل عن مشروعنا</td>
      <td align="center">Preserves acronym</td>
    </tr>
  </tbody>
</table>

---

## 🏗️ Final Model Architecture

<div align="center">
  <img src="assets/architecture.png" alt="Two-Stage Bidirectional Transliteration Pipeline" width="100%"/>
</div>

- **Stage 1 — L2R Joint Beam Search:** Runs **Model 3 (Macaron Conformer, `69.7M`, weight `0.58`)** and **Model 2 (Deep Pre-LN Transformer, `52.3M`, weight `0.42`)** together step-by-step with KV-caching over a shared 16k BPE vocabulary.
- **Stage 2 — R2L Parallel Reranking:** Reverses the top candidate beams (`[BOS, y_T..y_1, EOS]`) and rescores them in one fast GPU pass with **Model 5 (Right-to-Left Conformer, `69.7M`, weight `0.08`)** so right-hand context fixes early left-to-right errors.

---

## 📊 Results Overview

<div align="center">
  <img src="assets/cer_progression.png" alt="Feature Ablation, Base Models, and Final Competition CER Progression" width="100%"/>
</div>

| System / Milestone | Decoding / Chunk | Clean Dev200 CER ↓ | Final Competition CER ↓ |
|---|---|---:|---:|
| Model 2 Base (Deep Transformer) | Beam 4 / `c=900` | 2.85% | — |
| Model 3 Base (Conformer) | Beam 4 / `c=900` | 2.70% | — |
| Base L2R Ensemble (`0.60 M3 + 0.40 M2`) | Beam 4 / `c=900` | 2.65% | — |
| Model 3 Flat-FT Ep 2 (single model) | Beam 4 / `c=900` | 2.59% | — |
| Flat-FT L2R Ensemble (`M3_FT + M2_FT`, no R2L) | Beam 8 / `c=900` | 2.54% | — |
| Bidirectional Ensemble (`M3_FT + M2_FT + 0.08 R2L`) | Beam 8 / `c=900` | 2.52% | — |
| **Final Bidirectional Ensemble (`0.58 M3_Ep5 + 0.42 M2_Ep6 + 0.08 R2L`)** | **Beam 4 / `c=900`** | — | **0.02194 (2.194%)** |

---

## 🧭 Project Story (Step by Step)

### Step 1: Exploratory Data Analysis (EDA)
Folder: `01_data_and_preprocessing/` (`eda.py`, `check_casing.py`, `check_chars_and_newlines.py`)

Before touching the data, I audited all `542,947` raw rows (3.1 GB) and found five key facts:
- **Long multi-line docs:** `97.32%` of rows are full articles/notes (average `2,310` chars), not short sentences; `88.14%` have matching line counts on both sides.
- **Digits are letters:** `99.11%` of Franco rows use sound numerals (`3`, `2`, `7`, `5`, `6`, `9`) and apostrophe digraphs (`3'`, `7'`).
- **Capitalization matters:** `78.80%` of ALL-CAPS acronyms (`DNA`, `GMT`, `SQL`) appear verbatim in the Arabic output, so lowercasing hurts accuracy.
- **Mixed scripts & diacritics:** `33.00%` of Arabic outputs keep Latin words, and `83.28%` include diacritics/tanween plus distinct `أ/إ/ا`, `ة/ه`, and `ي/ى` forms—so targets must not be normalized.
- **Huge word vocabulary:** Just the first 100k rows contained `3.47M` unique Franco words (`63%` appearing once).

### Step 2: Data Cleaning, Splitting & Training Preparation
Folder: `01_data_and_preprocessing/` (`01`–`03` notebooks, `prepare_f3_cache.py`, `prepare_f3_flat_cache.py`)

- **Safe cleaning:** Stripped UTF-8 BOM and invisible Unicode control characters (`ZWSP`, `NBSP`, `LRM`, `RLM`), normalized to Unicode NFC, and dropped `28` empty/duplicate/conflicting rows (`542,919` valid docs left).
- **Zero-leakage split (`98% / 2%`):** Split at the **document level** (stratified by length) *before* splitting lines: `train.csv` (`532,059` docs), untouched raw `dev.csv` (`10,860` docs), and `dev_mini.csv` (`1,000` raw docs).
- **Train-only filtering & line split:** Dropped `0.44%` (`2,321`) misaligned train docs outside `[0.50, 1.35]` length ratio, then split aligned multi-line docs into `4.64M` lines (`11.4x` shorter median length). Capping at `1,024` chars gave **`train_1024.csv` (`4,544,195` pairs)** saved as fast binary memmap caches.
- **Flattened single-line cache:** Because test inputs arrive as single long lines without newlines, I also built a train-only flattened cache of **`493,464`** single-line docs and packed chunks (up to `980` tokens).

### Step 3: Feature Representation Experiments (F1–F4)
Folder: `02_feature_ablation/` (`04`–`05` notebooks, `transformer_model.py`, `train_eval_transformer.py`)

I compared 4 tokenizations fitted strictly on train, tested both intrinsically (OOV & round-trip CER floor) and on the **exact same 3L/3L Transformer (`d=256`, 500k pairs)** evaluated on `1,000` raw `dev_mini.csv` docs:
- **F1 Word-Level (`32k`):** Failed with `18.59%` OOV, a `15.66%` mathematical CER floor, and `37.30%` CER.
- **F2 Character-Level (`241` cased) & F4 Char N-Gram CNN (`k=1..4`):** Dropped CER to `11.45%` / `11.48%`, but long sequences made decoding slow (`179–190s`).
- **F3 Subword SentencePiece BPE (`16k`, `split_digits=False`, `byte_fallback=True`) — Winner:** Hit **`0.0000%` OOV**, lowest CER (**`11.32%`**) and WER (**`22.72%`**), and decoded **`5.2x` faster** (`34.3s`).

<details>
<summary><b>View full F1–F4 ablation numbers</b></summary>
<br/>

| Feature | Vocab | FR / EG OOV | CER Floor ↓ | Params | Corpus CER ↓ | Macro CER ↓ | Corpus WER ↓ | Decode Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3: Subword BPE (16k)** | **16,000** | **0.00% / 0.00%** | **0.0000%** | 9.63M | **11.32%** | **9.20%** | **22.72%** | **66,222 ch/s** (`34.3s`) |
| F2: Character-Level | 241 | 0.002% / 0.004% | 0.0036% | 5.59M | 11.45% | 9.33% | 23.09% | 12,698 ch/s (`179.1s`) |
| F4: Char N-Gram CNN (`k=1..4`) | 241 | 0.002% / 0.004% | 0.0036% | 5.88M | 11.48% | 9.32% | 23.09% | 11,988 ch/s (`189.7s`) |
| F1: Word-Level | 32,000 | 18.59% / 12.15% | 15.6581% | 30.11M | 37.30% | 34.77% | 43.16% | 84,207 ch/s (`27.0s`) |

</details>

### Step 4: Full-Scale Base Models
Folder: `03_base_models/` (`model1_bilstm_attn/`, `model2_transformer_large/`, `model3_conformer_seq2seq/`)

Using F3 BPE-16k on all `4.54M` training pairs, I trained three distinct Seq2Seq architectures from scratch and evaluated them on all `10,860` untouched `dev.csv` documents:
- **Model 1 — BiLSTM + Luong Attention (`19.72M`):** Fast recurrent baseline (`9.79%` CER, `8` exact doc matches).
- **Model 2 — Deep Pre-LN Transformer (`52.33M`, 6L/6L, `d=512`):** Cut CER to `8.70%` (`-237k` char edits) and doubled exact matches (`19`).
- **Model 3 — Macaron Conformer (`69.71M`, 6L/6L, `k=7` conv + GLU):** Best single model at **`8.51%` CER**, **`14.81%` WER**, and **`29` exact doc matches**—local convolutions helped capture Arabizi sound clusters (`sh`, `kh`, `gh`, `3'`, `7'`).

<details>
<summary><b>View full 10,860-document dev.csv results</b></summary>
<br/>

| Model | Architecture | Params | Decode | Corpus CER ↓ | Macro CER ↓ | Corpus WER ↓ | Doc Exact-Match ↑ | Speed |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Model 1 | 2L BiLSTM + Luong Attention | 19.72M | Greedy | 9.79% | 7.30% | 18.20% | 0.07% (`8`) | 108,527 ch/s |
| Model 2 | 6L/6L Deep Pre-LN Transformer | 52.33M | Beam 4 | 8.70% | 6.28% | 15.28% | 0.18% (`19`) | 14,504 ch/s |
| **Model 3** | **6L/6L Macaron Conformer (`k=7`)** | **69.71M** | **Beam 4** | **8.51%** | **6.10%** | **14.81%** | **0.27% (`29`)** | 9,907 ch/s |

*Raw `dev.csv` keeps unfiltered misaligned paragraphs (`~2.5–3.0%` noise floor); clean docs are `< 2.6%` CER.*

</details>

### Step 5: Flattened Fine-Tuning, R2L Reranker & Bidirectional Ensemble
Folder: `04_finetuning_and_ensemble/` (`finetune_flat.py`, `continue_m2_flat_ep4_6.py`, `continue_conformer_stages.py`, `train_r2l_conformer.py`, `bidirectional_ensemble_inference.py`)

- **Fixed single-line length mismatch:** Line-trained models spiked to `14.84%` CER on `1,800`-char single-line inputs. Fine-tuning Model 3 and Model 2 on the `493k` flattened cache with lower label smoothing (`0.10 -> 0.02`) and `EMA=0.999` made a single Conformer (`2.59%` dev200) beat the old 2-model ensemble (`2.65%`).
- **Continued low-regularization fine-tuning:** Because validation loss was still dropping cleanly, I continued Model 2 through Epochs 4–6 (`dropout=0.03`, `LS=0.005`, `val_nll=0.17804`) and Model 3 through Epochs 3–5 (`dropout=0.02`, `LS=0.005`).
- **Right-to-Left Conformer Reranker (Model 5):** Warm-started the encoder from Model 3 and trained a fresh 6L decoder on reversed Arabic targets `[BOS, y_T..y_1, EOS]` for 2 epochs (`enc lr=1.5e-4`, `dec lr=5.0e-4`, `val_nll=0.25285`).
- **Final 2-stage ensemble:** Combining `0.58 M3_Ep5 + 0.42 M2_Ep6` (L2R KV-cached beam search, `c=900`, `LP=0.60`) with `0.08 M5_R2L` parallel reranking reached **`0.02194` final competition CER**.

### Step 6: What Didn't Work & Error Analysis
- **Ideas tested and dropped:**
  - *Stage-2 Deliberation Refiner:* MC-dropout training drafts (`4.66%` CER) didn't match clean test drafts (`2.55%`), failing to beat Stage 1 (`2.559%` vs. `2.547%`).
  - *8-Beam CER-MBR:* Slightly worse than argmax (`2.552%` vs. `2.519%`) once probabilities were sharpened by low label smoothing.
  - *Post-hoc Consensus Blending with Earlier Checkpoints:* Correlated earlier checkpoints outvoted real gains from `M3_Ep5 + M2_Ep6`.
- **Remaining ~2.2% errors:** Mostly inherent Arabizi ambiguities (`ي/ى`: 114x, `أ/ا`: 94x, `إ/ا`: 94x, `ه/ة`: 22x), valid Egyptian spelling variants (`في/فيه`: 52x, `عشان/علشان`: 26x, `اللي/اللى`: 10x), and rare foreign loanwords.

---

## 📁 Repository Layout

```text
egyptian-arabizi-transliteration/
├── assets/                       # Animated demo GIF, architecture diagram & CER chart
├── src/                          # Shared text cleaning/chunking, F1-F4 tokenizers & evaluator
├── 01_data_and_preprocessing/    # EDA scripts, split/prep notebooks (with outputs) & cache builders
├── 02_feature_ablation/          # Intrinsic & extrinsic F1-F4 ablation notebooks (with outputs)
├── 03_base_models/               # Full-scale BiLSTM+Attn, Deep Transformer & Macaron Conformer
├── 04_finetuning_and_ensemble/   # Flat fine-tuning, R2L reranker & 2-stage bidirectional inference
├── 05_demo/                      # Local offline Flask web UI & CLI demo
└── requirements.txt
```

---

## 🚀 Quickstart (Interactive Demo)

Runs offline on CPU (`~0.3–0.67s` per sentence with all 3 models, `191.75M` total parameters) or GPU:

```bash
pip install -r requirements.txt

# Web UI (opens http://127.0.0.1:7860)
python 05_demo/app.py --models-dir /path/to/final_models

# Command-line mode
python 05_demo/cli_demo.py --models-dir /path/to/final_models "ana 3ayz aroo7 el gam3a"
```
