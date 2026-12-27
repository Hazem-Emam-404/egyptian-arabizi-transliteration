<div align="center">

# Egyptian Arabizi to Egyptian Arabic Transliteration

**From-scratch bidirectional neural sequence-to-sequence pipeline built on 542,947 documents — zero external data, zero pretrained weights.**

[![Final Private CER](https://img.shields.io/badge/Private_Competition_CER-0.02194_(2.19%25)-10b981?style=for-the-badge)](./assets/cer_progression.svg)
[![Public LB CER](https://img.shields.io/badge/Public_LB_CER-0.02131-38bdf8?style=for-the-badge)](./assets/cer_progression.svg)
[![PyTorch](https://img.shields.io/badge/PyTorch-From_Scratch-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Data](https://img.shields.io/badge/Dataset-542k_Docs_(Zero_External)-6366f1?style=for-the-badge)](#)

</div>

---

Egyptian Arabic speakers routinely write online in **Arabizi (Franco-Arabic)** — mixing Latin letters, sound numerals (`2`, `3`, `5`, `6`, `7`, `9`, `3'`, `7'`), inconsistent spelling (`7abibi / 7abiby / habibi`), and English code-switching.

Built for a competitive NLP benchmark under a strict **no-external-data, no-pretrained-model** constraint, this project takes raw noisy documents all the way from EDA and controlled feature ablations to a **191.75M-parameter 2-stage bidirectional ensemble** (Macaron Conformer + Deep Pre-LN Transformer + Right-to-Left Conformer Reranker), achieving a **final private competition CER of `0.02194`** (`0.02131` public LB, only `+0.00063` generalization gap).

---

## ⚡ Live Pipeline Showcase

<div align="center">
  <img src="assets/demo_showcase.svg" alt="Animated Egyptian Arabizi to Egyptian Arabic Transliteration Demo" width="100%"/>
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
      <td align="center">Dialect-faithful</td>
    </tr>
    <tr>
      <td><code>enta 3amel eh?</code></td>
      <td dir="rtl" align="right">&#x200F;انت عامل ايه؟</td>
      <td align="center"><code>?</code> &rarr; <code>؟</code> mapping</td>
    </tr>
    <tr>
      <td><code>ana mesh fahm el mawdoo3</code></td>
      <td dir="rtl" align="right">&#x200F;أنا مش فاهم الموضوع</td>
      <td align="center">Arabizi numeral <code>3</code> &rarr; ع</td>
    </tr>
    <tr>
      <td><code>momken tesa3edny?</code></td>
      <td dir="rtl" align="right">&#x200F;ممكن تساعدني؟</td>
      <td align="center">Exact match</td>
    </tr>
    <tr>
      <td><code>el PDF da feeh kol el tafaseel 3an el project bta3na</code></td>
      <td dir="rtl" align="right">&#x200F;الـPDF ده فيه كل التفاصيل عن مشروعنا</td>
      <td align="center">Code-switched acronym preserved</td>
    </tr>
  </tbody>
</table>

---

## 🏗️ System Architecture

<div align="center">
  <img src="assets/architecture_pipeline.svg" alt="2-Stage Bidirectional Ensemble Architecture" width="100%"/>
</div>

- **Stage 1 (L2R Synchronized Beam Search):** Combines **Model 3 (6L/6L Macaron Conformer with pad-masked `k=7` depthwise conv + GLU, `69.7M`)** and **Model 2 (6L/6L Deep Pre-LN Transformer, `52.3M`)** at the token log-probability level (`0.58 log P3 + 0.42 log P2`) over a shared 16k SentencePiece BPE vocabulary with KV-caching.
- **Stage 2 (R2L Parallel Reranking):** Reverses the top-K beams (`[BOS, y_T, ..., y_1, EOS]`) and scores all candidates in a single parallel forward pass through **Model 5 (Right-to-Left Conformer, `69.7M`, `w=0.08`)** so right-hand context catches early left-to-right decoding slips.

---

## 📊 Experimental Progression

<div align="center">
  <img src="assets/cer_progression.svg" alt="CER Progression Across Ablations and Competition Leaderboard" width="100%"/>
</div>

### Competition Track (Clean Dev200 & Official Leaderboard)

| Iteration | Decoding / Chunk | Clean Dev200 CER ↓ | Public LB (30%) ↓ | Private Final (70%) ↓ |
|---|---|---:|---:|---:|
| Model 2 Base (Pre-FT Transformer) | Beam 4 / `c=900` | 2.8499% | — | — |
| Model 3 Base (Pre-FT Conformer) | Beam 4 / `c=900` | 2.7039% | 0.02391 | — |
| Base L2R Ensemble (`0.60 M3 + 0.40 M2`) | Beam 4 / `c=900` | 2.6547% | 0.02324 | — |
| Model 3 Flat-FT Ep 2 (single model) | Beam 4 / `c=900` | 2.5871% | — | — |
| Flat-FT L2R Ensemble (`M3_Ep2 + M2_Ep3`) | Beam 8 / `c=900` | 2.5435% | — | — |
| Bidirectional V1 (`M3_Ep2 + M2_Ep3 + 0.08 R2L`) | Beam 8 / `c=900` | 2.5189% | 0.02164 | — |
| **Final Bidirectional (`0.58 M3_Ep5 + 0.42 M2_Ep6 + 0.08 R2L`)** | **Beam 4 / `c=900`** | — | **0.02131** | **0.02194** |

---

## 🧪 Engineering Story (5 Stages)

### 1. Data Auditing & Leak-Free Preparation (`01_data_and_preprocessing/`)
Auditing all `542,947` raw rows (3.1 GB) revealed that **`97.32%` are multi-line documents** averaging `2,310` Franco chars (not short tweets), `99.11%` contain Arabizi digits, `78.80%` of ALL-CAPS acronyms (`DNA`, `GMT`, `SQL`) are copied verbatim into Arabic targets, and `83.28%` of targets carry diacritics/tanween.
- **No destructive cleaning:** Preserved casing, numerals, apostrophe digraphs (`3'`, `7'`), and target orthography; stripped only BOM and invisible Unicode control characters.
- **Document-level stratified split (`98/2`):** Split *before* line splitting (`train.csv`: `532,059` docs; raw untouched `dev.csv`: `10,860` docs; `0` overlap).
- **Two-regime training caches:** Train-only `[0.50, 1.35]` outlier filter + aligned line split yielded `train_1024.csv` (`4,544,195` pairs, `11.4x` shorter median length) for fast base training, followed by a `493,464`-sample **single-line flattened document cache** to match competition test formatting.

### 2. Controlled Feature Ablation (`02_feature_ablation/`)
Tested 4 representations fitted strictly on training data—first intrinsically (OOV & round-trip CER floor), then extrinsically on the **exact same 3L/3L Transformer (`d=256`, 500k pairs)** evaluated on `1,000` raw `dev_mini.csv` documents:

<details>
<summary><b>View full 4-way feature ablation table (F1 Word vs. F2 Char vs. F3 BPE-16k vs. F4 Char-CNN)</b></summary>
<br/>

| Feature | Vocab | FR / EG OOV | CER Floor ↓ | Params | Corpus CER ↓ | Macro CER ↓ | Corpus WER ↓ | Decode Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3: Subword BPE (`split_digits=False`, `byte_fallback=True`)** | **16,000** | **0.00% / 0.00%** | **0.0000%** | 9.63M | **11.32%** | **9.20%** | **22.72%** | **66,222 ch/s** (`34.3s`) |
| F2: Character-Level (cased) | 241 | 0.002% / 0.004% | 0.0036% | 5.59M | 11.45% | 9.33% | 23.09% | 12,698 ch/s (`179.1s`) |
| F4: Char N-Gram CNN (`k=1..4`) | 241 | 0.002% / 0.004% | 0.0036% | 5.88M | 11.48% | 9.32% | 23.09% | 11,988 ch/s (`189.7s`) |
| F1: Word-Level (lowercased) | 32,000 | 18.59% / 12.15% | 15.6581% | 30.11M | 37.30% | 34.77% | 43.16% | 84,207 ch/s (`27.0s`) |

</details>

**F3 Subword BPE-16k** hit `0.0000%` OOV via UTF-8 byte fallback, kept Arabizi digits inside frequent subwords (`split_digits=False`), beat both character models on CER & WER, and decoded **`5.2x` faster**.

### 3. Full-Scale Base Architectures (`03_base_models/`)
Trained three distinct Seq2Seq families from scratch on `4.54M` pairs and evaluated on all **`10,860` untouched raw `dev.csv` documents** (`21.7M` target chars):

<details>
<summary><b>View full 10,860-document dev.csv architecture benchmark (BiLSTM vs. Transformer vs. Conformer)</b></summary>
<br/>

| Model | Architecture | Params | Decode | Corpus CER ↓ | Macro CER ↓ | Corpus WER ↓ | Doc Exact-Match ↑ | Speed |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Model 1 | 2L BiLSTM Enc + 2L LSTM Dec + Luong Attn | 19.72M | Greedy | 9.79% | 7.30% | 18.20% | 0.07% (`8`) | 108,527 ch/s |
| Model 2 | 6L/6L Deep Pre-LN Transformer (`d=512`, 8h) | 52.33M | Beam 4 | 8.70% | 6.28% | 15.28% | 0.18% (`19`) | 14,504 ch/s |
| **Model 3** | **6L Macaron Conformer (`k=7` conv + GLU) + 6L Dec** | **69.71M** | **Beam 4** | **8.51%** | **6.10%** | **14.81%** | **0.27% (`29`)** | 9,907 ch/s |

*Raw `dev.csv` retains unfiltered misaligned paragraphs (`~2.5–3.0%` irreducible floor); on clean aligned documents CER drops below `2.6%`.*

</details>

### 4. Flattened Fine-Tuning & Bidirectional Ensembling (`04_finetuning_and_ensemble/`)
- **Closed the train/test length cliff:** Line-trained base models jumped to `14.84%` CER on `1,800`-char single-line inputs; fine-tuning on the `493k` flattened cache with lower label smoothing (`0.10 -> 0.02 -> 0.005`), lower dropout (`0.02/0.03`), and `EMA=0.999` pushed Model 2 to `val_nll=0.17804` (Ep 6) and Model 3 through Ep 5.
- **Right-to-Left Conformer Reranker:** Warm-started encoder/embeddings from Model 3 and trained a fresh 6L decoder on reversed targets `[BOS, y_T..y_1, EOS]` with differential learning rates (`enc=1.5e-4`, `dec=5.0e-4`) to `val_nll=0.25285`.

### 5. What Didn't Work & Error Analysis
- **Negative results kept honest:**
  - *Stage-2 Deliberation Refiner:* Trained on `320k` MC-dropout drafts, but draft-vs-test CER mismatch (`4.66%` vs `2.55%`) prevented it from beating Stage 1 (`2.559%` vs `2.547%`).
  - *8-Beam CER-MBR:* Slightly regressed sharp calibrated beams (`2.5520%` vs `2.5189%` argmax).
  - *Post-hoc Consensus Blending with Earlier Checkpoints:* Outvoted real later-epoch improvements in `0.02131`, pulling LB back to `0.02154`.
- **Remaining ~2.2% error floor:** Dominated by inherent Arabizi orthographic ambiguities (`ي/ى`: 114x, `أ/ا`: 94x, `إ/ا`: 94x, `ه/ة`: 22x), valid Egyptian spelling variants (`في/فيه`: 52x, `عشان/علشان`: 26x, `اللي/اللى`: 10x), and rare foreign loanwords.

---

## 📁 Repository Layout

```text
egyptian-arabizi-transliteration/
├── assets/                       # Animated SVG demo, architecture diagram & CER charts
├── src/                          # Shared text cleaning/chunking, F1-F4 tokenizers & evaluator
├── 01_data_and_preprocessing/    # EDA scripts, split/prep notebooks (with outputs) & cache builders
├── 02_feature_ablation/          # Intrinsic & extrinsic F1-F4 ablation notebooks (with outputs)
├── 03_base_models/               # Full-scale BiLSTM+Attn, Deep Transformer & Macaron Conformer
├── 04_finetuning_and_ensemble/   # Flat FT, R2L reranker, 2-stage ensemble & multi-GPU submission runner
├── 05_demo/                      # Local offline Flask web UI & CLI demo
└── requirements.txt
```

---

## 🚀 Quickstart

```bash
pip install -r requirements.txt
```

**Launch the Interactive Demo** *(runs offline on CPU in `~0.3–0.67s` per sentence with all 3 models, or on GPU)*:
```bash
# Web UI (opens http://127.0.0.1:7860)
python 05_demo/app.py --models-dir /path/to/final_models

# Single-sentence CLI
python 05_demo/cli_demo.py --models-dir /path/to/final_models "ana 3ayz aroo7 el gam3a"
```

**Run Parallel Multi-GPU Test Inference:**
```bash
python 04_finetuning_and_ensemble/generate_submission.py \
    --models-dir /path/to/final_models \
    --test-csv /path/to/test.csv \
    --output ./sample_submission.csv
```
