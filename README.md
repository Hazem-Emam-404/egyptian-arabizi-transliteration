# Egyptian Arabizi to Egyptian Arabic Transliteration

From-scratch neural sequence-to-sequence pipeline for transliterating Egyptian Arabizi (Franco-Arabic) into Egyptian Arabic script. Built for a competitive NLP benchmark under a strict **zero-external-data, zero-pretrained-models** constraint, reaching a **final private competition CER of `0.02194` (2.194%)**.

| Example Input (Arabizi) | Model Output (Egyptian Arabic) |
|---|---|
| `ana 3ayz aroo7 el gam3a` | أنا عايز أروح الجامعة |
| `enta 3amel eh?` | انت عامل ايه؟ |
| `ana mesh fahm el mawdoo3` | أنا مش فاهم الموضوع |
| `momken tesa3edny?` | ممكن تساعدني؟ |
| `el PDF da feeh kol el tafaseel 3an el project bta3na` | الـPDF ده فيه كل التفاصيل عن مشروعنا |

---

## Project Goal & Constraints

Egyptian Arabic speakers frequently write online using Latin letters and digits (`2`, `3`, `5`, `6`, `7`, `9`, plus apostrophe digraphs like `3'` and `7'`) to represent Arabic phonemes. Unlike standard translation, the goal here is dialect-faithful transliteration: preserving Egyptian colloquial wording rather than converting to Modern Standard Arabic, while keeping embedded English acronyms and technical terms intact.

Competition rules:
- **Dataset:** `542,947` paired examples (`dataset.csv`, 3.1 GB).
- **Primary metric:** Corpus-level Character Error Rate (**CER**, lower is better), alongside WER and Exact-Match accuracy.
- **Strict from-scratch rule:** No external datasets, no pretrained tokenizers, and no pretrained language models. All tokenizers, vocabularies, and neural weights were trained solely on our training split.

---

## Engineering Story & Stage-by-Stage Results

Rather than guessing an architecture up front, the project was developed in six sequential stages. Every decision (preserving casing, keeping diacritics, choosing BPE over word/char, flattening documents, adding R2L reranking) came directly from measuring the data and validating on held-out splits.

### Stage 1 — Exploratory Data Analysis (`stage1_eda/`)

Scanning all `542,947` raw rows before writing any cleaning code surfaced several findings that shaped the entire pipeline:
- **Not short chat messages:** `97.32%` (`528,369`) of rows are long multi-line documents (mean `2,310` Franco chars, max `6,805`), with `88.14%` having exact line-count alignment between Franco and Egyptian.
- **Arabizi numerals are core letters:** Digits appear in `99.11%` of Franco rows (`3`: 26.73M, `2`: 17.65M, `7`: 14.55M, `5`: 3.71M, `6`: 1.63M, `9`: 0.94M).
- **Casing carries signal (`check_casing.py`, 500k lines):** `58.48%` of lines contain uppercase letters, and **`78.80%` (`30,251 / 38,390`) of ALL-CAPS acronyms (`DNA`, `GMT`, `SQL`) are copied verbatim** into the Arabic target. Blind lowercasing destroys this signal.
- **Bidirectional code-switching & target orthography:** `17.08%` of Franco inputs contain Arabic words and `33.00%` of Egyptian outputs retain Latin words. Diacritics/tanween appear in `83.28%` of Egyptian targets alongside distinct `أ/إ/ا`, `ة/ه`, and `ي/ى` forms—so target normalization would directly hurt CER.
- **Extreme word vocabulary sparsity:** Just the first 100k rows contained `3.47M` unique Franco words (`63.0%` hapax legomena).

### Stage 2 — Cleaning, Leak-Free Splitting & Data Prep (`stage2_preprocessing/`)

- Removed `12` empty rows, `14` exact duplicates, and `2` conflicting rows (`542,919` clean docs). Applied minimal lossless cleaning: `utf-8-sig` BOM stripping, Unicode NFC, line-ending normalization, and stripping invisible format characters (`ZWSP`, `NBSP`, `LRM`, `RLM`).
- **Document-level stratified split (zero leakage):** Split `98% / 2%` across 10 length deciles (`seed=42`) *before* any line splitting: `train.csv` (`532,059` docs) and completely untouched raw `dev.csv` (`10,860` docs, 0 overlap), plus `dev_mini.csv` (`1,000` raw docs) for fast ablations.
- **Train-only outlier filtering & aligned line split:** Dropped `2,321` misaligned training docs (`0.44%`) outside `EG/FR` length ratio `[0.50, 1.35]`, then split aligned multi-line docs (with a per-line ratio guard catching `8,358` locally noisy docs) into `4,637,273` shuffled rows—cutting median input length `11.4x` (`1,989 -> 175` chars). Capping at 1,024 chars gave `train_1024.csv` (`4,544,195` pairs, `97.99%` retention), pre-tokenized into `uint16` memory-mapped binary caches (`prepare_f3_cache.py`).
- **Flattened single-line cache (`prepare_f3_flat_cache.py`):** Competition test inputs arrive flattened into single long lines without newlines. To close the length/format gap, we built a second train-only cache of `493,464` clean single-line documents and packed multi-sentence chunks (up to `980` BPE tokens).

### Stage 3 — Feature Representation Ablation (`stage3_feature_ablation/`)

Implemented four representations (`shared/features.py`) fitted strictly on the first 1M rows of `train_1024.csv`, compared first intrinsically (OOV rate & round-trip CER floor) and then extrinsically on the **exact same 3L/3L Pre-LN Transformer (`d=256`, 3 epochs on 500k pairs)** evaluated on `1,000` raw `dev_mini.csv` documents:

| Feature Representation | Vocab | FR / EG OOV | CER Floor ↓ | Params | Corpus CER ↓ | Macro CER ↓ | Corpus WER ↓ | Decode Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **F3: Subword BPE (`split_digits=False`, `byte_fallback=True`)** | **16,000** | **0.00% / 0.00%** | **0.0000%** | 9.63M | **11.32%** | **9.20%** | **22.72%** | **66,222 ch/s** (`34.3s`) |
| F2: Character-Level (cased) | 241 | 0.002% / 0.004% | 0.0036% | 5.59M | 11.45% | 9.33% | 23.09% | 12,698 ch/s (`179.1s`) |
| F4: Multi-Scale Char N-Gram CNN (`k=1..4`) | 241 | 0.002% / 0.004% | 0.0036% | 5.88M | 11.48% | 9.32% | 23.09% | 11,988 ch/s (`189.7s`) |
| F1: Word-Level (lowercased) | 32,000 | 18.59% / 12.15% | 15.6581% | 30.11M | 37.30% | 34.77% | 43.16% | 84,207 ch/s (`27.0s`) |

Word-level hits an unavoidable `15.66%` CER wall before training even starts. F3 Subword BPE matched character-level coverage (`0.0000%` OOV via UTF-8 byte fallback) while keeping Arabizi digits glued inside subwords (`split_digits=False`), shortening target sequences by `3.61x` and decoding **`5.2x` faster** than character models.

### Stage 4 — Full-Scale Seq2Seq Architectures (`stage4_base_models/`)

Using F3 BPE-16k on all `4.54M` training pairs, three distinct Seq2Seq families were trained from scratch with dynamic token batching, mixed precision (BF16/FP16), AdamW, and cosine decay, then evaluated on all **`10,860` untouched raw `dev.csv` documents** (`21.7M` target chars):

| Model | Architecture | Params | Decode | Corpus CER ↓ | Macro CER ↓ | Corpus WER ↓ | Doc Exact-Match ↑ | Speed |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Model 1 | 2L BiLSTM Enc + 2L LSTM Dec + Luong Attn | 19.72M | Greedy | 9.79% | 7.30% | 18.20% | 0.07% (`8`) | 108,527 ch/s |
| Model 2 | 6L/6L Deep Pre-LN Transformer (`d=512`, 8h) | 52.33M | Beam 4 | 8.70% | 6.28% | 15.28% | 0.18% (`19`) | 14,504 ch/s |
| **Model 3** | **6L Macaron Conformer Enc (`k=7` conv + GLU) + 6L Dec** | **69.71M** | **Beam 4** | **8.51%** | **6.10%** | **14.81%** | **0.27% (`29`)** | 9,907 ch/s |

Adding pad-masked `k=7` depthwise convolutions inside Macaron encoder blocks gave explicit local phonetic n-gram bias for Arabizi clusters (`sh`, `kh`, `gh`, `3'`, `7'`) alongside global self-attention, cutting `278,656` character edits relative to BiLSTM and raising full-document exact matches `3.63x`.

*(Note: Raw `dev.csv` includes unfiltered misaligned paragraphs that create an irreducible `~2.5–3.0%` CER floor; on clean aligned documents, true error rate is far lower.)*

### Stage 5 — Flattened Fine-Tuning, R2L Reranking & Final Ensemble (`stage5_finetuning_and_ensemble/`)

Testing the base models on single-line documents exposed two bottlenecks: a sharp positional length cliff (CER jumped to `14.84%` when chunk size increased from `900` to `1,800` chars) and over-smoothed orthographic probabilities from `label_smoothing=0.10`.

To address both strictly on `splits/train.csv`:
1. **Flattened fine-tuning (`finetune_flat.py`):** Adapted both Model 3 (Conformer) and Model 2 (Deep Transformer) on the `493k` single-line flattened cache with `LS=0.02`, `EMA=0.999`, and cosine LR (`1.5e-4 -> 1e-5`).
2. **Continued low-regularization fine-tuning (`continue_m2_flat_ep4_6.py`, `continue_conformer_stages.py`):** Validation NLL was still falling cleanly with no overfitting, so Model 2 was continued through Epochs 4–6 (`dropout=0.03`, `LS=0.005`, multi-GPU `LossWrapper` DataParallel $\rightarrow$ monotonic drop to `val_nll=0.17804`) and Model 3 through Epochs 3–5 (`dropout=0.02`, `LS=0.005`).
3. **Right-to-Left (R2L) Conformer Reranker (`train_r2l_conformer.py`):** Warm-started the Conformer encoder and shared embeddings from Model 3, initialized a fresh 6-layer decoder on reversed Arabic targets `[BOS, y_T, ..., y_1, EOS]`, and trained with differential learning rates (`enc=1.5e-4`, `dec=5.0e-4`) for 2 epochs (`val_nll=0.25285`).
4. **2-Stage Bidirectional Decoding (`bidirectional_ensemble_inference.py`):**
   - *Stage 1 (L2R):* Synchronized KV-cached beam search combining token log-probabilities at every step (`w_m3 * log P_M3 + w_m2 * log P_M2`, `MAX_CHUNK_CHARS=900`, `LP=0.60`).
   - *Stage 2 (R2L):* Reverses all top-K beams and scores them in one parallel teacher-forcing forward pass through Model 5 (`w_r2l=0.08`), picking the highest combined length-normalized score.

#### Progression to Final Competition Score

| System / Iteration | Decode / Chunk | Clean Dev200 CER ↓ | Public LB (30%) ↓ | Private Final (70%) ↓ |
|---|---|---:|---:|---:|
| Model 2 Base (Pre-FT Transformer) | Beam 4 / `c=900` | 2.8499% | — | — |
| Model 3 Base (Pre-FT Conformer) | Beam 4 / `c=900` | 2.7039% | 0.02391 | — |
| Base 2-Model L2R Ensemble (`0.60 M3 + 0.40 M2`) | Beam 4 / `c=900` | 2.6547% | 0.02324 | — |
| Model 3 Flat-FT Ep 2 (single model) | Beam 4 / `c=900` | 2.5871% | — | — |
| Flat-FT L2R Ensemble (`M3_Ep2 + M2_Ep3`, `w_r2l=0`) | Beam 8 / `c=900` | 2.5435% | — | — |
| 3-Model Bidirectional (`M3_Ep2 + M2_Ep3 + 0.08 R2L`) | Beam 8 / `c=900` | 2.5189% | 0.02164 | — |
| **Final 3-Model Bidirectional (`0.58 M3_Ep5 + 0.42 M2_Ep6 + 0.08 R2L`)** | **Beam 4 / `c=900`** | — | **0.02131** | **0.02194** |

Public-to-private generalization gap was only `+0.00063`, confirming that architectural diversity (Conformer + Deep Transformer) and directional diversity (L2R + R2L) generalized cleanly to the unseen 70% private split.

---

## What Didn't Work (Key Negative Results)

- **Stage-2 Deliberation Refiner:** Warm-started a Conformer refiner on `320k` MC-dropout neural draft pairs (`Franco + Draft -> Reference`), but distribution mismatch between noisy training drafts (`4.66%` CER) and sharper test drafts (`2.55%` CER) prevented it from beating Stage 1 (`2.559%` vs. `2.547%`). Abandoned early.
- **8-Beam CER-MBR Decoding:** Minimum Bayes Risk over the 8 L2R+R2L beams regressed dev200 CER (`2.5520%` vs. `2.5189%` argmax) because probabilities were already well calibrated after lowering label smoothing.
- **Whole-Doc Chunking (`c=1800`) + Weight Soup:** Improved dev200 to `2.4616%`, but tied `c=900` on Public LB (`0.02165` vs. `0.02164`) at `1.6x` slower runtime.
- **Post-Hoc Consensus Blending with Earlier Checkpoints:** Combining the stronger `0.02131` (`Ep5/Ep6`) predictions with correlated earlier `0.02164`/`0.02165` (`Ep2/Ep3`) runs regressed to `0.02154` because the older pair outvoted real orthographic and digit improvements learned in later epochs.

---

## Error Analysis (Remaining ~2.2% Floor)

Forensics on `clean_flat_dev200` (`341,731` target chars) showed that most residual errors come from inherent Arabizi-to-Arabic ambiguity rather than mistransliterated words:
1. **Unmarked Arabic orthography:** Alif Maqsura vs. Ya (`ي -> ى`: 114x), Hamza presence/placement (`أ -> ا`: 94x, `إ -> ا`: 94x, `ا -> إ`: 36x), Ta Marbuta (`ه -> ة`: 22x), and Western vs. Arabic-Indic digits (`2 -> ٢`: 22x, `3 -> ٣`: 17x).
2. **Valid Egyptian dialect variants:** Multiple standard spellings for identical Arabizi tokens (`في/فيه`: 52x, `في/فى`: 27x, `عشان/علشان`: 26x, `اللي/اللى`: 10x, `جداً/جدًا`: 7x).
3. **Rare foreign loanwords & proper nouns:** Occasional phonetic drift on unseen borrowed words (e.g., `الهمّر -> الحمار`, 11x).

---

## Repository Structure

```text
egyptian-arabizi-transliteration/
├── shared/                              # Text cleaning/chunking, F1-F4 tokenizers, CER/WER evaluator
├── stage1_eda/                          # Full dataset auditing scripts + saved JSON summaries
├── stage2_preprocessing/                # Splitting/prep notebooks (with outputs) + memmap cache builders
├── stage3_feature_ablation/             # F1-F4 intrinsic/extrinsic notebooks (with outputs) & base Transformer
├── stage4_base_models/                  # Full-scale BiLSTM+Attn, Deep Transformer, and Conformer Seq2Seq
├── stage5_finetuning_and_ensemble/      # Flat fine-tuning, R2L reranker, 2-stage ensemble & submission runner
├── stage6_demo/                         # Offline Flask web UI and CLI demo
└── requirements.txt
```

*Note: Large raw CSV datasets, binary token caches, and `.pt` checkpoints (~866 MB total) are excluded via `.gitignore`.*

---

## Quickstart

```bash
pip install -r requirements.txt
```

### Run Test-Set Inference (Multi-GPU)
Place `model3_best.pt`, `model2_best.pt`, `model5_r2l_best.pt`, and `spm_bpe_16k.model` inside a models directory, then run:
```bash
python stage5_finetuning_and_ensemble/generate_submission.py \
    --models-dir ./checkpoints/final_ensemble \
    --test-csv ./data/test.csv \
    --output ./sample_submission.csv
```

### Run the Local Interactive Demo (Web UI or CLI)
Runs offline on CPU (`~0.3s–0.67s` per sentence with all 3 models loaded, `191.75M` total parameters) or GPU:
```bash
# Web UI (opens http://127.0.0.1:7860)
python stage6_demo/app.py --models-dir /path/to/final_models

# Command-line mode
python stage6_demo/cli_demo.py --models-dir /path/to/final_models "ana 3ayz aroo7 el gam3a"
```
