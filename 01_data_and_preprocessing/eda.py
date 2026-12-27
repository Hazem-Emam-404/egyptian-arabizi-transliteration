"""Exploratory Data Analysis (EDA) for Egyptian Arabizi (Franco) -> Egyptian Arabic dataset.

Streams dataset.csv (3.1 GB) row-by-row to stay memory-efficient while computing:
- Row counts, missing/empty values, duplicate & conflict checks
- Character, word, and line length distributions (percentiles)
- Line-count and word-count alignment between Franco and Egyptian
- Character inventories (Arabizi digits, casing, diacritics, script leakage, punctuation)
- Word vocabulary sizes & hapax legomena (for char vs word representation analysis)
- Representative samples & edge cases
"""

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from collections import Counter

csv.field_size_limit(sys.maxsize)

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
ARABIC_INDIC_DIGITS_RE = re.compile(r"[\u0660-\u0669]")
WESTERN_DIGITS_RE = re.compile(r"[0-9]")


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def summarize_dist(vals):
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    return {
        "count": n,
        "min": s[0],
        "p10": round(percentile(s, 10), 2),
        "p25": round(percentile(s, 25), 2),
        "p50": round(percentile(s, 50), 2),
        "p75": round(percentile(s, 75), 2),
        "p90": round(percentile(s, 90), 2),
        "p95": round(percentile(s, 95), 2),
        "p99": round(percentile(s, 99), 2),
        "max": s[-1],
        "mean": round(mean, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="/content/drive/MyDrive/NLP_Project/dataset.csv",
        help="Path to dataset.csv",
    )
    parser.add_argument(
        "--output",
        default="/content/drive/MyDrive/NLP_Project/eda_summary.json",
        help="Path to save JSON summary",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional limit for quick testing (0 = all rows)",
    )
    args = parser.parse_args()

    t0 = time.time()
    print(f"Streaming {args.dataset} ...")

    total_rows = 0
    malformed_rows = 0
    missing_id = 0
    empty_franco = 0
    empty_egyptian = 0
    id_set = set()
    dup_ids = 0

    # Hash-based duplicate tracking to save RAM on 3.1GB data
    pair_hashes = set()
    dup_pairs = 0
    franco_hash_to_egy_hash = {}
    dup_franco_same_egy = 0
    dup_franco_conflict = 0

    # Length distributions
    fr_char_lens = []
    eg_char_lens = []
    fr_word_lens = []
    eg_word_lens = []
    fr_line_lens = []
    eg_line_lens = []
    char_ratios = []
    word_ratios = []

    # Multi-line alignment
    multiline_rows = 0
    multiline_exact_line_match = 0
    multiline_nonempty_line_match = 0
    total_aligned_lines = 0
    exact_word_count_match = 0
    close_word_count_match = 0  # within 10%

    # Script / noise / feature counters
    fr_has_upper = 0
    fr_has_arabic = 0
    fr_has_digits = 0
    fr_digit_counts = Counter()
    eg_has_latin = 0
    eg_has_diacritics = 0
    eg_has_tatweel = 0
    eg_has_arabic_indic_digits = 0
    eg_has_western_digits = 0
    eg_has_qmark_en = 0
    eg_has_qmark_ar = 0
    fr_has_qmark_en = 0

    fr_char_counter = Counter()
    eg_char_counter = Counter()
    fr_word_counter = Counter()
    fr_word_lower_counter = Counter()
    eg_word_counter = Counter()

    # Samples
    short_samples = []
    medium_samples = []
    multiline_samples = []
    weird_samples = []

    with open(args.dataset, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        print("Header:", header)

        for row in reader:
            total_rows += 1
            if args.max_rows and total_rows > args.max_rows:
                total_rows -= 1
                break

            if len(row) != 3:
                malformed_rows += 1
                if len(weird_samples) < 5:
                    weird_samples.append({"reason": f"len={len(row)}", "row": str(row)[:200]})
                continue

            rid, fr, eg = row
            if not rid.strip():
                missing_id += 1
            else:
                if rid in id_set:
                    dup_ids += 1
                else:
                    id_set.add(rid)

            fr_s = fr.strip()
            eg_s = eg.strip()
            if not fr_s:
                empty_franco += 1
            if not eg_s:
                empty_egyptian += 1
            if not fr_s or not eg_s:
                if len(weird_samples) < 5:
                    weird_samples.append({"reason": "empty_field", "id": rid, "fr": fr[:80], "eg": eg[:80]})
                continue

            # Duplicate tracking via 64-bit Python hash (fast, low RAM)
            fh = hash(fr_s)
            eh = hash(eg_s)
            ph = (fh, eh)
            if ph in pair_hashes:
                dup_pairs += 1
            else:
                pair_hashes.add(ph)

            if fh in franco_hash_to_egy_hash:
                if franco_hash_to_egy_hash[fh] == eh:
                    dup_franco_same_egy += 1
                else:
                    dup_franco_conflict += 1
            else:
                franco_hash_to_egy_hash[fh] = eh

            # Lengths
            fcl = len(fr_s)
            ecl = len(eg_s)
            fr_words = fr_s.split()
            eg_words = eg_s.split()
            fwl = len(fr_words)
            ewl = len(eg_words)
            fr_lines = fr_s.splitlines()
            eg_lines = eg_s.splitlines()
            fll = len(fr_lines)
            ell = len(eg_lines)

            fr_char_lens.append(fcl)
            eg_char_lens.append(ecl)
            fr_word_lens.append(fwl)
            eg_word_lens.append(ewl)
            fr_line_lens.append(fll)
            eg_line_lens.append(ell)

            cr = ecl / max(fcl, 1)
            wr = ewl / max(fwl, 1)
            char_ratios.append(cr)
            word_ratios.append(wr)

            if fwl == ewl:
                exact_word_count_match += 1
            if abs(fwl - ewl) <= max(1, 0.1 * max(fwl, ewl)):
                close_word_count_match += 1

            if fll > 1 or ell > 1:
                multiline_rows += 1
                if fll == ell:
                    multiline_exact_line_match += 1
                    total_aligned_lines += fll
                fr_ne = [l for l in fr_lines if l.strip()]
                eg_ne = [l for l in eg_lines if l.strip()]
                if len(fr_ne) == len(eg_ne):
                    multiline_nonempty_line_match += 1
                if len(multiline_samples) < 3 and fll >= 3:
                    multiline_samples.append({
                        "id": rid,
                        "fr_lines": fll,
                        "eg_lines": ell,
                        "fr_preview": fr_lines[:3],
                        "eg_preview": eg_lines[:3],
                    })
            else:
                total_aligned_lines += 1

            # Script & noise checks
            if any(c.isupper() for c in fr_s):
                fr_has_upper += 1
            if ARABIC_RE.search(fr_s):
                fr_has_arabic += 1
            if WESTERN_DIGITS_RE.search(fr_s):
                fr_has_digits += 1
            if "?" in fr_s:
                fr_has_qmark_en += 1

            if LATIN_RE.search(eg_s):
                eg_has_latin += 1
            if DIACRITICS_RE.search(eg_s):
                eg_has_diacritics += 1
            if "\u0640" in eg_s:
                eg_has_tatweel += 1
            if ARABIC_INDIC_DIGITS_RE.search(eg_s):
                eg_has_arabic_indic_digits += 1
            if WESTERN_DIGITS_RE.search(eg_s):
                eg_has_western_digits += 1
            if "?" in eg_s:
                eg_has_qmark_en += 1
            if "؟" in eg_s:
                eg_has_qmark_ar += 1

            # Character counts (accumulate on all rows; very fast in C-implemented Counter)
            fr_char_counter.update(fr_s)
            eg_char_counter.update(eg_s)

            # Word vocab counts (sample first 100k rows to keep RAM & speed tight if huge, or track up to 100k)
            if total_rows <= 100000:
                fr_word_counter.update(fr_words)
                fr_word_lower_counter.update(w.lower() for w in fr_words)
                eg_word_counter.update(eg_words)

            # Collect samples
            if len(short_samples) < 5 and fll == 1 and 10 <= fcl <= 60:
                short_samples.append({"id": rid, "fr": fr_s, "eg": eg_s})
            elif len(medium_samples) < 3 and fll == 1 and 80 <= fcl <= 250:
                medium_samples.append({"id": rid, "fr": fr_s, "eg": eg_s})
            if len(weird_samples) < 8 and (cr < 0.25 or cr > 2.5):
                weird_samples.append({
                    "reason": f"char_ratio={cr:.2f}",
                    "id": rid,
                    "fr_len": fcl,
                    "eg_len": ecl,
                    "fr": fr_s[:120],
                    "eg": eg_s[:120],
                })

            if total_rows % 100000 == 0:
                print(f"  processed {total_rows:,} rows in {time.time() - t0:.1f}s...")

    valid_rows = len(fr_char_lens)
    for d in "0123456789":
        fr_digit_counts[d] = fr_char_counter.get(d, 0)

    # Alef / Taa / Yaa stats in Egyptian
    arabic_variants = {
        "ا": eg_char_counter.get("ا", 0),
        "أ": eg_char_counter.get("أ", 0),
        "إ": eg_char_counter.get("إ", 0),
        "آ": eg_char_counter.get("آ", 0),
        "ة": eg_char_counter.get("ة", 0),
        "ه": eg_char_counter.get("ه", 0),
        "ي": eg_char_counter.get("ي", 0),
        "ى": eg_char_counter.get("ى", 0),
        "ئ": eg_char_counter.get("ئ", 0),
        "ؤ": eg_char_counter.get("ؤ", 0),
        "ء": eg_char_counter.get("ء", 0),
    }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "header": header,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "malformed_rows": malformed_rows,
        "missing_id": missing_id,
        "dup_ids": dup_ids,
        "empty_franco": empty_franco,
        "empty_egyptian": empty_egyptian,
        "dup_pairs": dup_pairs,
        "dup_franco_same_egy": dup_franco_same_egy,
        "dup_franco_conflict": dup_franco_conflict,
        "lengths": {
            "franco_chars": summarize_dist(fr_char_lens),
            "egyptian_chars": summarize_dist(eg_char_lens),
            "franco_words": summarize_dist(fr_word_lens),
            "egyptian_words": summarize_dist(eg_word_lens),
            "franco_lines": summarize_dist(fr_line_lens),
            "egyptian_lines": summarize_dist(eg_line_lens),
            "char_ratio_eg_over_fr": summarize_dist(char_ratios),
            "word_ratio_eg_over_fr": summarize_dist(word_ratios),
        },
        "alignment": {
            "multiline_rows": multiline_rows,
            "multiline_pct": round(100.0 * multiline_rows / max(valid_rows, 1), 2),
            "multiline_exact_line_match": multiline_exact_line_match,
            "multiline_exact_line_match_pct": round(
                100.0 * multiline_exact_line_match / max(multiline_rows, 1), 2
            ),
            "multiline_nonempty_line_match": multiline_nonempty_line_match,
            "multiline_nonempty_line_match_pct": round(
                100.0 * multiline_nonempty_line_match / max(multiline_rows, 1), 2
            ),
            "total_lines_if_split_aligned": total_aligned_lines,
            "exact_word_count_match_pct": round(
                100.0 * exact_word_count_match / max(valid_rows, 1), 2
            ),
            "close_word_count_match_pct": round(
                100.0 * close_word_count_match / max(valid_rows, 1), 2
            ),
        },
        "script_and_noise_pct": {
            "fr_has_upper": round(100.0 * fr_has_upper / max(valid_rows, 1), 2),
            "fr_has_arabic": round(100.0 * fr_has_arabic / max(valid_rows, 1), 2),
            "fr_has_digits": round(100.0 * fr_has_digits / max(valid_rows, 1), 2),
            "fr_has_qmark_en": round(100.0 * fr_has_qmark_en / max(valid_rows, 1), 2),
            "eg_has_latin": round(100.0 * eg_has_latin / max(valid_rows, 1), 2),
            "eg_has_diacritics": round(100.0 * eg_has_diacritics / max(valid_rows, 1), 2),
            "eg_has_tatweel": round(100.0 * eg_has_tatweel / max(valid_rows, 1), 2),
            "eg_has_arabic_indic_digits": round(
                100.0 * eg_has_arabic_indic_digits / max(valid_rows, 1), 2
            ),
            "eg_has_western_digits": round(
                100.0 * eg_has_western_digits / max(valid_rows, 1), 2
            ),
            "eg_has_qmark_en": round(100.0 * eg_has_qmark_en / max(valid_rows, 1), 2),
            "eg_has_qmark_ar": round(100.0 * eg_has_qmark_ar / max(valid_rows, 1), 2),
        },
        "franco_digit_char_counts": dict(fr_digit_counts),
        "egyptian_arabic_variants": arabic_variants,
        "char_vocab": {
            "franco_unique_chars": len(fr_char_counter),
            "egyptian_unique_chars": len(eg_char_counter),
            "franco_top_50_chars": fr_char_counter.most_common(50),
            "egyptian_top_50_chars": eg_char_counter.most_common(50),
        },
        "word_vocab_first_100k_rows": {
            "franco_raw_unique_words": len(fr_word_counter),
            "franco_raw_hapax": sum(1 for v in fr_word_counter.values() if v == 1),
            "franco_lower_unique_words": len(fr_word_lower_counter),
            "franco_lower_hapax": sum(1 for v in fr_word_lower_counter.values() if v == 1),
            "egyptian_unique_words": len(eg_word_counter),
            "egyptian_hapax": sum(1 for v in eg_word_counter.values() if v == 1),
        },
        "samples": {
            "short": short_samples,
            "medium": medium_samples,
            "multiline": multiline_samples,
            "weird": weird_samples,
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out_f:
        json.dump(summary, out_f, ensure_ascii=False, indent=2)

    print(f"\nDone in {summary['elapsed_sec']}s! Saved to {args.output}")
    print("\n=== KEY EDA SUMMARY ===")
    for k in [
        "total_rows", "valid_rows", "malformed_rows", "empty_franco", "empty_egyptian",
        "dup_ids", "dup_pairs", "dup_franco_same_egy", "dup_franco_conflict",
    ]:
        print(f"  {k}: {summary[k]:,}")

    print("\n=== LENGTHS ===")
    for k, v in summary["lengths"].items():
        print(f"  {k}: {v}")

    print("\n=== ALIGNMENT ===")
    for k, v in summary["alignment"].items():
        print(f"  {k}: {v}")

    print("\n=== SCRIPT & NOISE (%) ===")
    for k, v in summary["script_and_noise_pct"].items():
        print(f"  {k}: {v}%")

    print("\n=== FRANCO DIGIT COUNTS ===")
    print(" ", summary["franco_digit_char_counts"])

    print("\n=== EGYPTIAN ARABIC VARIANTS ===")
    print(" ", summary["egyptian_arabic_variants"])

    print("\n=== CHAR VOCAB ===")
    print(f"  franco_unique_chars: {summary['char_vocab']['franco_unique_chars']}")
    print(f"  egyptian_unique_chars: {summary['char_vocab']['egyptian_unique_chars']}")

    print("\n=== WORD VOCAB (FIRST 100K ROWS) ===")
    for k, v in summary["word_vocab_first_100k_rows"].items():
        print(f"  {k}: {v:,}")

    print("\n=== SHORT SAMPLES ===")
    for s in short_samples:
        print(f"  [ID {s['id']}] FR: {s['fr']}")
        print(f"             EG: {s['eg']}")

    print("\n=== MULTILINE SAMPLES (first 3 lines) ===")
    for s in multiline_samples:
        print(f"  [ID {s['id']}] fr_lines={s['fr_lines']}, eg_lines={s['eg_lines']}")
        for fl, el in zip(s["fr_preview"], s["eg_preview"]):
            print(f"    FR: {fl[:100]}")
            print(f"    EG: {el[:100]}")

    print("\n=== WEIRD SAMPLES ===")
    for s in weird_samples[:5]:
        print(f"  {s}")


if __name__ == "__main__":
    main()
