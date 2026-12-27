"""Check character frequency tail, invisible/whitespace chars, and newline conventions on train.csv.

Runs on the globally shuffled train.csv (default: first 100,000 docs ~= 230M Franco chars,
taking ~25-40s) and saves a JSON summary for data-driven vocabulary & inference decisions.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter

_max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(_max_int)
        break
    except OverflowError:
        _max_int //= 10

MULTI_SPACE_RE = re.compile(r" {2,}")
INVISIBLE_CHARS = {
    "\u200b": "ZWSP",
    "\u200c": "ZWNJ",
    "\u200d": "ZWJ",
    "\u200e": "LRM",
    "\u200f": "RLM",
    "\ufeff": "BOM_INNER",
    "\u00a0": "NBSP",
    "\u00ad": "SOFT_HYPHEN",
    "\u202a": "LRE",
    "\u202b": "RLE",
    "\u202c": "PDF",
    "\u202d": "LRO",
    "\u202e": "RLO",
}


def char_script_bucket(ch: str) -> str:
    cp = ord(ch)
    cat = unicodedata.category(ch)
    if cat in ("Cc", "Cf"):
        return "control_or_format"
    if ch in ("\n", "\t", " "):
        return "whitespace"
    if "a" <= ch <= "z" or "A" <= ch <= "Z":
        return "ascii_latin"
    if "0" <= ch <= "9":
        return "ascii_digit"
    if 0x0660 <= cp <= 0x0669 or 0x06F0 <= cp <= 0x06F9:
        return "arabic_indic_digit"
    if 0x064B <= cp <= 0x065F or cp == 0x0670:
        return "arabic_diacritic"
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
        return "arabic_letter_or_punct"
    if 0x0021 <= cp <= 0x007E:
        return "ascii_punct_symbol"
    if 0x00C0 <= cp <= 0x024F:
        return "extended_latin"
    if cat.startswith("P") or cat.startswith("S"):
        return "unicode_punct_or_symbol"
    return "other_foreign_script"


def coverage_stats(counter: Counter):
    total = sum(counter.values())
    ranked = counter.most_common()
    top_ns = [50, 80, 100, 120, 150, 180, 200, 250, 300, 500]
    by_top_n = {}
    running = 0
    idx = 0
    for n in top_ns:
        while idx < min(n, len(ranked)):
            running += ranked[idx][1]
            idx += 1
        by_top_n[str(n)] = round(100.0 * running / max(total, 1), 5)

    by_min_freq = {}
    for mf in [5, 10, 50, 100, 500, 1000, 5000]:
        kept_chars = [c for c, cnt in ranked if cnt >= mf]
        kept_occ = sum(cnt for _, cnt in ranked if cnt >= mf)
        by_min_freq[str(mf)] = {
            "vocab_size": len(kept_chars),
            "coverage_pct": round(100.0 * kept_occ / max(total, 1), 5),
        }

    # Bucketize tail outside top 150
    tail_buckets_unique = Counter()
    tail_buckets_occ = Counter()
    for ch, cnt in ranked[150:]:
        b = char_script_bucket(ch)
        tail_buckets_unique[b] += 1
        tail_buckets_occ[b] += cnt

    rank_51_160 = [
        {"rank": i + 1, "char": ch, "code": f"U+{ord(ch):04X}", "count": cnt}
        for i, (ch, cnt) in enumerate(ranked[50:160], start=50)
    ]

    return {
        "total_chars": total,
        "unique_chars": len(ranked),
        "coverage_by_top_n_pct": by_top_n,
        "coverage_by_min_freq": by_min_freq,
        "tail_after_top150_unique_by_script": dict(tail_buckets_unique),
        "tail_after_top150_occ_by_script": dict(tail_buckets_occ),
        "chars_rank_51_to_160": rank_51_160,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-csv",
        default="/content/splits/train.csv",
        help="Path to train.csv (falls back to Drive if missing)",
    )
    parser.add_argument(
        "--output",
        default="/content/drive/MyDrive/NLP_Project/splits/char_newline_check.json",
    )
    parser.add_argument("--max-rows", type=int, default=100000)
    args = parser.parse_args()

    train_path = args.train_csv
    if not os.path.exists(train_path):
        train_path = "/content/drive/MyDrive/NLP_Project/splits/train.csv"

    t0 = time.time()
    print(f"Scanning up to {args.max_rows:,} shuffled docs from {train_path} ...")

    n_docs = 0
    multiline_docs = 0

    # Blank line (\n\n) 2x2 table on multi-line docs
    nl_both_blank = 0
    nl_fr_blank_eg_single = 0
    nl_fr_single_eg_blank = 0
    nl_neither_blank = 0

    # Exact blank-line count error simulation:
    # Strategy A: keep Franco's exact blank-line count (diff = |fr_blank_lines - eg_blank_lines|)
    # Strategy B: always drop all blank lines (diff = eg_blank_lines)
    strat_keep_blank_errors = 0
    strat_drop_blank_errors = 0
    total_eg_chars_multiline = 0

    # Horizontal whitespace & invisible chars
    fr_has_multi_space = 0
    eg_has_multi_space = 0
    both_have_multi_space = 0
    fr_has_tab = 0
    eg_has_tab = 0

    fr_inv_docs = Counter()
    eg_inv_docs = Counter()
    fr_inv_occ = Counter()
    eg_inv_occ = Counter()

    fr_chars = Counter()
    eg_chars = Counter()

    with open(train_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == ["ID", "Franco", "Egyptian"], f"Unexpected header: {header}"

        for row in reader:
            n_docs += 1
            _, fr, eg = row

            fr_chars.update(fr)
            eg_chars.update(eg)

            # Newline & blank-line analysis
            if "\n" in fr or "\n" in eg:
                multiline_docs += 1
                total_eg_chars_multiline += len(eg)
                fr_lines = fr.split("\n")
                eg_lines = eg.split("\n")
                fr_blanks = sum(1 for l in fr_lines if not l.strip())
                eg_blanks = sum(1 for l in eg_lines if not l.strip())

                if fr_blanks > 0 and eg_blanks > 0:
                    nl_both_blank += 1
                elif fr_blanks > 0 and eg_blanks == 0:
                    nl_fr_blank_eg_single += 1
                elif fr_blanks == 0 and eg_blanks > 0:
                    nl_fr_single_eg_blank += 1
                else:
                    nl_neither_blank += 1

                strat_keep_blank_errors += abs(fr_blanks - eg_blanks)
                strat_drop_blank_errors += eg_blanks

            # Horizontal whitespace
            f_ms = bool(MULTI_SPACE_RE.search(fr))
            e_ms = bool(MULTI_SPACE_RE.search(eg))
            if f_ms:
                fr_has_multi_space += 1
            if e_ms:
                eg_has_multi_space += 1
            if f_ms and e_ms:
                both_have_multi_space += 1
            if "\t" in fr:
                fr_has_tab += 1
            if "\t" in eg:
                eg_has_tab += 1

            # Invisible/special format chars
            for ch, name in INVISIBLE_CHARS.items():
                fc = fr.count(ch)
                if fc:
                    fr_inv_docs[name] += 1
                    fr_inv_occ[name] += fc
                ec = eg.count(ch)
                if ec:
                    eg_inv_docs[name] += 1
                    eg_inv_occ[name] += ec

            if n_docs % 25000 == 0:
                print(f"  scanned {n_docs:,} docs ({time.time() - t0:.1f}s)...")
            if args.max_rows and n_docs >= args.max_rows:
                break

    summary = {
        "docs_scanned": n_docs,
        "elapsed_sec": round(time.time() - t0, 2),
        "newline_analysis_multiline_docs": {
            "multiline_docs": multiline_docs,
            "both_have_blank_lines": nl_both_blank,
            "both_have_blank_lines_pct": round(100.0 * nl_both_blank / max(multiline_docs, 1), 2),
            "fr_has_blank_eg_single_only": nl_fr_blank_eg_single,
            "fr_has_blank_eg_single_only_pct": round(100.0 * nl_fr_blank_eg_single / max(multiline_docs, 1), 2),
            "fr_single_only_eg_has_blank": nl_fr_single_eg_blank,
            "fr_single_only_eg_has_blank_pct": round(100.0 * nl_fr_single_eg_blank / max(multiline_docs, 1), 2),
            "neither_has_blank_lines": nl_neither_blank,
            "neither_has_blank_lines_pct": round(100.0 * nl_neither_blank / max(multiline_docs, 1), 2),
            "blank_line_char_errors_if_keep_fr_blanks": strat_keep_blank_errors,
            "blank_line_char_errors_if_drop_all_blanks": strat_drop_blank_errors,
            "cer_impact_keep_fr_blanks_pct": round(100.0 * strat_keep_blank_errors / max(total_eg_chars_multiline, 1), 4),
            "cer_impact_drop_all_blanks_pct": round(100.0 * strat_drop_blank_errors / max(total_eg_chars_multiline, 1), 4),
        },
        "whitespace_and_invisibles": {
            "fr_has_multi_space_pct": round(100.0 * fr_has_multi_space / max(n_docs, 1), 2),
            "eg_has_multi_space_pct": round(100.0 * eg_has_multi_space / max(n_docs, 1), 2),
            "both_have_multi_space_pct": round(100.0 * both_have_multi_space / max(n_docs, 1), 2),
            "fr_has_tab_pct": round(100.0 * fr_has_tab / max(n_docs, 1), 3),
            "eg_has_tab_pct": round(100.0 * eg_has_tab / max(n_docs, 1), 3),
            "fr_invisible_docs": dict(fr_inv_docs),
            "fr_invisible_occ": dict(fr_inv_occ),
            "eg_invisible_docs": dict(eg_inv_docs),
            "eg_invisible_occ": dict(eg_inv_occ),
        },
        "franco_char_coverage": coverage_stats(fr_chars),
        "egyptian_char_coverage": coverage_stats(eg_chars),
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out_f:
        json.dump(summary, out_f, ensure_ascii=False, indent=2)

    print(f"\nDone in {summary['elapsed_sec']}s! Saved to {args.output}")
    print("\n=== 1. NEWLINE / BLANK-LINE ANALYSIS ===")
    for k, v in summary["newline_analysis_multiline_docs"].items():
        print(f"  {k}: {v}")

    print("\n=== 2. WHITESPACE & INVISIBLE CHARS ===")
    for k, v in summary["whitespace_and_invisibles"].items():
        print(f"  {k}: {v}")

    print("\n=== 3. FRANCO CHAR COVERAGE ===")
    fc = summary["franco_char_coverage"]
    print(f"  total={fc['total_chars']:,} | unique={fc['unique_chars']:,}")
    print("  top-N % :", fc["coverage_by_top_n_pct"])
    print("  min-freq:", fc["coverage_by_min_freq"])
    print("  tail (>150) unique:", fc["tail_after_top150_unique_by_script"])

    print("\n=== 4. EGYPTIAN CHAR COVERAGE ===")
    ec = summary["egyptian_char_coverage"]
    print(f"  total={ec['total_chars']:,} | unique={ec['unique_chars']:,}")
    print("  top-N % :", ec["coverage_by_top_n_pct"])
    print("  min-freq:", ec["coverage_by_min_freq"])
    print("  tail (>150) unique:", ec["tail_after_top150_unique_by_script"])


if __name__ == "__main__":
    main()
