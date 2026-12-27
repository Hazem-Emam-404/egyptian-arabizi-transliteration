"""Inspect casing patterns in Franco -> Egyptian training data:
1. Specific records containing PDR, DNA, GMT
2. Specific records containing mid-word uppercase (like daGht, tafreeG, [a-z][A-Z])
3. Overall quantitative breakdown of uppercase usage:
   - ALL-CAPS acronyms ([A-Z]{2,6}) and how often they stay verbatim in Egyptian
   - Title-case / Capitalized words ([A-Z][a-z]+)
   - Mid-word uppercase ([a-z][A-Z])
"""

import csv
import os
import re
import sys
import time

_max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(_max_int)
        break
    except OverflowError:
        _max_int //= 10

ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
MID_UPPER_RE = re.compile(r"\b[a-z0-9]+[A-Z][a-zA-Z0-9']*\b")
CAP_WORD_RE = re.compile(r"\b[A-Z][a-z0-9']+\b")


def main():
    path = "/content/splits/train_ablation_500k.csv"
    if not os.path.exists(path):
        path = "/content/drive/MyDrive/NLP_Project/splits/train_ablation_500k.csv"

    t0 = time.time()
    total = 0

    # Specific examples requested
    ex_pdr = []
    ex_dna = []
    ex_gmt = []
    ex_daght_tafreeg = []
    ex_mid_upper = []
    ex_acronyms_kept = []
    ex_acronyms_translit = []

    # Quantitative counts
    rows_with_any_upper = 0
    rows_with_acronym = 0
    rows_with_mid_upper = 0
    total_acronyms = 0
    acronyms_verbatim_in_eg = 0
    total_mid_upper_tokens = 0
    total_cap_words = 0

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for rid, fr, eg in reader:
            total += 1
            if not any(c.isupper() for c in fr):
                continue
            rows_with_any_upper += 1

            # Specific keyword matches
            if len(ex_pdr) < 5 and re.search(r"\bPDR\b", fr):
                ex_pdr.append((rid, fr, eg))
            if len(ex_dna) < 5 and re.search(r"\bDNA\b", fr):
                ex_dna.append((rid, fr, eg))
            if len(ex_gmt) < 5 and re.search(r"\bGMT\b", fr):
                ex_gmt.append((rid, fr, eg))
            if len(ex_daght_tafreeg) < 8 and (
                "daGht" in fr or "tafreeG" in fr or "Ght" in fr or "eeG" in fr
            ):
                ex_daght_tafreeg.append((rid, fr, eg))

            # Acronyms
            acrs = ACRONYM_RE.findall(fr)
            if acrs:
                rows_with_acronym += 1
                for a in acrs:
                    total_acronyms += 1
                    if a in eg:
                        acronyms_verbatim_in_eg += 1
                        if len(ex_acronyms_kept) < 5 and a not in ("DNA", "GMT", "PDR"):
                            ex_acronyms_kept.append((rid, a, fr, eg))
                    else:
                        if len(ex_acronyms_translit) < 5:
                            ex_acronyms_translit.append((rid, a, fr, eg))

            # Mid-word uppercase
            mids = MID_UPPER_RE.findall(fr)
            if mids:
                rows_with_mid_upper += 1
                total_mid_upper_tokens += len(mids)
                if len(ex_mid_upper) < 10:
                    ex_mid_upper.append((rid, mids[:3], fr, eg))

            total_cap_words += len(CAP_WORD_RE.findall(fr))

    print(f"Scanned {total:,} lines from {path} in {time.time() - t0:.1f}s\n")
    print("=== QUANTITATIVE CASING SUMMARY (500,000 TRAINING LINES) ===")
    print(f"  Lines with ANY uppercase letter       : {rows_with_any_upper:,} ({100*rows_with_any_upper/total:.2f}%)")
    print(f"  Capitalized words ([A-Z][a-z]+)       : {total_cap_words:,}")
    print(f"  Lines with ALL-CAPS acronym ([A-Z]2-6): {rows_with_acronym:,} ({100*rows_with_acronym/total:.2f}%)")
    print(f"    -> Total acronym occurrences        : {total_acronyms:,}")
    print(f"    -> Kept VERBATIM in Egyptian output : {acronyms_verbatim_in_eg:,} ({100*acronyms_verbatim_in_eg/max(total_acronyms,1):.2f}%)")
    print(f"  Lines with mid-word upper ([a-z][A-Z]): {rows_with_mid_upper:,} ({100*rows_with_mid_upper/total:.2f}%)")
    print(f"    -> Total mid-word upper tokens      : {total_mid_upper_tokens:,}")

    def show_section(title, items):
        print(f"\n=== {title} ({len(items)} shown) ===")
        for item in items:
            if len(item) == 3:
                rid, fr, eg = item
                print(f"  [ID {rid}]")
            else:
                rid, tag, fr, eg = item
                print(f"  [ID {rid} | match={tag}]")
            print(f"    FR: {fr[:260]}")
            print(f"    EG: {eg[:260]}")

    show_section("RECORDS WITH 'DNA'", ex_dna)
    show_section("RECORDS WITH 'GMT'", ex_gmt)
    show_section("RECORDS WITH 'PDR'", ex_pdr)
    show_section("RECORDS WITH 'daGht' / 'tafreeG' / '*Ght*' / '*eeG*'", ex_daght_tafreeg)
    show_section("GENERAL MID-WORD UPPERCASE EXAMPLES ([a-z][A-Z])", ex_mid_upper)
    show_section("OTHER ACRONYMS KEPT VERBATIM IN EGYPTIAN", ex_acronyms_kept)
    show_section("ACRONYMS TRANSLITERATED / CHANGED IN EGYPTIAN", ex_acronyms_translit)


if __name__ == "__main__":
    main()
