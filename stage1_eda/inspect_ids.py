"""Inspect full rows from dataset.csv by ID."""

import argparse
import csv
import sys

csv.field_size_limit(sys.maxsize)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="/content/drive/MyDrive/NLP_Project/dataset.csv",
    )
    parser.add_argument("--ids", nargs="+", required=True)
    args = parser.parse_args()

    target_ids = set(args.ids)
    found = {}

    with open(args.dataset, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if len(row) >= 3 and row[0] in target_ids:
                found[row[0]] = (row[1], row[2])
                if len(found) == len(target_ids):
                    break

    for rid in args.ids:
        print("=" * 80)
        if rid not in found:
            print(f"ID {rid}: NOT FOUND")
            continue
        fr, eg = found[rid]
        fr_lines = fr.splitlines()
        eg_lines = eg.splitlines()
        print(f"ID: {rid}")
        print(f"Franco  : {len(fr)} chars | {len(fr.split())} words | {len(fr_lines)} lines")
        print(f"Egyptian: {len(eg)} chars | {len(eg.split())} words | {len(eg_lines)} lines")
        print(f"Char ratio (eg/fr): {len(eg) / max(len(fr), 1):.3f}")
        print("-" * 40 + " FRANCO " + "-" * 32)
        print(fr)
        print("-" * 40 + " EGYPTIAN " + "-" * 30)
        print(eg)
        print()


if __name__ == "__main__":
    main()
