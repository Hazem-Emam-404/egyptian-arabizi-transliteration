"""Team Model Evaluator for Egyptian Arabizi (Franco) -> Egyptian Arabic Transliteration.

Loads `general_test.csv` (in the same directory by default) and dynamically imports a
team member's `inference.py`, runs inference across all records, and reports all metrics
specified in NLP-Project-F26.pdf:
  1. Character Error Rate (CER) — primary ranking metric (lower is better)
  2. Word Error Rate (WER) — complementary metric (lower is better)
  3. Exact-Match Accuracy — complementary metric (higher is better)

Plus runtime/throughput stats and worst-error samples for team error analysis.

Usage:
    # Default: uses ./general_test.csv and ./inference.py
    python evaluate.py

    # Evaluate a specific teammate's inference.py
    python evaluate.py --inference path/to/member_inference.py --output results_member1.json

    # Quick test on first N rows
    python evaluate.py --max-rows 200 --batch-size 32
"""

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Cross-platform safe CSV field size limit (Windows C long is 32-bit)
_max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(_max_int)
        break
    except OverflowError:
        _max_int //= 10

# Ensure Arabic text prints cleanly on Windows terminals
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Use fast C-accelerated Levenshtein if installed, else pure-Python fallback.
try:
    from rapidfuzz.distance import Levenshtein as _RFLevenshtein

    def _levenshtein(seq_a, seq_b) -> int:
        return _RFLevenshtein.distance(seq_a, seq_b)

    _BACKEND = "rapidfuzz"
except ImportError:
    _BACKEND = "pure_python"

    def _levenshtein(seq_a, seq_b) -> int:
        """Exact Levenshtein edit distance for strings or token lists (O(min(m, n)) RAM)."""
        if seq_a == seq_b:
            return 0
        len_a, len_b = len(seq_a), len(seq_b)
        if len_a == 0:
            return len_b
        if len_b == 0:
            return len_a
        if len_a < len_b:
            seq_a, seq_b = seq_b, seq_a
            len_a, len_b = len_b, len_a

        prev = list(range(len_b + 1))
        for i, ca in enumerate(seq_a, start=1):
            curr = [i] + [0] * len_b
            for j, cb in enumerate(seq_b, start=1):
                cost = 0 if ca == cb else 1
                ins = curr[j - 1] + 1
                dele = prev[j] + 1
                sub = prev[j - 1] + cost
                curr[j] = ins if ins <= dele and ins <= sub else (dele if dele <= sub else sub)
            prev = curr
        return prev[len_b]


def load_inference_module(inference_path: Path):
    """Dynamically import a team member's inference.py module."""
    if not inference_path.exists():
        raise FileNotFoundError(f"Inference file not found: {inference_path}")

    # Add inference.py's parent folder to sys.path so local helper imports work.
    parent_dir = str(inference_path.resolve().parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    spec = importlib.util.spec_from_file_location("member_inference", str(inference_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load Python module from: {inference_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "predict") or not callable(module.predict):
        raise AttributeError(
            f"{inference_path} must define a callable `predict(text: str) -> str` function."
        )
    return module


def load_test_dataset(csv_path: Path, max_rows: int = 0) -> List[Tuple[str, str, str]]:
    """Load test CSV containing (ID, Franco, Egyptian) or (Franco, Egyptian)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {csv_path}")

    records: List[Tuple[str, str, str]] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header row: {csv_path}")

        col_map = {name.strip().lower(): name for name in reader.fieldnames}
        franco_col = col_map.get("franco")
        egyptian_col = col_map.get("egyptian")
        id_col = col_map.get("id")

        if franco_col is None or egyptian_col is None:
            raise ValueError(
                f"CSV must contain 'Franco' and 'Egyptian' columns. Found: {reader.fieldnames}"
            )

        for idx, row in enumerate(reader, start=1):
            rid = (row[id_col].strip() if id_col and row.get(id_col) else str(idx))
            # Pass raw, untouched text straight from CSV so inference.py owns ALL preprocessing.
            fr = row.get(franco_col) or ""
            eg = row.get(egyptian_col) or ""
            if not fr.strip() or not eg.strip():
                continue
            records.append((rid, fr, eg))
            if max_rows and len(records) >= max_rows:
                break

    if not records:
        raise ValueError(f"No valid non-empty records found in {csv_path}")
    return records


def run_predictions(
    module,
    inputs: List[str],
    batch_size: int = 32,
) -> Tuple[List[str], float]:
    """Run inference using predict_batch if available, otherwise predict."""
    has_batch = hasattr(module, "predict_batch") and callable(module.predict_batch)
    preds: List[str] = []
    n = len(inputs)

    t0 = time.perf_counter()
    if has_batch and batch_size > 1:
        for start in range(0, n, batch_size):
            chunk = inputs[start : start + batch_size]
            batch_out = module.predict_batch(chunk)
            if not isinstance(batch_out, list) or len(batch_out) != len(chunk):
                raise ValueError(
                    f"predict_batch() must return a list of {len(chunk)} strings, "
                    f"got {type(batch_out).__name__} of length "
                    f"{len(batch_out) if hasattr(batch_out, '__len__') else 'N/A'}"
                )
            for out in batch_out:
                if not isinstance(out, str):
                    raise TypeError(f"predict_batch() returned non-str element: {type(out).__name__}")
                preds.append(out)
            done = min(start + batch_size, n)
            if done == n or done % max(batch_size * 5, 100) < batch_size:
                elapsed = time.perf_counter() - t0
                print(f"  Predicted {done:,}/{n:,} records ({elapsed:.1f}s)...", flush=True)
    else:
        for i, text in enumerate(inputs, start=1):
            out = module.predict(text)
            if not isinstance(out, str):
                raise TypeError(f"predict() must return str, got {type(out).__name__}")
            preds.append(out)
            if i == n or i % 100 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  Predicted {i:,}/{n:,} records ({elapsed:.1f}s)...", flush=True)

    total_infer_sec = time.perf_counter() - t0
    return preds, total_infer_sec


def compute_metrics(
    records: List[Tuple[str, str, str]],
    predictions: List[str],
    top_k_errors: int = 10,
) -> Tuple[Dict, List[Dict]]:
    """Compute corpus/macro CER, corpus/macro WER, Exact-Match Accuracy, and error rows."""
    total_char_edits = 0
    total_ref_chars = 0
    total_pred_chars = 0

    total_word_edits = 0
    total_ref_words = 0

    exact_matches = 0
    empty_preds = 0
    sample_cers: List[float] = []
    sample_wers: List[float] = []
    per_row_results: List[Dict] = []

    for (rid, fr, ref), pred in zip(records, predictions):
        if not pred.strip():
            empty_preds += 1

        c_edits = _levenshtein(pred, ref)
        c_len = max(len(ref), 1)
        s_cer = c_edits / c_len

        pred_words = pred.split()
        ref_words = ref.split()
        w_edits = _levenshtein(pred_words, ref_words)
        w_len = max(len(ref_words), 1)
        s_wer = w_edits / w_len

        is_exact = pred == ref
        if is_exact:
            exact_matches += 1

        total_char_edits += c_edits
        total_ref_chars += len(ref)
        total_pred_chars += len(pred)
        total_word_edits += w_edits
        total_ref_words += len(ref_words)

        sample_cers.append(s_cer)
        sample_wers.append(s_wer)

        per_row_results.append(
            {
                "ID": rid,
                "Franco": fr,
                "Egyptian_Ref": ref,
                "Egyptian_Pred": pred,
                "CER": round(s_cer, 6),
                "WER": round(s_wer, 6),
                "ExactMatch": is_exact,
                "CharEdits": c_edits,
                "RefChars": len(ref),
            }
        )

    n = len(records)
    corpus_cer = total_char_edits / max(total_ref_chars, 1)
    macro_cer = sum(sample_cers) / n
    corpus_wer = total_word_edits / max(total_ref_words, 1)
    macro_wer = sum(sample_wers) / n
    exact_match_acc = exact_matches / n

    worst = sorted(per_row_results, key=lambda r: (-r["CER"], -r["CharEdits"]))[:top_k_errors]
    worst_preview = [
        {
            "ID": r["ID"],
            "CER_pct": round(r["CER"] * 100.0, 2),
            "WER_pct": round(r["WER"] * 100.0, 2),
            "Franco": r["Franco"][:200],
            "Egyptian_Ref": r["Egyptian_Ref"][:200],
            "Egyptian_Pred": r["Egyptian_Pred"][:200],
        }
        for r in worst
    ]

    metrics = {
        "num_records": n,
        "cer_corpus": round(corpus_cer, 6),
        "cer_corpus_pct": round(corpus_cer * 100.0, 4),
        "cer_macro_pct": round(macro_cer * 100.0, 4),
        "wer_corpus": round(corpus_wer, 6),
        "wer_corpus_pct": round(corpus_wer * 100.0, 4),
        "wer_macro_pct": round(macro_wer * 100.0, 4),
        "exact_match_accuracy": round(exact_match_acc, 6),
        "exact_match_accuracy_pct": round(exact_match_acc * 100.0, 4),
        "exact_match_count": exact_matches,
        "empty_predictions": empty_preds,
        "total_char_edits": total_char_edits,
        "total_ref_chars": total_ref_chars,
        "total_pred_chars": total_pred_chars,
        "pred_to_ref_char_ratio": round(total_pred_chars / max(total_ref_chars, 1), 4),
        "total_word_edits": total_word_edits,
        "total_ref_words": total_ref_words,
        "worst_examples": worst_preview,
    }
    return metrics, per_row_results


def main():
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Evaluate a team member's inference.py on general_test.csv."
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=script_dir / "general_test.csv",
        help="Path to test CSV (default: general_test.csv in the same folder as evaluate.py).",
    )
    parser.add_argument(
        "--inference",
        type=Path,
        default=script_dir / "inference.py",
        help="Path to the member's inference.py (default: inference.py in the same folder).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size when predict_batch() is available (default: 32).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional limit on number of test rows for quick checks (0 = all rows).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to save JSON evaluation report (default: eval_results_<inference_stem>.json).",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        default=None,
        help="Optional CSV path to save per-record predictions and CER/WER for error analysis.",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("Egyptian Arabizi -> Egyptian Arabic | Standardized Team Evaluator")
    print("=" * 72)
    print(f"Test dataset     : {args.test_csv}")
    print(f"Inference module : {args.inference}")
    print(f"Edit-dist backend: {_BACKEND}")

    # 1. Load test data
    records = load_test_dataset(args.test_csv, max_rows=args.max_rows)
    print(f"Loaded {len(records):,} valid test records.")

    # 2. Load member's inference module & model once
    module = load_inference_module(args.inference)
    t_load = time.perf_counter()
    if hasattr(module, "load_model") and callable(module.load_model):
        print("Calling load_model() ...")
        module.load_model()
    load_sec = time.perf_counter() - t_load

    model_info = {}
    if hasattr(module, "get_model_info") and callable(module.get_model_info):
        info = module.get_model_info()
        if isinstance(info, dict):
            model_info = info

    # 3. Smoke test on a short sample before running the full test set
    smoke_out = module.predict("ana 3ayz aroo7 el gam3a")
    if not isinstance(smoke_out, str):
        raise TypeError(f"Smoke test failed: predict() returned {type(smoke_out).__name__}, expected str.")
    print(f"Model loaded in {load_sec:.2f}s | Smoke test: 'ana 3ayz aroo7 el gam3a' -> {smoke_out!r}")

    # 4. Run full inference
    inputs = [r[1] for r in records]
    has_batch = hasattr(module, "predict_batch") and callable(module.predict_batch)
    print(
        f"Running inference ({'predict_batch, bs=' + str(args.batch_size) if has_batch and args.batch_size > 1 else 'predict'}) ..."
    )
    predictions, infer_sec = run_predictions(module, inputs, batch_size=args.batch_size)

    # 5. Compute metrics
    print("Computing CER, WER, and Exact-Match Accuracy ...")
    metrics, per_row = compute_metrics(records, predictions)

    total_input_chars = sum(len(x) for x in inputs)
    runtime = {
        "model_load_sec": round(load_sec, 3),
        "inference_total_sec": round(infer_sec, 3),
        "avg_ms_per_record": round(1000.0 * infer_sec / len(records), 2),
        "input_chars_per_sec": round(total_input_chars / max(infer_sec, 1e-9), 1),
        "used_predict_batch": bool(has_batch and args.batch_size > 1),
        "batch_size": args.batch_size if (has_batch and args.batch_size > 1) else 1,
    }

    report = {
        "model_info": model_info,
        "inference_file": str(args.inference),
        "test_csv": str(args.test_csv),
        "runtime": runtime,
        "metrics": metrics,
    }

    # 6. Print clean summary table
    print("\n" + "=" * 72)
    print("EVALUATION RESULTS")
    print("=" * 72)
    if model_info:
        for k, v in model_info.items():
            print(f"  {k:22s}: {v}")
        print("-" * 72)
    print(f"  Records evaluated     : {metrics['num_records']:,}")
    print(f"  CER (Corpus, PRIMARY) : {metrics['cer_corpus_pct']:.4f}%  (lower is better)")
    print(f"  CER (Macro / sample)  : {metrics['cer_macro_pct']:.4f}%")
    print(f"  WER (Corpus)          : {metrics['wer_corpus_pct']:.4f}%  (lower is better)")
    print(f"  WER (Macro / sample)  : {metrics['wer_macro_pct']:.4f}%")
    print(
        f"  Exact-Match Accuracy  : {metrics['exact_match_accuracy_pct']:.4f}%  "
        f"({metrics['exact_match_count']:,}/{metrics['num_records']:,}, higher is better)"
    )
    print(f"  Empty predictions     : {metrics['empty_predictions']:,}")
    print(f"  Pred/Ref char ratio   : {metrics['pred_to_ref_char_ratio']:.4f}")
    print(
        f"  Inference speed       : {runtime['avg_ms_per_record']:.2f} ms/record "
        f"({runtime['input_chars_per_sec']:,.1f} chars/s, total {runtime['inference_total_sec']:.1f}s)"
    )
    print("=" * 72)

    # 7. Save JSON report
    out_json = args.output or (script_dir / f"eval_results_{args.inference.stem}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved JSON report to: {out_json}")

    # 8. Optionally save per-record predictions CSV
    if args.save_predictions:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "ID", "Franco", "Egyptian_Ref", "Egyptian_Pred",
            "CER", "WER", "ExactMatch", "CharEdits", "RefChars",
        ]
        with open(args.save_predictions, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_row)
        print(f"Saved per-record predictions to: {args.save_predictions}")


if __name__ == "__main__":
    main()
