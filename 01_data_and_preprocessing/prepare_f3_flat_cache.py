"""Build Clean Flattened-Document F3 Subword BPE (16k) Cache strictly from `splits/train.csv`.

Why this exists:
  - Phase 3 models (`model2_transformer_large`, `model3_conformer_seq2seq`) were trained on
    line-split `train_1024.csv` (median line = 175 chars ~ 55 BPE tokens).
  - Kaggle `test.csv` consists of clean single-line flattened multi-sentence documents
    (median = 1,581 chars ~ 550 BPE tokens, p90 = 2,735 chars ~ 950 BPE tokens, 0 newlines).
  - Feeding 1,800-char chunks to pre-finetuned models collapsed CER to 14.84% because
    positions >350 tokens received almost zero training gradient.

This script builds a 100% competition-legal (strictly `splits/train.csv` only!) memory-mapped
cache of clean flattened documents & aligned multi-line flattened chunks up to `max_seq_len=980`
BPE tokens (~2,750 chars), matching `test.csv`'s exact flattened single-line distribution.
"""

import argparse
import array
import csv
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm

_max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(_max_int)
        break
    except OverflowError:
        _max_int //= 10

_INVIS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")
_WS_RE = re.compile(r"\s+")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def flatten_text(s: str) -> str:
    s = _INVIS_RE.sub("", s)
    return _WS_RE.sub(" ", s.replace("\r", " ").replace("\n", " ")).strip()


def clean_line(s: str) -> str:
    s = _INVIS_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", default="/content/drive/MyDrive/NLP_Project/splits/train.csv")
    p.add_argument("--spm-model", default="/content/drive/MyDrive/NLP_Project/features/f3_subword/spm_bpe_16k.model")
    p.add_argument("--local-out", default="/content/f3_flat_cache")
    p.add_argument("--drive-out", default="/content/drive/MyDrive/NLP_Project/full_train_test/data_cache_flat")
    p.add_argument("--max-seq-len", type=int, default=980)
    p.add_argument("--pack-target-toks", type=int, default=900)
    p.add_argument("--min-ratio", type=float, default=0.68)
    p.add_argument("--max-ratio", type=float, default=1.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    local_dir = Path(args.local_out)
    drive_dir = Path(args.drive_out)
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir.mkdir(parents=True, exist_ok=True)

    if not args.force and (drive_dir / "meta.json").exists() and (drive_dir / "src_tokens.bin").exists():
        print(f"[CACHE HIT] Found pre-built flat cache in {drive_dir}. Syncing to {local_dir} ...", flush=True)
        t0 = time.time()
        for fn in ("src_tokens.bin", "tgt_tokens.bin", "offsets.npy", "meta.json"):
            if not (local_dir / fn).exists():
                shutil.copyfile(drive_dir / fn, local_dir / fn)
        print(f"Synced flat cache locally in {time.time() - t0:.1f}s!", flush=True)
        print((local_dir / "meta.json").read_text(encoding="utf-8"))
        return

    t0 = time.time()
    sp = spm.SentencePieceProcessor()
    sp.load(args.spm_model)
    assert sp.get_piece_size() == 16000
    assert sp.pad_id() == 0 and sp.bos_id() == 1 and sp.eos_id() == 2

    # First pass: build clean flattened (fr_str, eg_str) pairs in memory?
    # Better for low RAM: tokenize directly to disk, then shuffle offsets.npy (only ~20 MB)!
    src_bin = local_dir / "src_tokens.bin"
    tgt_bin = local_dir / "tgt_tokens.bin"
    offsets_list = []

    src_offset = 0
    tgt_offset = 0
    total_docs = 0
    clean_docs = 0
    whole_docs_kept = 0
    packed_chunks_kept = 0
    skipped_unaligned_long = 0

    src_buf = array.array("H")
    tgt_buf = array.array("H")
    FLUSH_EVERY = 50_000

    def emit_pair(s_ids, t_ids, f_src, f_tgt):
        nonlocal src_offset, tgt_offset, src_buf, tgt_buf
        sl, tl = len(s_ids), len(t_ids)
        if sl < 4 or tl < 5 or sl > args.max_seq_len or tl > args.max_seq_len:
            return False
        src_buf.extend(s_ids)
        tgt_buf.extend(t_ids)
        offsets_list.append((src_offset, sl, tgt_offset, tl))
        src_offset += sl
        tgt_offset += tl
        if len(offsets_list) % FLUSH_EVERY == 0:
            src_buf.tofile(f_src)
            tgt_buf.tofile(f_tgt)
            src_buf = array.array("H")
            tgt_buf = array.array("H")
        return True

    print(f"Building clean flattened BPE cache from {args.train_csv} (max_seq_len={args.max_seq_len}) ...", flush=True)
    with (
        open(args.train_csv, "r", encoding="utf-8", newline="") as fin,
        open(src_bin, "wb") as f_src,
        open(tgt_bin, "wb") as f_tgt,
    ):
        reader = csv.reader(fin)
        header = next(reader)
        assert header == ["ID", "Franco", "Egyptian"], f"Unexpected header: {header}"

        for _, fr_raw, eg_raw in reader:
            total_docs += 1
            fr_flat = flatten_text(fr_raw)
            eg_flat = flatten_text(eg_raw)
            if len(fr_flat) < 25 or len(eg_flat) < 18:
                continue
            if _ARABIC_RE.search(fr_flat):
                continue
            ratio = len(eg_flat) / len(fr_flat)
            if not (args.min_ratio <= ratio <= args.max_ratio):
                continue

            clean_docs += 1
            s_ids = sp.encode_as_ids(fr_flat, add_bos=False, add_eos=True)
            t_ids = sp.encode_as_ids(eg_flat, add_bos=True, add_eos=True)

            # Fast path: whole flattened document fits inside max_seq_len
            if len(s_ids) <= args.max_seq_len and len(t_ids) <= args.max_seq_len:
                if emit_pair(s_ids, t_ids, f_src, f_tgt):
                    whole_docs_kept += 1
            else:
                # Long document: pack consecutive aligned lines into flattened chunks <= pack_target_toks
                fr_lines = [clean_line(x) for x in fr_raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
                eg_lines = [clean_line(x) for x in eg_raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
                fr_lines = [x for x in fr_lines if x]
                eg_lines = [x for x in eg_lines if x]
                if len(fr_lines) != len(eg_lines) or len(fr_lines) < 2:
                    skipped_unaligned_long += 1
                    continue

                cur_fr, cur_eg = [], []
                cur_sl, cur_tl = 1, 2  # reserve eos / bos+eos
                for fl, el in zip(fr_lines, eg_lines):
                    lr = len(el) / max(len(fl), 1)
                    if not (0.45 <= lr <= 1.45):
                        # Flush current clean chunk and break alignment hazard
                        if cur_fr:
                            cs = sp.encode_as_ids(" ".join(cur_fr), add_bos=False, add_eos=True)
                            ct = sp.encode_as_ids(" ".join(cur_eg), add_bos=True, add_eos=True)
                            if emit_pair(cs, ct, f_src, f_tgt):
                                packed_chunks_kept += 1
                            cur_fr, cur_eg, cur_sl, cur_tl = [], [], 1, 2
                        continue

                    l_s = len(sp.encode_as_ids(fl))
                    l_t = len(sp.encode_as_ids(el))
                    if l_s > args.max_seq_len - 4 or l_t > args.max_seq_len - 4:
                        if cur_fr:
                            cs = sp.encode_as_ids(" ".join(cur_fr), add_bos=False, add_eos=True)
                            ct = sp.encode_as_ids(" ".join(cur_eg), add_bos=True, add_eos=True)
                            if emit_pair(cs, ct, f_src, f_tgt):
                                packed_chunks_kept += 1
                            cur_fr, cur_eg, cur_sl, cur_tl = [], [], 1, 2
                        continue

                    if cur_fr and (cur_sl + l_s + 1 > args.pack_target_toks or cur_tl + l_t + 1 > args.pack_target_toks):
                        cs = sp.encode_as_ids(" ".join(cur_fr), add_bos=False, add_eos=True)
                        ct = sp.encode_as_ids(" ".join(cur_eg), add_bos=True, add_eos=True)
                        if emit_pair(cs, ct, f_src, f_tgt):
                            packed_chunks_kept += 1
                        cur_fr, cur_eg, cur_sl, cur_tl = [], [], 1, 2

                    cur_fr.append(fl)
                    cur_eg.append(el)
                    cur_sl += l_s + 1
                    cur_tl += l_t + 1

                if cur_fr:
                    cs = sp.encode_as_ids(" ".join(cur_fr), add_bos=False, add_eos=True)
                    ct = sp.encode_as_ids(" ".join(cur_eg), add_bos=True, add_eos=True)
                    if emit_pair(cs, ct, f_src, f_tgt):
                        packed_chunks_kept += 1

            if total_docs % 50_000 == 0:
                print(
                    f"  processed {total_docs:,} docs -> clean={clean_docs:,} | "
                    f"whole={whole_docs_kept:,}, packed={packed_chunks_kept:,} "
                    f"(total={len(offsets_list):,}, src={src_offset/1e6:.1f}M toks, {time.time() - t0:.1f}s)",
                    flush=True,
                )

        if src_buf:
            src_buf.tofile(f_src)
        if tgt_buf:
            tgt_buf.tofile(f_tgt)

    offsets_arr = np.array(offsets_list, dtype=np.int64)
    # Deterministic shuffle of offsets so train/val split at end of offsets is IID across lengths!
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(offsets_arr))
    offsets_arr = offsets_arr[perm]
    np.save(local_dir / "offsets.npy", offsets_arr)

    kept = len(offsets_arr)
    s_lens = offsets_arr[:, 1]
    t_lens = offsets_arr[:, 3]
    meta = {
        "source_csv": str(args.train_csv),
        "spm_model": "f3_subword/spm_bpe_16k.model",
        "vocab_size": sp.get_piece_size(),
        "max_seq_len": args.max_seq_len,
        "pack_target_toks": args.pack_target_toks,
        "ratio_filter": [args.min_ratio, args.max_ratio],
        "total_input_docs": total_docs,
        "clean_docs": clean_docs,
        "whole_docs_kept": whole_docs_kept,
        "packed_chunks_kept": packed_chunks_kept,
        "skipped_unaligned_long": skipped_unaligned_long,
        "kept_rows": kept,
        "total_src_tokens": int(src_offset),
        "total_tgt_tokens": int(tgt_offset),
        "mean_src_tokens": round(float(s_lens.mean()), 2),
        "p50_src_tokens": int(np.percentile(s_lens, 50)),
        "p90_src_tokens": int(np.percentile(s_lens, 90)),
        "mean_tgt_tokens": round(float(t_lens.mean()), 2),
        "p50_tgt_tokens": int(np.percentile(t_lens, 50)),
        "p90_tgt_tokens": int(np.percentile(t_lens, 90)),
        "src_bin_mb": round(src_bin.stat().st_size / 1e6, 2),
        "tgt_bin_mb": round(tgt_bin.stat().st_size / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (local_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nClean flattened cache built:", json.dumps(meta, indent=2), flush=True)

    t_cp = time.time()
    print(f"Copying flattened cache to Google Drive: {drive_dir} ...", flush=True)
    for fn in ("src_tokens.bin", "tgt_tokens.bin", "offsets.npy", "meta.json"):
        shutil.copyfile(local_dir / fn, drive_dir / fn)
    print(f"Saved flattened cache to Drive in {time.time() - t_cp:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
