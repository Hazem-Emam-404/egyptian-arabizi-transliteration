"""Build Shared Memory-Mapped F3 Subword BPE (16k) Token Cache for Full `train_1024.csv` (4.54M rows).

Pre-tokenizes all 4,544,195 rows ONCE into compact uint16 flat binary files + int64 offsets:
  - src_tokens.bin (~660 MB)
  - tgt_tokens.bin (~440 MB)
  - offsets.npy    (~145 MB, shape (N, 4): [src_start, src_len, tgt_start, tgt_len])
  - meta.json

Every Phase 3 model (BiLSTM+Attn, Deep Transformer, Conformer) memory-maps these files
in < 1 second with < 150 MB RAM, completely avoiding Colab 12 GB RAM OOMs!
"""

import argparse
import array
import csv
import json
import os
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", default="/content/drive/MyDrive/NLP_Project/splits/train_1024.csv")
    p.add_argument("--spm-model", default="/content/drive/MyDrive/NLP_Project/features/f3_subword/spm_bpe_16k.model")
    p.add_argument("--local-out", default="/content/f3_cache")
    p.add_argument("--drive-out", default="/content/drive/MyDrive/NLP_Project/full_train_test/data_cache")
    p.add_argument("--max-seq-len", type=int, default=640)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    local_dir = Path(args.local_out)
    drive_dir = Path(args.drive_out)
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir.mkdir(parents=True, exist_ok=True)

    # Reuse existing Drive cache if already built
    if not args.force and (drive_dir / "meta.json").exists() and (drive_dir / "src_tokens.bin").exists():
        print(f"[CACHE HIT] Found pre-built F3 cache in {drive_dir}. Syncing to {local_dir} ...", flush=True)
        t0 = time.time()
        for fn in ("src_tokens.bin", "tgt_tokens.bin", "offsets.npy", "meta.json"):
            if not (local_dir / fn).exists():
                shutil.copyfile(drive_dir / fn, local_dir / fn)
        print(f"Synced cache locally in {time.time() - t0:.1f}s!", flush=True)
        print((local_dir / "meta.json").read_text(encoding="utf-8"))
        return

    t0 = time.time()
    sp = spm.SentencePieceProcessor()
    sp.load(args.spm_model)
    assert sp.get_piece_size() == 16000
    assert sp.pad_id() == 0 and sp.bos_id() == 1 and sp.eos_id() == 2

    src_bin = local_dir / "src_tokens.bin"
    tgt_bin = local_dir / "tgt_tokens.bin"
    offsets_list = []

    src_offset = 0
    tgt_offset = 0
    total_in = 0
    kept = 0
    skipped = 0

    src_buf = array.array("H")
    tgt_buf = array.array("H")
    FLUSH_EVERY = 200_000

    print(f"Tokenizing {args.train_csv} -> {local_dir} (max_seq_len={args.max_seq_len}) ...", flush=True)
    with (
        open(args.train_csv, "r", encoding="utf-8", newline="") as fin,
        open(src_bin, "wb") as f_src,
        open(tgt_bin, "wb") as f_tgt,
    ):
        reader = csv.reader(fin)
        header = next(reader)
        assert header == ["ID", "Franco", "Egyptian"], f"Unexpected header: {header}"

        for _, fr, eg in reader:
            total_in += 1
            s_ids = sp.encode_as_ids(fr, add_bos=False, add_eos=True)
            t_ids = sp.encode_as_ids(eg, add_bos=True, add_eos=True)
            sl, tl = len(s_ids), len(t_ids)

            if sl > args.max_seq_len or tl > args.max_seq_len or sl < 2 or tl < 3:
                skipped += 1
                continue

            src_buf.extend(s_ids)
            tgt_buf.extend(t_ids)
            offsets_list.append((src_offset, sl, tgt_offset, tl))
            src_offset += sl
            tgt_offset += tl
            kept += 1

            if kept % FLUSH_EVERY == 0:
                src_buf.tofile(f_src)
                tgt_buf.tofile(f_tgt)
                src_buf = array.array("H")
                tgt_buf = array.array("H")
                print(
                    f"  tokenized {total_in:,} rows -> kept {kept:,} "
                    f"(src={src_offset/1e6:.1f}M, tgt={tgt_offset/1e6:.1f}M toks, {time.time() - t0:.1f}s)",
                    flush=True,
                )

        if src_buf:
            src_buf.tofile(f_src)
        if tgt_buf:
            tgt_buf.tofile(f_tgt)

    offsets_arr = np.array(offsets_list, dtype=np.int64)
    np.save(local_dir / "offsets.npy", offsets_arr)

    meta = {
        "source_csv": str(args.train_csv),
        "spm_model": "f3_subword/spm_bpe_16k.model",
        "vocab_size": sp.get_piece_size(),
        "max_seq_len": args.max_seq_len,
        "total_input_rows": total_in,
        "kept_rows": kept,
        "skipped_rows": skipped,
        "total_src_tokens": src_offset,
        "total_tgt_tokens": tgt_offset,
        "mean_src_tokens": round(src_offset / max(kept, 1), 2),
        "mean_tgt_tokens": round(tgt_offset / max(kept, 1), 2),
        "src_bin_mb": round(src_bin.stat().st_size / 1e6, 2),
        "tgt_bin_mb": round(tgt_bin.stat().st_size / 1e6, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (local_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("\nCache built cleanly:", json.dumps(meta, indent=2), flush=True)

    # Persist to Google Drive so every future Colab session / Model 2 / Model 3 reuses it!
    t_cp = time.time()
    print(f"Copying F3 cache to Google Drive: {drive_dir} ...", flush=True)
    for fn in ("src_tokens.bin", "tgt_tokens.bin", "offsets.npy", "meta.json"):
        shutil.copyfile(local_dir / fn, drive_dir / fn)
    print(f"Saved F3 cache to Drive in {time.time() - t_cp:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
