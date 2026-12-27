"""Modular Trainer, inference.py Exporter, and Evaluator for Base Transformer Feature Ablation.

Trains our fixed Pre-LN Transformer (3L/3L, d_model=256, nhead=4, d_ff=1024) on any of the
4 feature representations (f1_word, f2_char, f3_subword, f4_char_ngram) using:
- Compact uint16 in-memory pre-tokenization (fast, <300 MB RAM for 500k pairs)
- Dynamic length-bucketed token-budget batching (~3x speedup on T4 GPU!)
- FP16 AMP + AdamW + linear warmup + cosine LR decay + label smoothing (0.1)
- Automatic best-checkpoint saving to Google Drive (`models/base_transformer_<feature>/`)
- Automatic generation of a standalone, evaluate.py-compliant `inference.py` in each model folder
- Automatic end-to-end evaluation via `evaluation/evaluate.py` on raw `dev_mini.csv` (1,000 full docs)
"""

import argparse
import array
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

_max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(_max_int)
        break
    except OverflowError:
        _max_int //= 10

from features import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    CharTokenizer,
    SubwordTokenizer,
    WordTokenizer,
)
from text_utils import clean_document, reconstruct_document, split_document_to_chunks
from transformer_model import TransformerSeq2Seq


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokenizers(feature_type: str, features_dir: Path):
    """Load (src_tokenizer, tgt_tokenizer) for the specified feature representation."""
    if feature_type == "f1_word":
        d = features_dir / "f1_word"
        return WordTokenizer.load(d / "vocab_src.json"), WordTokenizer.load(d / "vocab_tgt.json")
    if feature_type == "f2_char":
        tok = CharTokenizer.load(features_dir / "f2_char" / "char_vocab.json")
        return tok, tok
    if feature_type == "f3_subword":
        tok = SubwordTokenizer(features_dir / "f3_subword" / "spm_bpe_16k.model")
        return tok, tok
    if feature_type == "f4_char_ngram":
        tok = CharTokenizer.load(features_dir / "f4_char_ngram" / "char_vocab.json")
        return tok, tok
    raise ValueError(f"Unknown feature_type: {feature_type}")


def pretokenize_dataset(
    csv_path: Path,
    src_tok,
    tgt_tok,
    max_seq_len: int = 1050,
    max_rows: int = 0,
) -> Tuple[List[array.array], List[array.array]]:
    """Pre-tokenize pairs into compact uint16 arrays for ultra-fast epoch iteration."""
    t0 = time.time()
    src_list: List[array.array] = []
    tgt_list: List[array.array] = []
    skipped = 0

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header == ["ID", "Franco", "Egyptian"], f"Unexpected header: {header}"
        for i, (_, fr, eg) in enumerate(reader, start=1):
            s_ids = src_tok.encode(fr, add_bos=False, add_eos=True)
            t_ids = tgt_tok.encode(eg, add_bos=True, add_eos=True)
            if len(s_ids) > max_seq_len or len(t_ids) > max_seq_len or len(s_ids) < 2 or len(t_ids) < 3:
                skipped += 1
            else:
                src_list.append(array.array("H", s_ids))
                tgt_list.append(array.array("H", t_ids))
            if max_rows and i >= max_rows:
                break

    print(
        f"Pre-tokenized {len(src_list):,} pairs (skipped {skipped:,} > {max_seq_len}) "
        f"from {csv_path.name} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return src_list, tgt_list


def build_length_bucketed_batches(
    src_list: List[array.array],
    tgt_list: List[array.array],
    max_tokens: int,
    max_batch_size: int,
    seed: int,
) -> List[List[int]]:
    """Sort by noisy length and pack into dynamic token-budget batches to minimize padding."""
    rng = random.Random(seed)
    n = len(src_list)
    # Add small length jitter so batches vary slightly across epochs
    order = sorted(range(n), key=lambda i: max(len(src_list[i]), len(tgt_list[i])) + rng.randint(0, 8))

    batches: List[List[int]] = []
    cur: List[int] = []
    cur_max_len = 0

    for idx in order:
        seq_len = max(len(src_list[idx]), len(tgt_list[idx]))
        new_max = seq_len if seq_len > cur_max_len else cur_max_len
        if cur and (len(cur) >= max_batch_size or (len(cur) + 1) * new_max > max_tokens):
            batches.append(cur)
            cur = [idx]
            cur_max_len = seq_len
        else:
            cur.append(idx)
            cur_max_len = new_max
    if cur:
        batches.append(cur)

    rng.shuffle(batches)
    return batches


def collate_indices(
    indices: List[int], src_list: List[array.array], tgt_list: List[array.array]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate indices into padded (src, tgt_in, tgt_out) LongTensors."""
    B = len(indices)
    max_s = max(len(src_list[i]) for i in indices)
    max_t = max(len(tgt_list[i]) for i in indices)

    src = torch.full((B, max_s), PAD_ID, dtype=torch.long)
    tgt = torch.full((B, max_t), PAD_ID, dtype=torch.long)

    for bi, idx in enumerate(indices):
        s = src_list[idx]
        t = tgt_list[idx]
        src[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[bi, : len(t)] = torch.tensor(t, dtype=torch.long)

    return src, tgt[:, :-1].contiguous(), tgt[:, 1:].contiguous()


@torch.no_grad()
def compute_val_loss(
    model: TransformerSeq2Seq,
    val_src: List[array.array],
    val_tgt: List[array.array],
    criterion: nn.Module,
    device: torch.device,
    max_tokens: int = 12288,
) -> float:
    model.eval()
    batches = build_length_bucketed_batches(val_src, val_tgt, max_tokens=max_tokens, max_batch_size=128, seed=0)
    total_loss = 0.0
    total_toks = 0
    use_amp = device.type == "cuda"

    for b_idx in batches:
        src, tgt_in, tgt_out = collate_indices(b_idx, val_src, val_tgt)
        src = src.to(device, non_blocking=True)
        tgt_in = tgt_in.to(device, non_blocking=True)
        tgt_out = tgt_out.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        non_pad = tgt_out.ne(PAD_ID).sum().item()
        total_loss += loss.item() * non_pad
        total_toks += non_pad

    return total_loss / max(total_toks, 1)


def export_inference_py(
    model_dir: Path,
    feature_type: str,
    model_name: str,
    features_dir: Path,
    src_dir: Path,
    max_chunk_chars: int = 900,
    decode_batch_size: int = 64,
):
    """Create a self-contained model bundle with evaluate.py-compliant inference.py."""
    # Copy lightweight runtime dependencies (text_utils.py, features.py, transformer_model.py, feature artifacts)
    for fname in ("text_utils.py", "features.py", "transformer_model.py"):
        shutil.copyfile(src_dir / fname, model_dir / fname)

    feat_dst = model_dir / "feature_artifacts"
    feat_dst.mkdir(parents=True, exist_ok=True)
    feat_src = features_dir / feature_type
    for item in feat_src.iterdir():
        if item.is_file():
            shutil.copyfile(item, feat_dst / item.name)

    inference_code = f'''"""Standalone inference.py for {model_name} ({feature_type}).

Compatible with evaluation/evaluate.py:
  - load_model()
  - predict(text: str) -> str
  - predict_batch(texts: list[str]) -> list[str]
  - get_model_info() -> dict
"""

import sys
from pathlib import Path
from typing import List

import torch

_DIR = Path(__file__).resolve().parent
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))

from features import CharTokenizer, SubwordTokenizer, WordTokenizer
from text_utils import reconstruct_document, split_document_to_chunks
from transformer_model import TransformerSeq2Seq

FEATURE_TYPE = {feature_type!r}
MODEL_NAME = {model_name!r}
MAX_CHUNK_CHARS = {max_chunk_chars}
DECODE_BATCH_SIZE = {decode_batch_size}

_MODEL = None
_SRC_TOK = None
_TGT_TOK = None
_DEVICE = None


def get_model_info() -> dict:
    return {{
        "member": "Team-Base",
        "model_name": MODEL_NAME,
        "feature_representation": FEATURE_TYPE,
        "checkpoint": "best_model.pt",
    }}


def _load_toks(art_dir: Path):
    if FEATURE_TYPE == "f1_word":
        return WordTokenizer.load(art_dir / "vocab_src.json"), WordTokenizer.load(art_dir / "vocab_tgt.json")
    if FEATURE_TYPE in ("f2_char", "f4_char_ngram"):
        tok = CharTokenizer.load(art_dir / "char_vocab.json")
        return tok, tok
    if FEATURE_TYPE == "f3_subword":
        tok = SubwordTokenizer(art_dir / "spm_bpe_16k.model")
        return tok, tok
    raise ValueError(f"Unsupported FEATURE_TYPE: {{FEATURE_TYPE}}")


def load_model() -> None:
    global _MODEL, _SRC_TOK, _TGT_TOK, _DEVICE
    if _MODEL is not None:
        return

    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _SRC_TOK, _TGT_TOK = _load_toks(_DIR / "feature_artifacts")

    ckpt = torch.load(_DIR / "best_model.pt", map_location=_DEVICE, weights_only=False)
    cfg = ckpt["model_config"]
    model = TransformerSeq2Seq(**cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(_DEVICE)
    model.eval()
    _MODEL = model


@torch.no_grad()
def _decode_chunks(chunks: List[str]) -> List[str]:
    if not chunks:
        return []
    load_model()

    # Sort chunks by token length for minimal padding during batched greedy decode
    encoded = [_SRC_TOK.encode(c, add_bos=False, add_eos=True) for c in chunks]
    order = sorted(range(len(chunks)), key=lambda i: len(encoded[i]))
    decoded_out = [""] * len(chunks)
    use_amp = _DEVICE.type == "cuda"

    for start in range(0, len(order), DECODE_BATCH_SIZE):
        batch_idxs = order[start : start + DECODE_BATCH_SIZE]
        max_s = max(len(encoded[i]) for i in batch_idxs)
        src = torch.zeros((len(batch_idxs), max_s), dtype=torch.long, device=_DEVICE)
        for bi, orig_i in enumerate(batch_idxs):
            seq = encoded[orig_i]
            src[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=_DEVICE)

        # Dynamic max output length based on source chunk length (+ generous expansion margin)
        max_new = min(int(max_s * 1.45) + 16, _MODEL.config["max_len"] - 4)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_id_seqs = _MODEL.greedy_decode(src, max_new_tokens=max_new)

        for orig_i, pred_ids in zip(batch_idxs, pred_id_seqs):
            decoded_out[orig_i] = _TGT_TOK.decode(pred_ids, skip_special=True)

    return decoded_out


def predict_batch(texts: List[str]) -> List[str]:
    load_model()
    all_chunks: List[str] = []
    layouts = []
    chunk_counts = []

    for text in texts:
        if not text or not text.strip():
            layouts.append([])
            chunk_counts.append(0)
            continue
        chunks, layout = split_document_to_chunks(text, max_chars=MAX_CHUNK_CHARS)
        all_chunks.extend(chunks)
        layouts.append(layout)
        chunk_counts.append(len(chunks))

    pred_chunks = _decode_chunks(all_chunks)

    results: List[str] = []
    offset = 0
    for layout, cnt in zip(layouts, chunk_counts):
        if cnt == 0:
            results.append("")
        else:
            results.append(reconstruct_document(pred_chunks[offset : offset + cnt], layout))
            offset += cnt
    return results


def predict(text: str) -> str:
    if not text or not text.strip():
        return ""
    return predict_batch([text])[0]


if __name__ == "__main__":
    load_model()
    tests = [
        "  ana 3ayz aroo7 el gam3a  ",
        "enta 3amel eh?",
        "ana mesh fahm el mawdoo3\\r\\n\\r\\nmomken tesa3edny?",
        "",
    ]
    single = [predict(t) for t in tests]
    batched = predict_batch(tests)
    assert len(batched) == len(tests)
    assert all(isinstance(x, str) for x in single + batched)
    for t, p in zip(tests, batched):
        print(f"IN : {{t!r}}")
        print(f"OUT: {{p!r}}\\n")
    print("inference.py self-test PASSED!")
'''
    (model_dir / "inference.py").write_text(inference_code, encoding="utf-8")


def train_and_evaluate(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    exp_name = f"base_transformer_{args.feature}"
    local_model_dir = Path("/content/models") / exp_name
    drive_model_dir = Path(args.drive_models_dir) / exp_name
    local_model_dir.mkdir(parents=True, exist_ok=True)
    drive_model_dir.mkdir(parents=True, exist_ok=True)

    drive_eval_json = drive_model_dir / "eval_dev_mini.json"
    if drive_eval_json.exists() and not args.force:
        print(f"[SKIP] {exp_name} already completed at {drive_eval_json}. Use --force to rerun.")
        return json.loads(drive_eval_json.read_text(encoding="utf-8"))

    print("=" * 76)
    print(f"EXPERIMENT: {exp_name} | device={device} | epochs={args.epochs} | d_model={args.d_model}")
    print("=" * 76)

    features_dir = Path(args.features_dir)
    src_tok, tgt_tok = load_tokenizers(args.feature, features_dir)

    # Pre-tokenize train_ablation_500k.csv; hold out last 2,500 lines for fast internal val loss
    all_src, all_tgt = pretokenize_dataset(
        Path(args.train_csv), src_tok, tgt_tok, max_seq_len=args.max_seq_len, max_rows=args.max_rows
    )
    n_val = min(2500, max(200, int(len(all_src) * 0.005)))
    train_src, val_src = all_src[:-n_val], all_src[-n_val:]
    train_tgt, val_tgt = all_tgt[:-n_val], all_tgt[-n_val:]
    print(f"Internal split: train={len(train_src):,} pairs | val_loss={len(val_src):,} pairs", flush=True)

    model = TransformerSeq2Seq(
        feature_type=args.feature,
        src_vocab_size=src_tok.vocab_size,
        tgt_vocab_size=tgt_tok.vocab_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        max_len=max(1536, args.max_seq_len + 64),
        tie_embeddings=(args.feature != "f1_word"),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,} (src_vocab={src_tok.vocab_size:,}, tgt_vocab={tgt_tok.vocab_size:,})", flush=True)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)

    # Estimate total optimizer steps for cosine schedule with linear warmup
    sample_batches = build_length_bucketed_batches(
        train_src, train_tgt, max_tokens=args.max_tokens, max_batch_size=args.max_batch_size, seed=args.seed
    )
    steps_per_epoch = math.ceil(len(sample_batches) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(200, int(0.06 * total_steps))
    print(f"Batches/epoch={len(sample_batches):,} | grad_accum={args.grad_accum} | total_steps={total_steps:,} | warmup={warmup_steps:,}", flush=True)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_val_loss = float("inf")
    global_step = 0
    start_epoch = 1
    prev_train_sec = 0.0

    # Auto-resume from Drive checkpoint if a previous run was interrupted mid-training
    drive_resume_ckpt = drive_model_dir / "last_checkpoint.pt"
    drive_best_ckpt = drive_model_dir / "best_model.pt"
    if not args.force and drive_resume_ckpt.exists():
        print(f"[RESUME] Loading checkpoint from {drive_resume_ckpt} ...", flush=True)
        rckpt = torch.load(drive_resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(rckpt["model_state_dict"])
        optimizer.load_state_dict(rckpt["optimizer_state_dict"])
        scheduler.load_state_dict(rckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in rckpt:
            scaler.load_state_dict(rckpt["scaler_state_dict"])
        start_epoch = rckpt["epoch"] + 1
        best_val_loss = rckpt.get("best_val_loss", float("inf"))
        history = rckpt.get("history", [])
        global_step = rckpt.get("global_step", 0)
        prev_train_sec = rckpt.get("elapsed_train_sec", 0.0)
        if drive_best_ckpt.exists():
            shutil.copyfile(drive_best_ckpt, local_model_dir / "best_model.pt")
        print(f"[RESUME] Resuming from epoch {start_epoch}/{args.epochs} (best_val_loss={best_val_loss:.4f})", flush=True)
    elif not args.force and drive_best_ckpt.exists():
        # Warm-start from previously saved best_model.pt (e.g. Epoch 1 backup)
        print(f"[RESUME] Found previous best_model.pt at {drive_best_ckpt}, loading weights ...", flush=True)
        bckpt = torch.load(drive_best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(bckpt["model_state_dict"])
        best_val_loss = bckpt.get("best_val_loss", float("inf"))
        prev_ep = bckpt.get("epoch", 0)
        start_epoch = prev_ep + 1
        shutil.copyfile(drive_best_ckpt, local_model_dir / "best_model.pt")
        # Advance scheduler to match completed epochs
        for _ in range(prev_ep * steps_per_epoch):
            scheduler.step()
            global_step += 1
        print(f"[RESUME] Continuing from epoch {start_epoch}/{args.epochs} (prev best_val_loss={best_val_loss:.4f})", flush=True)

    t_train_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.time()
        batches = (
            sample_batches
            if epoch == 1
            else build_length_bucketed_batches(
                train_src, train_tgt, max_tokens=args.max_tokens, max_batch_size=args.max_batch_size, seed=args.seed + epoch
            )
        )

        running_loss = 0.0
        running_toks = 0
        optimizer.zero_grad(set_to_none=True)

        for bi, b_idx in enumerate(batches, start=1):
            src, tgt_in, tgt_out = collate_indices(b_idx, train_src, train_tgt)
            src = src.to(device, non_blocking=True)
            tgt_in = tgt_in.to(device, non_blocking=True)
            tgt_out = tgt_out.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(src, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()

            non_pad = tgt_out.ne(PAD_ID).sum().item()
            running_loss += loss.item() * non_pad
            running_toks += non_pad

            if bi % args.grad_accum == 0 or bi == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if bi % max(1, len(batches) // 5) == 0:
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"  [Ep {epoch}/{args.epochs} | {bi:,}/{len(batches):,}] "
                    f"train_loss={running_loss/max(running_toks,1):.4f} | lr={cur_lr:.2e} | elapsed={time.time()-t_ep:.0f}s",
                    flush=True,
                )

        train_loss = running_loss / max(running_toks, 1)
        val_loss = compute_val_loss(model, val_src, val_tgt, criterion, device, max_tokens=args.max_tokens)
        ep_sec = time.time() - t_ep

        ep_rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "epoch_sec": round(ep_sec, 1),
            "lr_end": round(scheduler.get_last_lr()[0], 7),
        }
        history.append(ep_rec)
        print(
            f"--> Epoch {epoch}/{args.epochs} done in {ep_sec:.1f}s | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_payload = {
                "model_config": model.config,
                "model_state_dict": model.state_dict(),
                "best_val_loss": best_val_loss,
                "epoch": epoch,
                "total_params": total_params,
            }
            torch.save(ckpt_payload, local_model_dir / "best_model.pt")
            # Immediately back up best checkpoint to Drive so no completed epoch is ever lost
            shutil.copyfile(local_model_dir / "best_model.pt", drive_model_dir / "best_model.pt")

        # Save full resumable checkpoint after every epoch to Drive
        resume_payload = {
            "epoch": epoch,
            "model_config": model.config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "history": history,
            "global_step": global_step,
            "elapsed_train_sec": round(prev_train_sec + (time.time() - t_train_start), 1),
        }
        torch.save(resume_payload, local_model_dir / "last_checkpoint.pt")
        shutil.copyfile(local_model_dir / "last_checkpoint.pt", drive_model_dir / "last_checkpoint.pt")

    total_train_sec = prev_train_sec + (time.time() - t_train_start)

    # Save training history
    train_meta = {
        "exp_name": exp_name,
        "feature_type": args.feature,
        "total_params": total_params,
        "train_pairs": len(train_src),
        "epochs": args.epochs,
        "total_train_sec": round(total_train_sec, 1),
        "best_val_loss": round(best_val_loss, 5),
        "model_config": model.config,
        "history": history,
    }
    (local_model_dir / "train_history.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")

    # Export standalone evaluate.py-compliant inference.py
    decode_bs = 64 if args.feature in ("f2_char", "f4_char_ngram") else 128
    export_inference_py(
        model_dir=local_model_dir,
        feature_type=args.feature,
        model_name=exp_name,
        features_dir=features_dir,
        src_dir=Path(args.src_dir),
        max_chunk_chars=900,
        decode_batch_size=decode_bs,
    )

    # Run inference.py self-test
    print(f"\nRunning {exp_name}/inference.py self-test ...", flush=True)
    subprocess.check_call([sys.executable, str(local_model_dir / "inference.py")])

    # Free GPU memory from training model before running evaluate.py subprocess
    del model, optimizer, scaler, all_src, all_tgt, train_src, train_tgt, val_src, val_tgt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Run official standardized evaluation on raw dev_mini.csv via evaluation/evaluate.py!
    local_eval_json = local_model_dir / "eval_dev_mini.json"
    local_preds_csv = local_model_dir / "preds_dev_mini.csv"
    print(f"\nRunning official evaluate.py on {args.dev_csv} ...", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            str(Path(args.evaluate_py)),
            "--test-csv",
            str(args.dev_csv),
            "--inference",
            str(local_model_dir / "inference.py"),
            "--batch-size",
            "64",
            "--output",
            str(local_eval_json),
            "--save-predictions",
            str(local_preds_csv),
        ]
    )

    # Attach training stats into eval JSON and sync entire model folder to Google Drive!
    eval_data = json.loads(local_eval_json.read_text(encoding="utf-8"))
    eval_data["training"] = train_meta
    local_eval_json.write_text(json.dumps(eval_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSaving model bundle & evaluation results to Google Drive: {drive_model_dir} ...", flush=True)
    shutil.copytree(local_model_dir, drive_model_dir, dirs_exist_ok=True)
    print(f"[DONE] {exp_name} saved to {drive_model_dir}!", flush=True)
    return eval_data


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature", required=True, choices=["f1_word", "f2_char", "f3_subword", "f4_char_ngram"])
    p.add_argument("--train-csv", default="/content/splits/train_ablation_500k.csv")
    p.add_argument("--dev-csv", default="/content/splits/dev_mini.csv")
    p.add_argument("--features-dir", default="/content/drive/MyDrive/NLP_Project/features")
    p.add_argument("--src-dir", default="/content/drive/MyDrive/NLP_Project/src")
    p.add_argument("--evaluate-py", default="/content/evaluate.py")
    p.add_argument("--drive-models-dir", default="/content/drive/MyDrive/NLP_Project/models")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--enc-layers", type=int, default=3)
    p.add_argument("--dec-layers", type=int, default=3)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--max-tokens", type=int, default=12288)
    p.add_argument("--max-batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-seq-len", type=int, default=1050)
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train_and_evaluate(parse_args())
