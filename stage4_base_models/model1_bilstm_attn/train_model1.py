"""Train, Save, Export `inference.py`, and Officially Evaluate Model 1 (BiLSTM + Luong Attention).

Trains on the full 4.54M-row `train_1024.csv` memory-mapped F3 Subword BPE (16k) cache,
saves best & resumable checkpoints to Google Drive (`full_train_test/model1_bilstm_attn/`),
exports a standalone evaluate.py-compliant `inference.py`, and evaluates on full `dev.csv`
(10,860 raw documents) using `full_train_test/evaluate.py`.
"""

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

from bilstm_model import BOS_ID, EOS_ID, PAD_ID, BiLSTMSeq2SeqAttn


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MemmapTokenDataset:
    """Zero-copy memory-mapped reader over 4.54M pre-tokenized F3 BPE pairs (<150 MB RAM)."""

    def __init__(self, cache_dir: Path, start_idx: int, end_idx: int):
        cache_dir = Path(cache_dir)
        self.src_mm = np.memmap(cache_dir / "src_tokens.bin", dtype=np.uint16, mode="r")
        self.tgt_mm = np.memmap(cache_dir / "tgt_tokens.bin", dtype=np.uint16, mode="r")
        all_offsets = np.load(cache_dir / "offsets.npy", mmap_mode="r")
        self.offsets = np.array(all_offsets[start_idx:end_idx], dtype=np.int64)
        self.n = len(self.offsets)
        # Max(src_len, tgt_len) per row for fast NumPy length bucketing
        self.max_lens = np.maximum(self.offsets[:, 1], self.offsets[:, 3]).astype(np.int32)

    def build_epoch_batches(
        self, max_tokens: int, max_batch_size: int, seed: int
    ) -> List[np.ndarray]:
        rng = np.random.default_rng(seed)
        noisy_lens = self.max_lens + rng.integers(0, 8, size=self.n, dtype=np.int32)
        order = np.argsort(noisy_lens, kind="mergesort")
        sorted_lens = self.max_lens[order]

        # Fast C-like batch slicing in Python (iterates over ~4.5M ints in ~1.2s)
        batches: List[np.ndarray] = []
        i = 0
        n = self.n
        lens_list = sorted_lens.tolist()
        while i < n:
            cur_max = lens_list[i]
            j = i + 1
            limit = min(n, i + max_batch_size)
            while j < limit:
                nl = lens_list[j]
                nm = nl if nl > cur_max else cur_max
                if (j - i + 1) * nm > max_tokens:
                    break
                cur_max = nm
                j += 1
            batches.append(order[i:j])
            i = j

        perm = rng.permutation(len(batches))
        return [batches[k] for k in perm]

    def collate(self, idxs: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(idxs)
        sub = self.offsets[idxs]  # (B, 4)
        max_s = int(sub[:, 1].max())
        max_t = int(sub[:, 3].max())

        src = np.zeros((B, max_s), dtype=np.int64)
        tgt = np.zeros((B, max_t), dtype=np.int64)
        for bi in range(B):
            ss, sl, ts, tl = sub[bi]
            src[bi, :sl] = self.src_mm[ss : ss + sl]
            tgt[bi, :tl] = self.tgt_mm[ts : ts + tl]

        src_t = torch.from_numpy(src)
        tgt_t = torch.from_numpy(tgt)
        return src_t, tgt_t[:, :-1].contiguous(), tgt_t[:, 1:].contiguous()


@torch.no_grad()
def compute_val_loss(model, val_ds: MemmapTokenDataset, criterion, device, max_tokens=16384) -> float:
    model.eval()
    batches = val_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=128, seed=0)
    tot_loss = 0.0
    tot_toks = 0
    use_amp = device.type == "cuda"
    for idxs in batches:
        src, tgt_in, tgt_out = val_ds.collate(idxs)
        src = src.to(device, non_blocking=True)
        tgt_in = tgt_in.to(device, non_blocking=True)
        tgt_out = tgt_out.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        npad = tgt_out.ne(PAD_ID).sum().item()
        tot_loss += loss.item() * npad
        tot_toks += npad
    return tot_loss / max(tot_toks, 1)


def build_inference_py_code() -> str:
    return '''"""Standalone inference.py for Model 1 (BiLSTM Seq2Seq + Luong Attention, F3 BPE 16k).

Compatible with full_train_test/evaluate.py and evaluation/evaluate.py:
  - load_model() -> None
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

from bilstm_model import BiLSTMSeq2SeqAttn
from features import SubwordTokenizer
from text_utils import reconstruct_document, split_document_to_chunks

MAX_CHUNK_CHARS = 900
DECODE_BATCH_SIZE = 128

_MODEL = None
_TOK = None
_DEVICE = None


def get_model_info() -> dict:
    return {
        "model_name": "model1_bilstm_attn",
        "architecture": "2L BiLSTM Enc + 2L LSTM Dec + Luong Attention (E=256, H=512)",
        "feature_representation": "F3: Subword BPE (16k + byte_fallback)",
        "train_data": "train_1024.csv (4.54M pairs)",
        "checkpoint": "best_model.pt",
    }


def load_model() -> None:
    global _MODEL, _TOK, _DEVICE
    if _MODEL is not None:
        return
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _TOK = SubwordTokenizer(_DIR / "feature_artifacts" / "spm_bpe_16k.model")
    ckpt = torch.load(_DIR / "best_model.pt", map_location=_DEVICE, weights_only=False)
    model = BiLSTMSeq2SeqAttn(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(_DEVICE)
    model.eval()
    _MODEL = model


@torch.no_grad()
def _decode_chunks(chunks: List[str]) -> List[str]:
    if not chunks:
        return []
    load_model()
    encoded = [_TOK.encode(c, add_bos=False, add_eos=True) for c in chunks]
    order = sorted(range(len(chunks)), key=lambda i: len(encoded[i]))
    decoded_out = [""] * len(chunks)
    use_amp = _DEVICE.type == "cuda"

    for start in range(0, len(order), DECODE_BATCH_SIZE):
        b_idxs = order[start : start + DECODE_BATCH_SIZE]
        max_s = max(len(encoded[i]) for i in b_idxs)
        src = torch.zeros((len(b_idxs), max_s), dtype=torch.long, device=_DEVICE)
        for bi, orig_i in enumerate(b_idxs):
            seq = encoded[orig_i]
            src[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=_DEVICE)

        max_new = min(int(max_s * 1.45) + 16, 768)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred_seqs = _MODEL.greedy_decode(src, max_new_tokens=max_new)

        for orig_i, p_ids in zip(b_idxs, pred_seqs):
            decoded_out[orig_i] = _TOK.decode(p_ids, skip_special=True)

    return decoded_out


def predict_batch(texts: List[str]) -> List[str]:
    load_model()
    all_chunks: List[str] = []
    layouts = []
    counts = []

    for text in texts:
        if not text or not text.strip():
            layouts.append([])
            counts.append(0)
            continue
        chunks, layout = split_document_to_chunks(text, max_chars=MAX_CHUNK_CHARS)
        all_chunks.extend(chunks)
        layouts.append(layout)
        counts.append(len(chunks))

    pred_chunks = _decode_chunks(all_chunks)
    results: List[str] = []
    offset = 0
    for layout, cnt in zip(layouts, counts):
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
    out = predict_batch(tests)
    assert len(out) == len(tests) and all(isinstance(x, str) for x in out)
    for t, p in zip(tests, out):
        print(f"IN : {t!r}\\nOUT: {p!r}\\n")
    print("model1_bilstm_attn/inference.py self-test PASSED!")
'''


def _safe_copy(src: Path, dst: Path):
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)


def export_bundle(local_dir: Path, src_dir: Path, features_dir: Path, bilstm_py: Path):
    _safe_copy(src_dir / "features.py", local_dir / "features.py")
    _safe_copy(src_dir / "text_utils.py", local_dir / "text_utils.py")
    _safe_copy(bilstm_py, local_dir / "bilstm_model.py")

    feat_dst = local_dir / "feature_artifacts"
    feat_dst.mkdir(parents=True, exist_ok=True)
    for item in (features_dir / "f3_subword").iterdir():
        if item.is_file():
            _safe_copy(item, feat_dst / item.name)

    (local_dir / "inference.py").write_text(build_inference_py_code(), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default="/content/f3_cache")
    p.add_argument("--dev-csv", default="/content/splits/dev.csv")
    p.add_argument("--src-dir", default="/content/drive/MyDrive/NLP_Project/src")
    p.add_argument("--features-dir", default="/content/drive/MyDrive/NLP_Project/features")
    p.add_argument("--evaluate-py", default="/content/full_train_test/evaluate.py")
    p.add_argument("--drive-model-dir", default="/content/drive/MyDrive/NLP_Project/full_train_test/model1_bilstm_attn")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--emb-dim", type=int, default=256)
    p.add_argument("--hidden-size", type=int, default=512)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--max-batch-size", type=int, default=192)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    local_dir = Path("/content/full_train_test/model1_bilstm_attn")
    drive_dir = Path(args.drive_model_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir.mkdir(parents=True, exist_ok=True)

    drive_eval_json = drive_dir / "eval_dev_full.json"
    if drive_eval_json.exists() and not args.force:
        print(f"[SKIP] Model 1 already trained & evaluated at {drive_eval_json}.", flush=True)
        return

    meta = json.loads((Path(args.cache_dir) / "meta.json").read_text(encoding="utf-8"))
    n_total = meta["kept_rows"]
    n_val = 5000
    n_train = n_total - n_val

    print("=" * 78)
    print(f"MODEL 1: BiLSTM Seq2Seq + Luong Attention | device={device} | epochs={args.epochs}")
    print(f"Data: train={n_train:,} pairs | internal_val={n_val:,} pairs | F3 BPE 16k")
    print("=" * 78, flush=True)

    train_ds = MemmapTokenDataset(Path(args.cache_dir), 0, n_train)
    val_ds = MemmapTokenDataset(Path(args.cache_dir), n_train, n_total)

    model = BiLSTMSeq2SeqAttn(
        vocab_size=meta["vocab_size"],
        emb_dim=args.emb_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        tie_embeddings=True,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model 1 parameters: {total_params:,}", flush=True)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)

    ep1_batches = train_ds.build_epoch_batches(args.max_tokens, args.max_batch_size, args.seed)
    steps_per_epoch = math.ceil(len(ep1_batches) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(500, int(0.04 * total_steps))
    print(f"Batches/epoch={len(ep1_batches):,} | grad_accum={args.grad_accum} | total_steps={total_steps:,} | warmup={warmup_steps:,}", flush=True)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    best_val_loss = float("inf")
    start_epoch = 1
    prev_train_sec = 0.0
    global_step = 0

    # Auto-resume from Drive if interrupted mid-epoch/mid-training
    drive_resume = drive_dir / "last_checkpoint.pt"
    if not args.force and drive_resume.exists():
        print(f"[RESUME] Loading {drive_resume} ...", flush=True)
        r = torch.load(drive_resume, map_location=device, weights_only=False)
        model.load_state_dict(r["model_state_dict"])
        optimizer.load_state_dict(r["optimizer_state_dict"])
        scheduler.load_state_dict(r["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in r:
            scaler.load_state_dict(r["scaler_state_dict"])
        start_epoch = r["epoch"] + 1
        best_val_loss = r.get("best_val_loss", float("inf"))
        history = r.get("history", [])
        prev_train_sec = r.get("elapsed_train_sec", 0.0)
        global_step = r.get("global_step", 0)
        if (drive_dir / "best_model.pt").exists():
            shutil.copyfile(drive_dir / "best_model.pt", local_dir / "best_model.pt")
        print(f"[RESUME] Continuing from epoch {start_epoch}/{args.epochs} (best_val_loss={best_val_loss:.4f})", flush=True)

    t_train_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.time()
        batches = ep1_batches if epoch == 1 else train_ds.build_epoch_batches(args.max_tokens, args.max_batch_size, args.seed + epoch)
        running_loss = 0.0
        running_toks = 0
        optimizer.zero_grad(set_to_none=True)
        log_interval = max(1, len(batches) // 10)

        for bi, idxs in enumerate(batches, start=1):
            src, tgt_in, tgt_out = train_ds.collate(idxs)
            src = src.to(device, non_blocking=True)
            tgt_in = tgt_in.to(device, non_blocking=True)
            tgt_out = tgt_out.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(src, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                scaled = loss / args.grad_accum

            scaler.scale(scaled).backward()
            npad = tgt_out.ne(PAD_ID).sum().item()
            running_loss += loss.item() * npad
            running_toks += npad

            if bi % args.grad_accum == 0 or bi == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if bi % log_interval == 0:
                print(
                    f"  [Ep {epoch}/{args.epochs} | {bi:,}/{len(batches):,}] "
                    f"train_loss={running_loss/max(running_toks,1):.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t_ep:.0f}s",
                    flush=True,
                )

        train_loss = running_loss / max(running_toks, 1)
        val_loss = compute_val_loss(model, val_ds, criterion, device, max_tokens=args.max_tokens)
        ep_sec = time.time() - t_ep
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5), "epoch_sec": round(ep_sec, 1)})
        print(f"--> Epoch {epoch}/{args.epochs} done in {ep_sec:.1f}s | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {"model_config": model.config, "model_state_dict": model.state_dict(), "best_val_loss": best_val_loss, "epoch": epoch, "total_params": total_params},
                local_dir / "best_model.pt",
            )
            shutil.copyfile(local_dir / "best_model.pt", drive_dir / "best_model.pt")

        torch.save(
            {
                "epoch": epoch, "model_config": model.config, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(), "best_val_loss": best_val_loss,
                "history": history, "global_step": global_step,
                "elapsed_train_sec": round(prev_train_sec + (time.time() - t_train_start), 1),
            },
            local_dir / "last_checkpoint.pt",
        )
        shutil.copyfile(local_dir / "last_checkpoint.pt", drive_dir / "last_checkpoint.pt")

    total_train_sec = prev_train_sec + (time.time() - t_train_start)
    train_meta = {
        "model_name": "model1_bilstm_attn",
        "architecture": "2L BiLSTM Enc + 2L LSTM Dec + Luong Attention",
        "feature_representation": "F3: Subword BPE (16k + byte_fallback)",
        "total_params": total_params,
        "train_pairs": n_train,
        "epochs": args.epochs,
        "total_train_sec": round(total_train_sec, 1),
        "best_val_loss": round(best_val_loss, 5),
        "model_config": model.config,
        "history": history,
    }
    (local_dir / "train_history.json").write_text(json.dumps(train_meta, indent=2), encoding="utf-8")

    # Export standalone inference.py + run self-test
    bilstm_py = Path(__file__).resolve().parent / "bilstm_model.py"
    export_bundle(local_dir, Path(args.src_dir), Path(args.features_dir), bilstm_py)
    print("\nRunning model1_bilstm_attn/inference.py self-test ...", flush=True)
    subprocess.check_call([sys.executable, str(local_dir / "inference.py")])

    del model, optimizer, scaler, train_ds, val_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Official evaluation on FULL dev.csv (10,860 raw documents) using full_train_test/evaluate.py!
    local_eval_json = local_dir / "eval_dev_full.json"
    local_preds_csv = local_dir / "preds_dev_full.csv"
    print(f"\nRunning full_train_test/evaluate.py on FULL {args.dev_csv} (10,860 raw docs) ...", flush=True)
    subprocess.check_call(
        [
            sys.executable,
            str(Path(args.evaluate_py)),
            "--inference", str(local_dir / "inference.py"),
            "--test-csv", str(args.dev_csv),
            "--batch-size", "64",
            "--output", str(local_eval_json),
            "--save-predictions", str(local_preds_csv),
        ]
    )

    eval_data = json.loads(local_eval_json.read_text(encoding="utf-8"))
    eval_data["training"] = train_meta
    local_eval_json.write_text(json.dumps(eval_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSyncing Model 1 bundle & full dev.csv results to Drive: {drive_dir} ...", flush=True)
    shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True)
    print(f"[DONE] Model 1 (BiLSTM + Luong Attention) completed & saved to Drive!", flush=True)


if __name__ == "__main__":
    main()
