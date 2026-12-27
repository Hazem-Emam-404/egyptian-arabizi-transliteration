"""Train, Save, Export `inference.py` (Beam Search beam=4), and Evaluate Model 3 (Conformer Seq2Seq).

Trains a 6L Macaron Conformer Encoder + 6L Transformer Decoder (d=512, 8h, conv_kernel=7)
on the shared 4.54M F3 Subword BPE memory-mapped cache with BF16 AMP, auto-resumes per epoch
from Google Drive, exports standalone `inference.py` (beam=4), and evaluates on FULL `dev.csv`
(10,860 raw documents) via `full_train_test/evaluate.py`.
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

from conformer_model import BOS_ID, EOS_ID, PAD_ID, ConformerSeq2Seq


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MemmapTokenDataset:
    def __init__(self, cache_dir: Path, start_idx: int, end_idx: int):
        cache_dir = Path(cache_dir)
        self.src_mm = np.memmap(cache_dir / "src_tokens.bin", dtype=np.uint16, mode="r")
        self.tgt_mm = np.memmap(cache_dir / "tgt_tokens.bin", dtype=np.uint16, mode="r")
        all_offsets = np.load(cache_dir / "offsets.npy", mmap_mode="r")
        self.offsets = np.array(all_offsets[start_idx:end_idx], dtype=np.int64)
        self.n = len(self.offsets)
        self.max_lens = np.maximum(self.offsets[:, 1], self.offsets[:, 3]).astype(np.int32)

    def build_epoch_batches(self, max_tokens: int, max_batch_size: int, seed: int) -> List[np.ndarray]:
        rng = np.random.default_rng(seed)
        noisy_lens = self.max_lens + rng.integers(0, 8, size=self.n, dtype=np.int32)
        order = np.argsort(noisy_lens, kind="mergesort")
        lens_list = self.max_lens[order].tolist()

        batches: List[np.ndarray] = []
        i, n = 0, self.n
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
        sub = self.offsets[idxs]
        max_s = int(sub[:, 1].max())
        max_t = int(sub[:, 3].max())
        src = np.zeros((B, max_s), dtype=np.int64)
        tgt = np.zeros((B, max_t), dtype=np.int64)
        for bi in range(B):
            ss, sl, ts, tl = sub[bi]
            src[bi, :sl] = self.src_mm[ss : ss + sl]
            tgt[bi, :tl] = self.tgt_mm[ts : ts + tl]
        src_t, tgt_t = torch.from_numpy(src), torch.from_numpy(tgt)
        return src_t, tgt_t[:, :-1].contiguous(), tgt_t[:, 1:].contiguous()


@torch.no_grad()
def compute_val_loss(model, val_ds: MemmapTokenDataset, criterion, device, amp_dtype, max_tokens=16384) -> float:
    model.eval()
    batches = val_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=128, seed=0)
    tot_loss, tot_toks = 0.0, 0
    for idxs in batches:
        src, tgt_in, tgt_out = val_ds.collate(idxs)
        src, tgt_in, tgt_out = src.to(device, non_blocking=True), tgt_in.to(device, non_blocking=True), tgt_out.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        npad = tgt_out.ne(PAD_ID).sum().item()
        tot_loss += loss.item() * npad
        tot_toks += npad
    return tot_loss / max(tot_toks, 1)


def _safe_copy(src: Path, dst: Path):
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)


def export_bundle(local_dir: Path, src_dir: Path, features_dir: Path, here: Path, m2_model_py: Path):
    _safe_copy(src_dir / "features.py", local_dir / "features.py")
    _safe_copy(src_dir / "text_utils.py", local_dir / "text_utils.py")
    _safe_copy(m2_model_py, local_dir / "transformer_large_model.py")
    _safe_copy(here / "conformer_model.py", local_dir / "conformer_model.py")
    _safe_copy(here / "inference.py", local_dir / "inference.py")

    feat_dst = local_dir / "feature_artifacts"
    feat_dst.mkdir(parents=True, exist_ok=True)
    for item in (features_dir / "f3_subword").iterdir():
        if item.is_file():
            _safe_copy(item, feat_dst / item.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", default="/content/f3_cache")
    p.add_argument("--dev-csv", default="/content/splits/dev.csv")
    p.add_argument("--src-dir", default="/content/drive/MyDrive/NLP_Project/src")
    p.add_argument("--features-dir", default="/content/drive/MyDrive/NLP_Project/features")
    p.add_argument("--evaluate-py", default="/content/full_train_test/evaluate.py")
    p.add_argument("--m2-model-py", default="/content/full_train_test/model2_transformer_large/transformer_large_model.py")
    p.add_argument("--drive-model-dir", default="/content/drive/MyDrive/NLP_Project/full_train_test/model3_conformer_seq2seq")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--enc-layers", type=int, default=6)
    p.add_argument("--dec-layers", type=int, default=6)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--conv-kernel", type=int, default=7)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--max-batch-size", type=int, default=192)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--micro-splits", type=int, default=1, help="Split each batch into K micro-batches for <=16GB GPUs without changing batch count/resume index")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    local_dir = Path("/content/full_train_test/model3_conformer_seq2seq")
    drive_dir = Path(args.drive_model_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir.mkdir(parents=True, exist_ok=True)

    drive_eval_json = drive_dir / "eval_dev_full.json"
    if drive_eval_json.exists() and not args.force:
        print(f"[SKIP] Model 3 already completed at {drive_eval_json}.", flush=True)
        return

    meta = json.loads((Path(args.cache_dir) / "meta.json").read_text(encoding="utf-8"))
    n_total = meta["kept_rows"]
    n_val = 5000
    n_train = n_total - n_val

    print("=" * 78)
    print(f"MODEL 3: Conformer Seq2Seq ({args.enc_layers}L Conf Enc k={args.conv_kernel} + {args.dec_layers}L Dec, d={args.d_model})")
    print(f"Device={device} | AMP={amp_dtype} | epochs={args.epochs} | train={n_train:,} pairs")
    print("=" * 78, flush=True)

    train_ds = MemmapTokenDataset(Path(args.cache_dir), 0, n_train)
    val_ds = MemmapTokenDataset(Path(args.cache_dir), n_train, n_total)

    model = ConformerSeq2Seq(
        vocab_size=meta["vocab_size"],
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        d_ff=args.d_ff,
        conv_kernel=args.conv_kernel,
        dropout=args.dropout,
        max_len=1024,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model 3 parameters: {total_params:,}", flush=True)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)

    ep1_batches = train_ds.build_epoch_batches(args.max_tokens, args.max_batch_size, args.seed)
    steps_per_epoch = math.ceil(len(ep1_batches) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1000, int(0.05 * total_steps))
    print(f"Batches/epoch={len(ep1_batches):,} | grad_accum={args.grad_accum} | total_steps={total_steps:,} | warmup={warmup_steps:,}", flush=True)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    def _atomic_save_ckpt(payload: dict, local_path: Path, drive_path: Path):
        tmp_local = local_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_local)
        os.replace(tmp_local, local_path)
        tmp_drive = drive_path.with_suffix(".pt.tmp")
        shutil.copyfile(local_path, tmp_drive)
        os.replace(tmp_drive, drive_path)

    history = []
    best_val_loss = float("inf")
    start_epoch = 1
    resume_batch = 0
    resume_running_loss = 0.0
    resume_running_toks = 0
    prev_train_sec = 0.0
    global_step = 0

    drive_resume = drive_dir / "last_checkpoint.pt"
    if not args.force and drive_resume.exists():
        print(f"[RESUME] Loading {drive_resume} ...", flush=True)
        r = torch.load(drive_resume, map_location=device, weights_only=False)
        model.load_state_dict(r["model_state_dict"])
        optimizer.load_state_dict(r["optimizer_state_dict"])
        scheduler.load_state_dict(r["scheduler_state_dict"])
        if scaler.is_enabled() and r.get("scaler_state_dict"):
            scaler.load_state_dict(r["scaler_state_dict"])
        if "resume_epoch" in r:
            start_epoch = r["resume_epoch"]
            resume_batch = r.get("resume_batch", 0)
            resume_running_loss = r.get("running_loss", 0.0)
            resume_running_toks = r.get("running_toks", 0)
        else:
            start_epoch = r["epoch"] + 1
            resume_batch = 0
        best_val_loss = r.get("best_val_loss", float("inf"))
        history = r.get("history", [])
        prev_train_sec = r.get("elapsed_train_sec", 0.0)
        global_step = r.get("global_step", 0)
        if (drive_dir / "best_model.pt").exists():
            shutil.copyfile(drive_dir / "best_model.pt", local_dir / "best_model.pt")
        print(
            f"[RESUME] Continuing from epoch {start_epoch}/{args.epochs}, batch {resume_batch:,} "
            f"(best_val_loss={best_val_loss:.4f})",
            flush=True,
        )

    t_train_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t_ep = time.time()
        batches = ep1_batches if epoch == 1 else train_ds.build_epoch_batches(args.max_tokens, args.max_batch_size, args.seed + epoch)
        skip_until = resume_batch if epoch == start_epoch else 0
        running_loss = resume_running_loss if (epoch == start_epoch and skip_until > 0) else 0.0
        running_toks = resume_running_toks if (epoch == start_epoch and skip_until > 0) else 0
        optimizer.zero_grad(set_to_none=True)
        log_interval = max(1, len(batches) // 10)
        save_interval = max(args.grad_accum, ((len(batches) // 4) // args.grad_accum) * args.grad_accum)

        for bi, idxs in enumerate(batches, start=1):
            if bi <= skip_until:
                continue
            sub_batches = [idxs] if args.micro_splits <= 1 or len(idxs) <= 1 else [c for c in np.array_split(idxs, args.micro_splits) if len(c) > 0]
            n_sub = len(sub_batches)
            for sub_idxs in sub_batches:
                src, tgt_in, tgt_out = train_ds.collate(sub_idxs)
                src = src.to(device, non_blocking=True)
                tgt_in = tgt_in.to(device, non_blocking=True)
                tgt_out = tgt_out.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(src, tgt_in)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                    scaled = loss / (args.grad_accum * n_sub)

                if scaler.is_enabled():
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()

                npad = tgt_out.ne(PAD_ID).sum().item()
                running_loss += loss.item() * npad
                running_toks += npad

            if bi % args.grad_accum == 0 or bi == len(batches):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if bi % log_interval == 0:
                print(
                    f"  [Ep {epoch}/{args.epochs} | {bi:,}/{len(batches):,}] "
                    f"train_loss={running_loss/max(running_toks,1):.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.time()-t_ep:.0f}s",
                    flush=True,
                )

            if bi % save_interval == 0 and bi < len(batches):
                _atomic_save_ckpt(
                    {
                        "epoch": epoch - 1,
                        "resume_epoch": epoch,
                        "resume_batch": bi,
                        "running_loss": running_loss,
                        "running_toks": running_toks,
                        "model_config": model.config,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "best_val_loss": best_val_loss,
                        "history": history,
                        "global_step": global_step,
                        "elapsed_train_sec": round(prev_train_sec + (time.time() - t_train_start), 1),
                    },
                    local_dir / "last_checkpoint.pt",
                    drive_dir / "last_checkpoint.pt",
                )
                print(f"  [CKPT] Mid-epoch checkpoint saved to Drive at {bi:,}/{len(batches):,} batches.", flush=True)

        train_loss = running_loss / max(running_toks, 1)
        val_loss = compute_val_loss(model, val_ds, criterion, device, amp_dtype, max_tokens=args.max_tokens)
        ep_sec = time.time() - t_ep
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5), "epoch_sec": round(ep_sec, 1)})
        print(f"--> Epoch {epoch}/{args.epochs} done in {ep_sec:.1f}s | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}", flush=True)

        if epoch == args.epochs - 1 and args.epochs >= 2:
            _atomic_save_ckpt(
                {"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                local_dir / "prev_epoch_weights.pt",
                drive_dir / "prev_epoch_weights.pt",
            )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _atomic_save_ckpt(
                {"model_config": model.config, "model_state_dict": model.state_dict(), "best_val_loss": best_val_loss, "epoch": epoch, "total_params": total_params},
                local_dir / "best_model.pt",
                drive_dir / "best_model.pt",
            )

        _atomic_save_ckpt(
            {
                "epoch": epoch, "model_config": model.config, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(), "best_val_loss": best_val_loss,
                "history": history, "global_step": global_step,
                "elapsed_train_sec": round(prev_train_sec + (time.time() - t_train_start), 1),
            },
            local_dir / "last_checkpoint.pt",
            drive_dir / "last_checkpoint.pt",
        )

    # Checkpoint Weight Averaging (Last 2 Epochs: Ep N-1 + Ep N) — keeps only if strictly lower val_loss
    prev_w_path = drive_dir / "prev_epoch_weights.pt"
    if prev_w_path.exists():
        print("\nEvaluating Checkpoint Weight Averaging (last 2 epochs) ...", flush=True)
        prev_sd = torch.load(prev_w_path, map_location="cpu", weights_only=False)["model_state_dict"]
        curr_sd = model.state_dict()
        avg_sd = {
            k: (0.5 * (prev_sd[k].float() + curr_sd[k].detach().cpu().float())).to(dtype=curr_sd[k].dtype)
            for k in curr_sd
        }
        model.load_state_dict(avg_sd)
        avg_val_loss = compute_val_loss(model, val_ds, criterion, device, amp_dtype, max_tokens=args.max_tokens)
        print(f"--> Averaged (Ep {args.epochs-1}+{args.epochs}) val_loss={avg_val_loss:.5f} vs single best={best_val_loss:.5f}", flush=True)
        history.append({"epoch": f"avg_{args.epochs-1}_{args.epochs}", "val_loss": round(avg_val_loss, 5)})
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            _atomic_save_ckpt(
                {"model_config": model.config, "model_state_dict": model.state_dict(), "best_val_loss": best_val_loss, "epoch": f"avg_{args.epochs-1}_{args.epochs}", "total_params": total_params},
                local_dir / "best_model.pt",
                drive_dir / "best_model.pt",
            )
            print("--> Weight-averaged checkpoint beat single-epoch best! Saved as best_model.pt.", flush=True)
        for p_clean in [local_dir / "prev_epoch_weights.pt", prev_w_path]:
            if p_clean.exists():
                p_clean.unlink()

    total_train_sec = prev_train_sec + (time.time() - t_train_start)
    train_meta = {
        "model_name": "model3_conformer_seq2seq",
        "architecture": f"Conformer Seq2Seq ({args.enc_layers}L Conf Enc k={args.conv_kernel} + {args.dec_layers}L Dec, d={args.d_model}) + Beam Search (beam=4)",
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

    here = Path(__file__).resolve().parent
    export_bundle(local_dir, Path(args.src_dir), Path(args.features_dir), here, Path(args.m2_model_py))
    print("\nRunning model3_conformer_seq2seq/inference.py self-test (beam=4) ...", flush=True)
    subprocess.check_call([sys.executable, str(local_dir / "inference.py")])

    del model, optimizer, scaler, train_ds, val_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    local_eval_json = local_dir / "eval_dev_full.json"
    local_preds_csv = local_dir / "preds_dev_full.csv"
    print(f"\nRunning full_train_test/evaluate.py on FULL {args.dev_csv} (10,860 raw docs, beam=4) ...", flush=True)
    subprocess.check_call(
        [
            sys.executable, str(Path(args.evaluate_py)),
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

    print(f"\nSyncing Model 3 bundle & full dev.csv results to Drive: {drive_dir} ...", flush=True)
    shutil.copytree(local_dir, drive_dir, dirs_exist_ok=True)
    print(f"[DONE] Model 3 (Conformer Seq2Seq + Beam=4) completed & saved to Drive!", flush=True)


if __name__ == "__main__":
    main()
