"""Train Model 5: Right-to-Left (R2L) Conformer Reranker (2 Epochs, Flat Cache).

Warm-starts the Conformer Encoder and shared Embeddings from Model 3
(`model3_conformer_seq2seq/best_model.pt`) and trains a freshly initialized
6-layer Right-to-Left Decoder on reversed target sequences:
    [BOS, y_T, y_{T-1}, ..., y_1, EOS]

Trained strictly on competition `splits/train.csv` (`data_cache_flat`, 490,964
train / 2,500 val clean flattened documents & chunks) with differential AdamW
learning rates (enc=1.5e-4, dec=5.0e-4), label smoothing 0.02, and EMA (0.999).
Final R2L validation NLL: 0.25285 (raw) / 0.2535 (EMA).
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from conformer_model import BOS_ID, EOS_ID, PAD_ID, ConformerSeq2Seq


class R2LMemmapTokenDataset:
    """Memory-mapped dataset that reverses interior Arabic tokens for R2L decoding."""

    def __init__(self, cache_dir: Path, start_idx: int, end_idx: int):
        cache_dir = Path(cache_dir)
        self.src_mm = np.memmap(cache_dir / "src_tokens.bin", dtype=np.uint16, mode="r")
        self.tgt_mm = np.memmap(cache_dir / "tgt_tokens.bin", dtype=np.uint16, mode="r")
        all_off = np.load(cache_dir / "offsets.npy", mmap_mode="r")
        self.offsets = np.array(all_off[start_idx:end_idx], dtype=np.int64)
        self.n = len(self.offsets)
        self.max_lens = np.maximum(self.offsets[:, 1], self.offsets[:, 3]).astype(np.int32)

    def build_epoch_batches(self, max_tokens: int, max_batch_size: int, seed: int) -> List[np.ndarray]:
        rng = np.random.default_rng(seed)
        order = np.argsort(self.max_lens + rng.integers(0, 16, size=self.n, dtype=np.int32), kind="mergesort")
        lens_list = self.max_lens[order].tolist()
        batches, i = [], 0
        while i < self.n:
            cur_max, j, limit = lens_list[i], i + 1, min(self.n, i + max_batch_size)
            while j < limit:
                nm = max(cur_max, lens_list[j])
                if (j - i + 1) * nm > max_tokens:
                    break
                cur_max, j = nm, j + 1
            batches.append(order[i:j])
            i = j
        return [batches[k] for k in rng.permutation(len(batches))]

    def collate(self, idxs: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, sub = len(idxs), self.offsets[idxs]
        src = np.zeros((B, int(sub[:, 1].max())), dtype=np.int64)
        tgt = np.zeros((B, int(sub[:, 3].max())), dtype=np.int64)
        for bi, (ss, sl, ts, tl) in enumerate(sub):
            src[bi, :sl] = self.src_mm[ss : ss + sl]
            tseq = self.tgt_mm[ts : ts + tl]  # [BOS, y_1, ..., y_T, EOS]
            tgt[bi, 0] = tseq[0]              # BOS
            if tl > 2:
                tgt[bi, 1 : tl - 1] = tseq[tl - 2 : 0 : -1]  # Reversed interior tokens
            tgt[bi, tl - 1] = tseq[tl - 1]    # EOS
        src_t, tgt_t = torch.from_numpy(src), torch.from_numpy(tgt)
        return src_t, tgt_t[:, :-1].contiguous(), tgt_t[:, 1:].contiguous()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay, self.num_updates = decay, 0
        self.shadow = [p.detach().clone().float() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        torch._foreach_lerp_(self.shadow, [p.detach().float() for p in model.parameters()], 1.0 - d)

    def apply_to(self, model: nn.Module) -> List[torch.Tensor]:
        backup = [p.detach().clone() for p in model.parameters()]
        for p, s in zip(model.parameters(), self.shadow):
            p.data.copy_(s.to(dtype=p.dtype, device=p.device))
        return backup

    def restore(self, model: nn.Module, backup: List[torch.Tensor]):
        for p, b in zip(model.parameters(), backup):
            p.data.copy_(b)

    def state_dict(self) -> dict:
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": [s.cpu() for s in self.shadow]}

    def load_state_dict(self, sd: dict, device: torch.device):
        self.decay, self.num_updates = sd["decay"], sd["num_updates"]
        self.shadow = [s.to(device=device, dtype=torch.float32) for s in sd["shadow"]]


@torch.no_grad()
def eval_val_nll(model, val_ds: R2LMemmapTokenDataset, criterion, device, amp_dtype, max_tokens: int) -> float:
    model.eval()
    tot_loss, tot_toks = 0.0, 0
    for idxs in val_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=32, seed=0):
        src, tin, tout = val_ds.collate(idxs)
        src = src.to(device, non_blocking=True)
        tin = tin.to(device, non_blocking=True)
        tout = tout.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(src, tin)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tout.reshape(-1))
        npad = tout.ne(PAD_ID).sum().item()
        tot_loss += loss.item() * npad
        tot_toks += npad
    return tot_loss / max(tot_toks, 1)


def atomic_save(payload: dict, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst)


def main():
    p = argparse.ArgumentParser(description="Train Model 5: Right-to-Left (R2L) Conformer Reranker")
    p.add_argument("--init-ckpt", required=True, help="Path to Model 3 base best_model.pt (encoder warm-start)")
    p.add_argument("--cache-dir", required=True, help="Path to flattened BPE-16k memmap cache (data_cache_flat)")
    p.add_argument("--out-dir", required=True, help="Output directory for R2L checkpoints")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--enc-lr", type=float, default=1.5e-4)
    p.add_argument("--dec-lr", type=float, default=5.0e-4)
    p.add_argument("--lr-min-scale", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=777)
    args = p.parse_args()

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0

    max_tokens = 12288 if vram_gb >= 20.0 else 6144
    grad_accum = max(1, round(49152 / max_tokens))  # ~49k effective tokens/step

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = meta["kept_rows"]
    n_val = 2500
    n_train = n_total - n_val
    train_ds = R2LMemmapTokenDataset(cache_dir, 0, n_train)
    val_ds = R2LMemmapTokenDataset(cache_dir, n_train, n_total)

    init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = init_ck["model_config"]
    model = ConformerSeq2Seq(**cfg).to(device)

    # Warm-start ONLY Encoder + Shared Embeddings; keep freshly initialized R2L Decoder
    m3_sd = init_ck["model_state_dict"]
    enc_only = {k: v for k, v in m3_sd.items() if not k.startswith(("decoder_layers.", "decoder_norm."))}
    missing, _ = model.load_state_dict(enc_only, strict=False)
    print(f"[WARM-START] Loaded {len(enc_only)} encoder/embedding tensors; fresh R2L decoder tensors: {len(missing)}", flush=True)

    ema = ModelEMA(model, decay=args.ema_decay)
    dec_params, enc_params = [], []
    for name, param in model.named_parameters():
        if name.startswith(("decoder_layers.", "decoder_norm.")):
            dec_params.append(param)
        else:
            enc_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.enc_lr, "base_lr": args.enc_lr},
            {"params": dec_params, "lr": args.dec_lr, "base_lr": args.dec_lr},
        ],
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    sample_batches = train_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=32, seed=args.seed)
    total_opt_steps = max(1, math.ceil(len(sample_batches) / grad_accum) * args.epochs)

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return (step + 1) / max(1, args.warmup_steps)
        prog = min(1.0, max(0.0, (step - args.warmup_steps) / max(1, total_opt_steps - args.warmup_steps)))
        return args.lr_min_scale + 0.5 * (1.0 - args.lr_min_scale) * (1.0 + math.cos(math.pi * prog))

    start_epoch, resume_batch, opt_step, best_nll, history = 1, 0, 0, float("inf"), []
    last_ckpt = out_dir / "last_checkpoint.pt"
    best_ckpt = out_dir / "best_model.pt"

    if last_ckpt.exists():
        r = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(r["model_state_dict"])
        optimizer.load_state_dict(r["optimizer_state_dict"])
        if scaler.is_enabled() and r.get("scaler_state_dict"):
            scaler.load_state_dict(r["scaler_state_dict"])
        if r.get("ema_state_dict"):
            ema.load_state_dict(r["ema_state_dict"], device)
        opt_step, best_nll, history = int(r["opt_step"]), float(r["best_nll"]), list(r.get("history", []))
        start_epoch = int(r.get("resume_epoch", int(r["epoch"]) + 1))
        resume_batch = int(r.get("resume_batch", 0))

    def validate_and_save(ep: int, b_idx: int, n_batches: int, is_end: bool):
        nonlocal best_nll
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tag = f"Ep{ep}_end" if is_end else f"Ep{ep}_b{b_idx}/{n_batches}"
        t_ev = time.time()
        raw_nll = eval_val_nll(model, val_ds, val_criterion, device, amp_dtype, max_tokens=max_tokens)
        backup = ema.apply_to(model)
        ema_nll = eval_val_nll(model, val_ds, val_criterion, device, amp_dtype, max_tokens=max_tokens)

        rec = {
            "tag": tag, "epoch": ep, "batch": b_idx, "opt_step": opt_step,
            "raw_r2l_val_nll": round(raw_nll, 5), "ema_r2l_val_nll": round(ema_nll, 5),
            "eval_sec": round(time.time() - t_ev, 1),
        }
        history.append(rec)
        print(f"  >>> [VAL R2L {tag}] RAW nll={raw_nll:.4f} | EMA nll={ema_nll:.4f} ({time.time()-t_ev:.1f}s)", flush=True)

        cand_nll, use_ema = (ema_nll, True) if ema_nll <= raw_nll else (raw_nll, False)
        if cand_nll < best_nll:
            best_nll = cand_nll
            if not use_ema:
                ema.restore(model, backup)
            atomic_save({
                "model_config": cfg,
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "arch": "conformer", "direction": "r2l", "source": "ema" if use_ema else "raw",
                "tag": tag, "epoch": ep, "opt_step": opt_step, "val_nll": best_nll,
            }, best_ckpt)
            if use_ema:
                ema.restore(model, backup)
        else:
            ema.restore(model, backup)

        ckpt = {
            "epoch": ep, "model_config": cfg, "direction": "r2l",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else {},
            "ema_state_dict": ema.state_dict(),
            "opt_step": opt_step, "best_nll": best_nll, "history": history,
        }
        if not is_end:
            ckpt["resume_epoch"], ckpt["resume_batch"] = ep, b_idx
        atomic_save(ckpt, last_ckpt)
        (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        model.train()

    for ep in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        batches = train_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=32, seed=args.seed + ep * 101)
        n_batches = len(batches)
        ckpt_every = max(1, n_batches // 5)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, run_toks = 0.0, 0
        skip_n = resume_batch if ep == start_epoch else 0
        resume_batch = 0

        for b_idx, idxs in enumerate(batches, 1):
            if b_idx <= skip_n:
                continue
            src, tin, tout = train_ds.collate(idxs)
            src = src.to(device, non_blocking=True)
            tin = tin.to(device, non_blocking=True)
            tout = tout.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(src, tin)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tout.reshape(-1))
                scaled_loss = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            npad = tout.ne(PAD_ID).sum().item()
            run_loss += loss.item() * npad
            run_toks += npad

            if b_idx % grad_accum == 0 or b_idx == n_batches:
                sc = lr_scale(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * sc
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                opt_step += 1

            if b_idx % 500 == 0 or b_idx == n_batches:
                elapsed = time.time() - ep_t0
                rate = (b_idx - skip_n) / max(elapsed, 1e-6)
                eta_min = (n_batches - b_idx) / max(rate, 1e-6) / 60.0
                print(
                    f"  [R2L Ep {ep}/{args.epochs}] batch {b_idx:,}/{n_batches:,} ({100*b_idx/n_batches:5.1f}%) "
                    f"| loss={run_loss/max(run_toks,1):.4f} | dec_lr={optimizer.param_groups[1]['lr']:.2e} "
                    f"| {rate:.2f} b/s | ETA={eta_min:.1f}m",
                    flush=True,
                )
                run_loss, run_toks = 0.0, 0

            if b_idx % ckpt_every == 0 and b_idx < n_batches:
                validate_and_save(ep, b_idx, n_batches, is_end=False)

        validate_and_save(ep, n_batches, n_batches, is_end=True)

    print(f"\n[DONE] Model 5 (R2L Conformer Reranker) finished! Best R2L val_nll={best_nll:.5f} -> {best_ckpt}")


if __name__ == "__main__":
    main()
