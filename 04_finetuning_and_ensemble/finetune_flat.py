"""Fine-tune base Seq2Seq models (Conformer or Deep Transformer) on clean flattened documents.

Changes over initial line-split training:
  1. Uses `data_cache_flat` (single-line flattened docs and packed chunks up to 980 BPE tokens).
  2. Lowers label smoothing (0.02 vs. 0.10) to sharpen Arabic orthographic probabilities.
  3. Tracks GPU EMA (decay=0.999) alongside raw weights at every mid-epoch validation step.
  4. Cosine LR (1.5e-4 -> 1e-5) and VRAM-scaled dynamic token batching (~49k tokens/step).
  5. Atomic mid-epoch checkpointing with live CER tracking on clean_flat_dev200.
"""

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
for p in (
    _HERE,
    _HERE / "model3_conformer_seq2seq",
    _HERE / "model2_transformer_large",
    Path("/content/drive/MyDrive/NLP_Project/full_train_test/model3_conformer_seq2seq"),
    Path("/content/drive/MyDrive/NLP_Project/full_train_test/model2_transformer_large"),
):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from conformer_model import BOS_ID, EOS_ID, PAD_ID, ConformerSeq2Seq
from features import SubwordTokenizer
from text_utils import reconstruct_document, split_document_to_chunks
from transformer_large_model import DeepTransformerSeq2Seq


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_save(obj: dict, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)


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
        noisy_lens = self.max_lens + rng.integers(0, 16, size=self.n, dtype=np.int32)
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


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.num_updates = 0
        self.shadow = [p.detach().clone().float() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        # Warmup EMA decay smoothly early on so EMA doesn't lag behind initial adaptation
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        params = [p.detach().float() for p in model.parameters()]
        torch._foreach_lerp_(self.shadow, params, 1.0 - d)

    def apply_to(self, model: nn.Module) -> List[torch.Tensor]:
        backup = [p.detach().clone() for p in model.parameters()]
        for p, s in zip(model.parameters(), self.shadow):
            p.data.copy_(s.to(dtype=p.dtype, device=p.device))
        return backup

    def restore(self, model: nn.Module, backup: List[torch.Tensor]):
        for p, b in zip(model.parameters(), backup):
            p.data.copy_(b)

    def state_dict(self):
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": [s.cpu() for s in self.shadow]}

    def load_state_dict(self, sd: dict, device: torch.device):
        self.decay = sd["decay"]
        self.num_updates = sd["num_updates"]
        self.shadow = [s.to(device=device, dtype=torch.float32) for s in sd["shadow"]]


@torch.no_grad()
def compute_val_loss(model, val_ds: MemmapTokenDataset, criterion, device, amp_dtype, max_tokens: int) -> float:
    model.eval()
    batches = val_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=32, seed=0)
    tot_loss, tot_toks = 0.0, 0
    for idxs in batches:
        src, tgt_in, tgt_out = val_ds.collate(idxs)
        src = src.to(device, non_blocking=True)
        tgt_in = tgt_in.to(device, non_blocking=True)
        tgt_out = tgt_out.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(src, tgt_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        npad = tgt_out.ne(PAD_ID).sum().item()
        tot_loss += loss.item() * npad
        tot_toks += npad
    return tot_loss / max(tot_toks, 1)


def _flatten(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\r", " ").replace("\n", " ")).strip()


@torch.no_grad()
def eval_cer_on_bench(model, tok: SubwordTokenizer, bench: list, device, amp_dtype, max_chunk_chars: int = 2400, beam_size: int = 4, batch_size: int = 8) -> Tuple[float, float]:
    import rapidfuzz.distance.Levenshtein as Lev

    model.eval()
    all_chunks, layouts, counts = [], [], []
    for item in bench:
        chunks, layout = split_document_to_chunks(item["Franco"], max_chars=max_chunk_chars)
        all_chunks.extend(chunks)
        layouts.append(layout)
        counts.append(len(chunks))

    encoded = [tok.encode(c, add_bos=False, add_eos=True) for c in all_chunks]
    # Hard safety clip to max_len - 4
    cap = model.config["max_len"] - 4
    encoded = [seq[:cap] for seq in encoded]
    order = sorted(range(len(all_chunks)), key=lambda i: len(encoded[i]))
    decoded = [""] * len(all_chunks)

    for start in range(0, len(order), batch_size):
        b_idxs = order[start : start + batch_size]
        max_s = max(len(encoded[i]) for i in b_idxs)
        src = torch.zeros((len(b_idxs), max_s), dtype=torch.long, device=device)
        for bi, orig_i in enumerate(b_idxs):
            seq = encoded[orig_i]
            src[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        max_new = min(int(max_s * 1.35) + 16, cap)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            if beam_size > 1:
                p_seqs = model.beam_search_decode(src, beam_size=beam_size, max_new_tokens=max_new, length_penalty=0.6)
            else:
                p_seqs = model.greedy_decode(src, max_new_tokens=max_new)
        for orig_i, p_ids in zip(b_idxs, p_seqs):
            decoded[orig_i] = tok.decode(p_ids, skip_special=True)

    tot_d = tot_c = tot_wd = tot_w = 0
    off = 0
    for item, layout, cnt in zip(bench, layouts, counts):
        pred = _flatten(reconstruct_document(decoded[off : off + cnt], layout))
        off += cnt
        ref = item["Egyptian"]
        tot_d += Lev.distance(pred, ref)
        tot_c += len(ref)
        tot_wd += Lev.distance(pred.split(), ref.split())
        tot_w += len(ref.split())
    return 100.0 * tot_d / max(tot_c, 1), 100.0 * tot_wd / max(tot_w, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["conformer", "transformer"], required=True)
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--cache-dir", default="/content/f3_flat_cache")
    p.add_argument("--drive-cache-dir", default="/content/drive/MyDrive/NLP_Project/full_train_test/data_cache_flat")
    p.add_argument("--spm-model", default="/content/drive/MyDrive/NLP_Project/features/f3_subword/spm_bpe_16k.model")
    p.add_argument("--bench-json", default="/content/bench_mbr/clean_flat_dev200.json")
    p.add_argument("--drive-out-dir", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--max-tokens", type=int, default=0, help="0 = auto-scale by GPU VRAM")
    p.add_argument("--grad-accum", type=int, default=0, help="0 = auto-scale to ~49k tokens/step")
    p.add_argument("--eval-docs", type=int, default=80, help="Number of clean_flat_dev200 docs for live CER")
    p.add_argument("--eval-chunk-chars", type=int, default=2400)
    p.add_argument("--dropout-override", type=float, default=-1.0, help="If >=0, override Dropout p without changing saved config")
    p.add_argument("--reset-best-cer", type=float, default=-1.0, help="If >0, override resumed best_cer baseline (e.g. after changing eval-chunk-chars)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Auto-scale micro-batch tokens & grad_accum to keep ~49k effective tokens/step across T4 / L4 / A100
    if args.max_tokens > 0:
        max_tokens = args.max_tokens
    elif vram_gb >= 38.0:
        max_tokens = 24576
    elif vram_gb >= 20.0:
        max_tokens = 12288
    else:
        max_tokens = 6144  # Safe on 15.6 GB T4 for sequences up to 980 BPE tokens

    if args.grad_accum > 0:
        grad_accum = args.grad_accum
    else:
        grad_accum = max(1, round(49152 / max_tokens))

    eval_bs = (32 if args.eval_chunk_chars <= 1000 else 12) if vram_gb >= 20.0 else 6

    # Sync flat cache locally if needed
    cache_dir = Path(args.cache_dir)
    drive_cache = Path(args.drive_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("src_tokens.bin", "tgt_tokens.bin", "offsets.npy", "meta.json"):
        if not (cache_dir / fn).exists():
            print(f"Syncing {fn} from Drive cache to local SSD ...", flush=True)
            shutil.copyfile(drive_cache / fn, cache_dir / fn)

    drive_out = Path(args.drive_out_dir)
    drive_out.mkdir(parents=True, exist_ok=True)
    local_out = Path("/content/ft_work") / drive_out.name
    local_out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    n_total = meta["kept_rows"]
    n_val = 2500
    n_train = n_total - n_val

    train_ds = MemmapTokenDataset(cache_dir, 0, n_train)
    val_ds = MemmapTokenDataset(cache_dir, n_train, n_total)
    tok = SubwordTokenizer(args.spm_model)

    bench = []
    if Path(args.bench_json).exists():
        bench = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))[: args.eval_docs]

    # Load base checkpoint config & weights
    init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = init_ck["model_config"]
    if args.arch == "conformer":
        model = ConformerSeq2Seq(**cfg).to(device)
    else:
        model = DeepTransformerSeq2Seq(**cfg).to(device)
    model.load_state_dict(init_ck["model_state_dict"])
    if args.dropout_override >= 0.0:
        for mod in model.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = args.dropout_override
            if hasattr(mod, "dropout") and isinstance(mod.dropout, float):
                mod.dropout = args.dropout_override
        print(f"[DROPOUT] Overrode active dropout to p={args.dropout_override}", flush=True)
    ema = ModelEMA(model, decay=args.ema_decay)

    print("=" * 80)
    print(f"FLATTENED FINE-TUNING: arch={args.arch} | GPU={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} ({vram_gb:.1f}GB)")
    print(f"AMP={amp_dtype} | max_tokens={max_tokens} | grad_accum={grad_accum} (eff~{max_tokens*grad_accum:,}) | LS={args.label_smoothing} | EMA={args.ema_decay}")
    print(f"Train={n_train:,} flattened docs/chunks | Val={n_val:,} | Live CER bench={len(bench)} docs (chunk={args.eval_chunk_chars})")
    print("=" * 80, flush=True)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    # Pre-compute total opt steps across all epochs
    sample_batches = train_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=32, seed=args.seed)
    steps_per_ep = math.ceil(len(sample_batches) / grad_accum)
    total_opt_steps = max(1, steps_per_ep * args.epochs)

    def lr_at(step: int) -> float:
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, total_opt_steps - args.warmup_steps)
        prog = min(1.0, max(0.0, prog))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    start_epoch = 1
    resume_batch = 0
    opt_step = 0
    best_cer = float("inf")
    best_val_loss = float("inf")
    history = []

    drive_last = drive_out / "last_checkpoint.pt"
    drive_best = drive_out / "best_model.pt"
    if drive_last.exists():
        print(f"[RESUME] Loading {drive_last} ...", flush=True)
        r = torch.load(drive_last, map_location=device, weights_only=False)
        model.load_state_dict(r["model_state_dict"])
        optimizer.load_state_dict(r["optimizer_state_dict"])
        if scaler.is_enabled() and r.get("scaler_state_dict"):
            scaler.load_state_dict(r["scaler_state_dict"])
        if r.get("ema_state_dict"):
            ema.load_state_dict(r["ema_state_dict"], device)
        opt_step = int(r.get("opt_step", 0))
        best_cer = float(r.get("best_cer", float("inf")))
        if args.reset_best_cer > 0.0:
            best_cer = args.reset_best_cer
        best_val_loss = float(r.get("best_val_loss", float("inf")))
        history = list(r.get("history", []))
        if "resume_epoch" in r:
            start_epoch = int(r["resume_epoch"])
            resume_batch = int(r["resume_batch"])
            print(f"[RESUME] Mid-epoch Epoch {start_epoch} batch {resume_batch}, opt_step={opt_step}, best_cer={best_cer:.4f}%", flush=True)
        else:
            start_epoch = int(r["epoch"]) + 1
            resume_batch = 0
            print(f"[RESUME] Starting Epoch {start_epoch}, opt_step={opt_step}, best_cer={best_cer:.4f}%", flush=True)
    else:
        # Baseline measurement before Step 0
        vloss0 = compute_val_loss(model, val_ds, val_criterion, device, amp_dtype, max_tokens=max_tokens)
        print(f"[INIT] Pre-FT flat val_nll={vloss0:.4f}", flush=True)
        if bench:
            cer_900, wer_900 = eval_cer_on_bench(model, tok, bench, device, amp_dtype, max_chunk_chars=900, beam_size=4, batch_size=eval_bs)
            print(f"[INIT] Pre-FT bench({len(bench)} docs, c=900, b=4): CER={cer_900:.4f}% | WER={wer_900:.4f}%", flush=True)

    def run_eval_and_save(ep: int, b_idx: int, n_batches: int, is_end: bool, ep_t0: float):
        nonlocal best_cer, best_val_loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
        tag = f"Ep{ep}_end" if is_end else f"Ep{ep}_b{b_idx}/{n_batches}"
        t_ev = time.time()

        # Evaluate RAW model
        raw_vloss = compute_val_loss(model, val_ds, val_criterion, device, amp_dtype, max_tokens=max_tokens)
        raw_cer, raw_wer = (
            eval_cer_on_bench(model, tok, bench, device, amp_dtype, max_chunk_chars=args.eval_chunk_chars, beam_size=4, batch_size=eval_bs)
            if bench else (raw_vloss, 0.0)
        )

        # Evaluate EMA model
        backup = ema.apply_to(model)
        ema_vloss = compute_val_loss(model, val_ds, val_criterion, device, amp_dtype, max_tokens=max_tokens)
        ema_cer, ema_wer = (
            eval_cer_on_bench(model, tok, bench, device, amp_dtype, max_chunk_chars=args.eval_chunk_chars, beam_size=4, batch_size=eval_bs)
            if bench else (ema_vloss, 0.0)
        )

        rec = {
            "tag": tag, "epoch": ep, "batch": b_idx, "opt_step": opt_step,
            "raw_val_nll": round(raw_vloss, 5), "raw_cer_pct": round(raw_cer, 4), "raw_wer_pct": round(raw_wer, 4),
            "ema_val_nll": round(ema_vloss, 5), "ema_cer_pct": round(ema_cer, 4), "ema_wer_pct": round(ema_wer, 4),
            "eval_sec": round(time.time() - t_ev, 1),
        }
        history.append(rec)
        print(
            f"  [EVAL {tag}] RAW: nll={raw_vloss:.4f} CER={raw_cer:.4f}% WER={raw_wer:.4f}% | "
            f"EMA: nll={ema_vloss:.4f} CER={ema_cer:.4f}% WER={ema_wer:.4f}% ({time.time()-t_ev:.1f}s)",
            flush=True,
        )

        # Save best checkpoint (by live CER if bench present, else val_nll)
        cand_cer, cand_is_ema, cand_nll = (
            (ema_cer, True, ema_vloss) if ema_cer <= raw_cer else (raw_cer, False, raw_vloss)
        )
        if cand_cer < best_cer:
            best_cer = cand_cer
            best_val_loss = cand_nll
            if not cand_is_ema:
                ema.restore(model, backup)
            best_payload = {
                "model_config": cfg,
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "arch": args.arch,
                "source": "ema" if cand_is_ema else "raw",
                "tag": tag,
                "epoch": ep,
                "opt_step": opt_step,
                "val_nll": cand_nll,
                "bench_cer_pct": cand_cer,
                "eval_chunk_chars": args.eval_chunk_chars,
            }
            _atomic_save(best_payload, drive_best)
            print(f"  [NEW BEST -> Drive] {'EMA' if cand_is_ema else 'RAW'} CER={best_cer:.4f}% (nll={best_val_loss:.4f}) saved to {drive_best}", flush=True)
            if not cand_is_ema:
                # already restored
                pass
            else:
                ema.restore(model, backup)
        else:
            ema.restore(model, backup)

        # Always save resumable last_checkpoint.pt atomically to Drive
        ckpt_payload = {
            "epoch": ep,
            "model_config": cfg,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else {},
            "ema_state_dict": ema.state_dict(),
            "opt_step": opt_step,
            "best_cer": best_cer,
            "best_val_loss": best_val_loss,
            "history": history,
        }
        if not is_end:
            ckpt_payload["resume_epoch"] = ep
            ckpt_payload["resume_batch"] = b_idx
        _atomic_save(ckpt_payload, drive_last)
        (drive_out / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        model.train()

    for ep in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        batches = train_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=32, seed=args.seed + ep * 101)
        n_batches = len(batches)
        ckpt_every = max(1, n_batches // 5)  # 20%, 40%, 60%, 80%, 100%

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, run_toks = 0.0, 0
        skip_n = resume_batch if ep == start_epoch else 0
        if skip_n > 0:
            print(f"[Ep {ep}] Resuming from batch {skip_n}/{n_batches} ...", flush=True)
        resume_batch = 0

        for b_idx, idxs in enumerate(batches, 1):
            if b_idx <= skip_n:
                continue
            src, tgt_in, tgt_out = train_ds.collate(idxs)
            src = src.to(device, non_blocking=True)
            tgt_in = tgt_in.to(device, non_blocking=True)
            tgt_out = tgt_out.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = model(src, tgt_in)
                loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                scaled_loss = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            npad = tgt_out.ne(PAD_ID).sum().item()
            run_loss += loss.item() * npad
            run_toks += npad

            if b_idx % grad_accum == 0 or b_idx == n_batches:
                cur_lr = lr_at(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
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
                done_now = b_idx - skip_n
                rate = done_now / max(elapsed, 1e-6)
                eta_min = (n_batches - b_idx) / max(rate, 1e-6) / 60.0
                print(
                    f"  [Ep {ep}/{args.epochs}] batch {b_idx:,}/{n_batches:,} "
                    f"| loss={run_loss/max(run_toks,1):.4f} | lr={lr_at(max(0, opt_step-1)):.2e} "
                    f"| {rate:.2f} b/s | ETA={eta_min:.1f}m",
                    flush=True,
                )
                run_loss, run_toks = 0.0, 0

            if b_idx % ckpt_every == 0 and b_idx < n_batches:
                run_eval_and_save(ep, b_idx, n_batches, is_end=False, ep_t0=ep_t0)

        run_eval_and_save(ep, n_batches, n_batches, is_end=True, ep_t0=ep_t0)

    print(f"\n[DONE] Flattened fine-tuning finished! Best CER={best_cer:.4f}% saved at {drive_best}", flush=True)


if __name__ == "__main__":
    main()
