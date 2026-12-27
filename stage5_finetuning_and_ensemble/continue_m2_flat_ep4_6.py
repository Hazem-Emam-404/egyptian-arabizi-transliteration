"""Continue Fine-Tuning Model 2 (DeepTransformerSeq2Seq) for Epochs 4-6 on Flattened Docs.

Lowers regularization (dropout=0.03, label_smoothing=0.005) with a gentle cosine LR
schedule (7e-5 -> 3e-6), EMA (0.999), and multi-GPU DataParallel via LossWrapper
(computes cross-entropy inside each GPU replica to avoid logit-gather OOM).
Final validation NLL reached 0.17804 at Epoch 6.
"""

import argparse
import array
import csv
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    return _WS_RE.sub(" ", _INVIS_RE.sub("", s).replace("\r", " ").replace("\n", " ")).strip()


def clean_line(s: str) -> str:
    return _WS_RE.sub(" ", _INVIS_RE.sub("", s)).strip()


def set_seed(seed: int = 2027):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(payload: dict, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst)


class LossWrapper(nn.Module):
    """Computes token-summed CE loss inside each GPU replica (avoids huge logit gather on GPU 0!)."""

    def __init__(self, core: nn.Module, pad_id: int, label_smoothing: float):
        super().__init__()
        self.core = core
        self.pad_id = pad_id
        self.label_smoothing = label_smoothing

    def forward(self, src: torch.Tensor, tin: torch.Tensor, tout: torch.Tensor):
        logits = self.core(src, tin)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tout.reshape(-1),
            ignore_index=self.pad_id,
            label_smoothing=self.label_smoothing,
            reduction="sum",
        )
        ntok = tout.ne(self.pad_id).sum().to(dtype=loss_sum.dtype)
        return loss_sum.unsqueeze(0), ntok.unsqueeze(0)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay, self.num_updates = decay, 0
        self.shadow = [p.detach().clone().float() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        torch._foreach_lerp_(self.shadow, [p.detach().float() for p in model.parameters()], 1.0 - d)

    def apply_to(self, model: nn.Module):
        backup = [p.detach().clone() for p in model.parameters()]
        for p, s in zip(model.parameters(), self.shadow):
            p.data.copy_(s.to(dtype=p.dtype, device=p.device))
        return backup

    def restore(self, model: nn.Module, backup):
        for p, b in zip(model.parameters(), backup):
            p.data.copy_(b)

    def state_dict(self):
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": [s.cpu() for s in self.shadow]}

    def load_state_dict(self, sd, device):
        self.decay, self.num_updates = sd["decay"], sd["num_updates"]
        self.shadow = [s.to(device=device, dtype=torch.float32) for s in sd["shadow"]]


class MemmapTokenDataset:
    def __init__(self, cache_dir: Path, start_idx: int, end_idx: int):
        self.src_mm = np.memmap(cache_dir / "src_tokens.bin", dtype=np.uint16, mode="r")
        self.tgt_mm = np.memmap(cache_dir / "tgt_tokens.bin", dtype=np.uint16, mode="r")
        all_off = np.load(cache_dir / "offsets.npy", mmap_mode="r")
        self.offsets = np.array(all_off[start_idx:end_idx], dtype=np.int64)
        self.n = len(self.offsets)
        self.max_lens = np.maximum(self.offsets[:, 1], self.offsets[:, 3]).astype(np.int32)

    def build_epoch_batches(self, max_tokens: int, max_batch_size: int, seed: int, min_batch: int = 2) -> List[np.ndarray]:
        rng = np.random.default_rng(seed)
        order = np.argsort(self.max_lens + rng.integers(0, 16, size=self.n, dtype=np.int32), kind="mergesort")
        lens_list = self.max_lens[order].tolist()
        batches, i, n = [], 0, self.n
        while i < n:
            cur_max, j, limit = lens_list[i], i + 1, min(n, i + max_batch_size)
            while j < limit:
                nm = max(cur_max, lens_list[j])
                if (j - i + 1) * nm > max_tokens:
                    break
                cur_max, j = nm, j + 1
            if (j - i) >= min_batch:
                batches.append(order[i:j])
            i = j
        return [batches[k] for k in rng.permutation(len(batches))]

    def collate(self, idxs: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, sub = len(idxs), self.offsets[idxs]
        src = np.zeros((B, int(sub[:, 1].max())), dtype=np.int64)
        tgt = np.zeros((B, int(sub[:, 3].max())), dtype=np.int64)
        for bi, (ss, sl, ts, tl) in enumerate(sub):
            src[bi, :sl] = self.src_mm[ss : ss + sl]
            tgt[bi, :tl] = self.tgt_mm[ts : ts + tl]
        src_t, tgt_t = torch.from_numpy(src), torch.from_numpy(tgt)
        return src_t, tgt_t[:, :-1].contiguous(), tgt_t[:, 1:].contiguous()


def build_flat_cache(train_csv: Path, spm_path: Path, cache_dir: Path, max_seq_len: int = 980):
    if (cache_dir / "meta.json").exists() and (cache_dir / "src_tokens.bin").exists():
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        print(f"  [CACHE HIT] Flat BPE cache ready: {meta}", flush=True)
        return meta

    cache_dir.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor()
    sp.load(str(spm_path))
    assert sp.get_piece_size() == 16000 and sp.pad_id() == 0

    src_bin, tgt_bin = cache_dir / "src_tokens.bin", cache_dir / "tgt_tokens.bin"
    offsets, src_off, tgt_off = [], 0, 0
    s_buf, t_buf = array.array("H"), array.array("H")
    t0 = time.time()
    total_docs = whole_kept = packed_kept = 0

    def emit(s_ids, t_ids, fs, ft):
        nonlocal src_off, tgt_off, s_buf, t_buf
        sl, tl = len(s_ids), len(t_ids)
        if sl < 4 or tl < 5 or sl > max_seq_len or tl > max_seq_len:
            return False
        s_buf.extend(s_ids); t_buf.extend(t_ids)
        offsets.append((src_off, sl, tgt_off, tl))
        src_off += sl; tgt_off += tl
        if len(offsets) % 50_000 == 0:
            s_buf.tofile(fs); t_buf.tofile(ft)
            s_buf, t_buf = array.array("H"), array.array("H")
        return True

    print(f"  Building clean flattened BPE cache from {train_csv} ...", flush=True)
    with open(train_csv, "r", encoding="utf-8", newline="") as fin, open(src_bin, "wb") as fs, open(tgt_bin, "wb") as ft:
        rd = csv.reader(fin)
        hdr = next(rd)
        assert hdr == ["ID", "Franco", "Egyptian"], f"Unexpected header: {hdr}"
        for _, fr_raw, eg_raw in rd:
            total_docs += 1
            fr_f, eg_f = flatten_text(fr_raw), flatten_text(eg_raw)
            if len(fr_f) < 25 or len(eg_f) < 18 or _ARABIC_RE.search(fr_f):
                continue
            ratio = len(eg_f) / len(fr_f)
            if not (0.62 <= ratio <= 1.08):
                continue
            s_ids = sp.encode_as_ids(fr_f, add_bos=False, add_eos=True)
            t_ids = sp.encode_as_ids(eg_f, add_bos=True, add_eos=True)
            if len(s_ids) <= max_seq_len and len(t_ids) <= max_seq_len:
                if emit(s_ids, t_ids, fs, ft):
                    whole_kept += 1
            else:
                fls = [clean_line(x) for x in fr_raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
                els = [clean_line(x) for x in eg_raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
                fls = [x for x in fls if x]; els = [x for x in els if x]
                if len(fls) != len(els) or len(fls) < 2:
                    continue
                cfr, ceg, ctoks = [], [], 0
                for fl, el in zip(fls, els):
                    if not (0.45 <= len(el) / max(len(fl), 1) <= 1.45):
                        if cfr:
                            si = sp.encode_as_ids(" ".join(cfr), add_bos=False, add_eos=True)
                            ti = sp.encode_as_ids(" ".join(ceg), add_bos=True, add_eos=True)
                            if emit(si, ti, fs, ft): packed_kept += 1
                            cfr, ceg, ctoks = [], [], 0
                        continue
                    est = len(fl) // 3 + 2
                    if cfr and ctoks + est > 900:
                        si = sp.encode_as_ids(" ".join(cfr), add_bos=False, add_eos=True)
                        ti = sp.encode_as_ids(" ".join(ceg), add_bos=True, add_eos=True)
                        if emit(si, ti, fs, ft): packed_kept += 1
                        cfr, ceg, ctoks = [], [], 0
                    cfr.append(fl); ceg.append(el); ctoks += est
                if cfr:
                    si = sp.encode_as_ids(" ".join(cfr), add_bos=False, add_eos=True)
                    ti = sp.encode_as_ids(" ".join(ceg), add_bos=True, add_eos=True)
                    if emit(si, ti, fs, ft): packed_kept += 1
            if total_docs % 250_000 == 0:
                print(f"    scanned {total_docs:,} docs -> kept {len(offsets):,} ({time.time()-t0:.1f}s)", flush=True)
        if s_buf: s_buf.tofile(fs)
        if t_buf: t_buf.tofile(ft)

    off_arr = np.array(offsets, dtype=np.int64)
    off_arr = off_arr[np.random.default_rng(42).permutation(len(off_arr))]
    np.save(cache_dir / "offsets.npy", off_arr)
    meta = {
        "total_docs": total_docs, "kept_rows": int(len(off_arr)),
        "whole_docs_kept": whole_kept, "packed_chunks_kept": packed_kept,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (cache_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  [CACHE BUILT] {meta}", flush=True)
    return meta


def main():
    p = argparse.ArgumentParser(description="Continue fine-tuning Model 2 (Deep Transformer) Epochs 4-6")
    p.add_argument("--train-csv", required=True, help="Path to splits/train.csv")
    p.add_argument("--spm-model", required=True, help="Path to spm_bpe_16k.model")
    p.add_argument("--init-ckpt", required=True, help="Path to Model 2 Ep-3 checkpoint")
    p.add_argument("--out-dir", default="./checkpoints/model2_flat_ep6")
    p.add_argument("--cache-dir", default="./cache/m2_flat_cache_v2")
    args = p.parse_args()

    WORK = Path(args.out_dir)
    CACHE = Path(args.cache_dir)
    TRAIN_CSV = Path(args.train_csv)
    SPM_MODEL = Path(args.spm_model)
    INIT_CKPT = Path(args.init_ckpt)
    WORK.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parent.parent
    m2_dir = repo_root / "stage4_base_models" / "model2_transformer_large"
    if str(m2_dir) not in sys.path:
        sys.path.insert(0, str(m2_dir))
    from transformer_large_model import PAD_ID, DeepTransformerSeq2Seq

    print("\n=== [STEP 1/2] PREPARING CLEAN FLATTENED BPE-16K CACHE ===", flush=True)
    meta = build_flat_cache(TRAIN_CSV, SPM_MODEL, CACHE, max_seq_len=980)

    set_seed(2027)
    n_gpus = torch.cuda.device_count()
    device = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    n_total = meta["kept_rows"]
    n_val = 2500
    n_train = n_total - n_val
    train_ds = MemmapTokenDataset(CACHE, 0, n_train)
    val_ds = MemmapTokenDataset(CACHE, n_train, n_total)

    init_ck = torch.load(INIT_CKPT, map_location="cpu", weights_only=False)
    cfg = init_ck["model_config"]
    base_model = DeepTransformerSeq2Seq(**cfg).to(device)
    base_model.load_state_dict(init_ck["model_state_dict"])

    DROPOUT = 0.03
    LABEL_SMOOTH = 0.005
    EPOCHS = 3
    PEAK_LR = 7e-5
    MIN_LR = 3e-6

    for mod in base_model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = DROPOUT
        if hasattr(mod, "dropout") and isinstance(mod.dropout, float):
            mod.dropout = DROPOUT

    ema = ModelEMA(base_model, decay=0.999)
    train_wrap = LossWrapper(base_model, PAD_ID, LABEL_SMOOTH).to(device)
    val_wrap = LossWrapper(base_model, PAD_ID, 0.0).to(device)
    if n_gpus >= 2:
        train_runner = nn.DataParallel(train_wrap)
        val_runner = nn.DataParallel(val_wrap)
        max_tokens = 12288
        grad_accum = 4
        max_bs = 48
    else:
        train_runner = train_wrap
        val_runner = val_wrap
        max_tokens = 6144
        grad_accum = 8
        max_bs = 24

    optimizer = torch.optim.AdamW(base_model.parameters(), lr=PEAK_LR, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    sample_b = train_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=max_bs, seed=2027, min_batch=max(2, n_gpus))
    total_opt_steps = max(1, math.ceil(len(sample_b) / grad_accum) * EPOCHS)

    def lr_at(step: int) -> float:
        if step < 200:
            return PEAK_LR * (step + 1) / 200.0
        prog = min(1.0, max(0.0, (step - 200) / max(1, total_opt_steps - 200)))
        return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def eval_val_nll() -> float:
        base_model.eval()
        tl, tt = 0.0, 0
        for idxs in val_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=max_bs, seed=0, min_batch=max(2, n_gpus)):
            src, tin, tout = val_ds.collate(idxs)
            src, tin, tout = src.to(device, non_blocking=True), tin.to(device, non_blocking=True), tout.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                ls, nt = val_runner(src, tin, tout)
            tl += ls.sum().item()
            tt += nt.sum().item()
        return tl / max(tt, 1.0)

    best_path = WORK / "best_model_m2_ep6.pt"
    last_path = WORK / "last_checkpoint_m2_ep6.pt"
    start_ep, res_b, opt_step, best_nll, history = 1, 0, 0, float("inf"), []

    if last_path.exists():
        r = torch.load(last_path, map_location=device, weights_only=False)
        base_model.load_state_dict(r["model_state_dict"])
        optimizer.load_state_dict(r["optimizer_state_dict"])
        if scaler.is_enabled() and r.get("scaler_state_dict"):
            scaler.load_state_dict(r["scaler_state_dict"])
        if r.get("ema_state_dict"):
            ema.load_state_dict(r["ema_state_dict"], device)
        opt_step, best_nll, history = int(r["opt_step"]), float(r["best_nll"]), list(r.get("history", []))
        start_ep = int(r.get("resume_epoch", int(r["epoch"]) + 1))
        res_b = int(r.get("resume_batch", 0))
        print(f"[RESUME] Ep {start_ep}/{EPOCHS}, batch {res_b}, best_nll={best_nll:.5f}", flush=True)

    init_nll = eval_val_nll()
    if best_nll == float("inf"):
        best_nll = init_nll

    print("\n" + "=" * 84)
    print(f"=== [STEP 3/3] MODEL 2 CONTINUED FINE-TUNING (EPOCHS 4-6) ON {n_gpus} GPU(s) ===")
    print(f"Init val_nll={init_nll:.5f} | Train={n_train:,} | Val={n_val:,} | Dropout={DROPOUT} | LS={LABEL_SMOOTH}")
    print(f"LR={PEAK_LR:.1e}->{MIN_LR:.1e} | max_tokens={max_tokens} | grad_accum={grad_accum} | Out -> {best_path}")
    print("=" * 84, flush=True)

    def run_val_and_save(ep: int, b_idx: int, n_b: int, is_end: bool):
        nonlocal best_nll
        torch.cuda.empty_cache()
        tag = f"Ep{ep+3}_end" if is_end else f"Ep{ep+3}_b{b_idx}/{n_b}"
        t_v = time.time()
        raw_nll = eval_val_nll()
        backup = ema.apply_to(base_model)
        ema_nll = eval_val_nll()

        rec = {"tag": tag, "epoch": ep + 3, "batch": b_idx, "opt_step": opt_step, "raw_nll": round(raw_nll, 5), "ema_nll": round(ema_nll, 5)}
        history.append(rec)
        print(f"  >>> [VAL {tag}] RAW nll={raw_nll:.5f} | EMA nll={ema_nll:.5f} (best={best_nll:.5f}, {time.time()-t_v:.1f}s)", flush=True)

        cand_nll, use_ema = (ema_nll, True) if ema_nll <= raw_nll else (raw_nll, False)
        if cand_nll < best_nll:
            best_nll = cand_nll
            if not use_ema:
                ema.restore(base_model, backup)
            atomic_save({
                "model_config": cfg,
                "model_state_dict": {k: v.cpu() for k, v in base_model.state_dict().items()},
                "source": "ema" if use_ema else "raw", "tag": tag, "val_nll": best_nll, "opt_step": opt_step,
            }, best_path)
            print(f"  >>> [NEW BEST M2 -> {best_path}] {'EMA' if use_ema else 'RAW'} val_nll={best_nll:.5f}", flush=True)
            if use_ema:
                ema.restore(base_model, backup)
        else:
            ema.restore(base_model, backup)

        ckpt = {
            "epoch": ep, "model_config": cfg, "model_state_dict": base_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else {},
            "ema_state_dict": ema.state_dict(),
            "opt_step": opt_step, "best_nll": best_nll, "history": history,
        }
        if not is_end:
            ckpt["resume_epoch"], ckpt["resume_batch"] = ep, b_idx
        atomic_save(ckpt, last_path)
        (WORK / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        base_model.train()

    for ep in range(start_ep, EPOCHS + 1):
        ep_t0 = time.time()
        batches = train_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=max_bs, seed=2027 + ep * 97, min_batch=max(2, n_gpus))
        n_b = len(batches)
        eval_points = {n_b // 4, n_b // 2, (3 * n_b) // 4}

        base_model.train()
        optimizer.zero_grad(set_to_none=True)
        rl, rt = 0.0, 0
        skip_n = res_b if ep == start_ep else 0
        res_b = 0

        for b_idx, idxs in enumerate(batches, 1):
            if b_idx <= skip_n:
                continue
            src, tin, tout = train_ds.collate(idxs)
            src, tin, tout = src.to(device, non_blocking=True), tin.to(device, non_blocking=True), tout.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                ls, nt = train_runner(src, tin, tout)
                nt_sum = nt.sum().clamp(min=1.0)
                loss = ls.sum() / nt_sum
                sc_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(sc_loss).backward()
            else:
                sc_loss.backward()
            rl += ls.sum().item()
            rt += nt_sum.item()

            if b_idx % grad_accum == 0 or b_idx == n_b:
                cur_lr = lr_at(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    scaler.step(optimizer); scaler.update()
                else:
                    nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(base_model)
                opt_step += 1

            if b_idx % 500 == 0 or b_idx == n_b:
                el = time.time() - ep_t0
                rate = (b_idx - skip_n) / max(el, 1e-6)
                eta = (n_b - b_idx) / max(rate, 1e-6) / 60.0
                print(
                    f"  [M2 Ep {ep+3}/6] batch {b_idx:,}/{n_b:,} ({100*b_idx/n_b:5.1f}%) "
                    f"| loss={rl/max(rt,1):.4f} | lr={lr_at(max(0,opt_step-1)):.2e} | {rate:.2f} b/s | ETA={eta:.1f}m",
                    flush=True,
                )
                rl, rt = 0.0, 0

            if b_idx in eval_points:
                run_val_and_save(ep, b_idx, n_b, is_end=False)

        run_val_and_save(ep, n_b, n_b, is_end=True)

    print(f"\n[DONE] Model 2 (Ep 4-6) finished! Init val_nll={init_nll:.5f} -> Best val_nll={best_nll:.5f} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
