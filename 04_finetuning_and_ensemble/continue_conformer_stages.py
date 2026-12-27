"""Modular continued fine-tuning script for Conformer stages on flattened documents.

Supports running individual stages via `--stage`:
  - `m3_ep5`: Continue Model 3 Conformer L2R for Epochs 3-5 (dropout=0.02, LS=0.005, LR 6e-5 -> 2e-6)
  - `r2l_ep4`: Continue Model 5 Conformer R2L for Epochs 3-4 (dropout=0.03, LS=0.005, LR 1e-4 -> 5e-6)
  - `m8_longdoc`: Experimental long-document specialist (src_len >= 280 BPE tokens, LS=0.0)
"""

import argparse
import gc
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

_INVIS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")
_HORIZ_WS_RE = re.compile(r"[ \t]+")
_WS_RE = re.compile(r"\s+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;،؛:])\s+")


def flatten_text(s: str) -> str:
    return _WS_RE.sub(" ", _INVIS_RE.sub("", s).replace("\r", " ").replace("\n", " ")).strip()


def clean_line_strict(line: str) -> str:
    return _HORIZ_WS_RE.sub(" ", _INVIS_RE.sub("", unicodedata.normalize("NFC", line))).strip()


def chunk_greedy(line: str, max_chars: int = 1800) -> List[str]:
    line = clean_line_strict(line)
    if not line: return []
    if len(line) <= max_chars: return [line]
    pieces: List[str] = []
    for sent in _SENT_SPLIT_RE.split(line):
        if len(sent) <= max_chars: pieces.append(sent); continue
        for clause in _CLAUSE_SPLIT_RE.split(sent):
            if len(clause) <= max_chars: pieces.append(clause); continue
            cw = ""
            for w in clause.split(" "):
                if len(w) > max_chars:
                    if cw: pieces.append(cw); cw = ""
                    for i in range(0, len(w), max_chars): pieces.append(w[i : i + max_chars])
                elif not cw: cw = w
                elif len(cw) + 1 + len(w) <= max_chars: cw = cw + " " + w
                else: pieces.append(cw); cw = w
            if cw: pieces.append(cw)
    ch, cur = [], ""
    for p in pieces:
        if not p: continue
        if not cur: cur = p
        elif len(cur) + 1 + len(p) <= max_chars: cur = cur + " " + p
        else: ch.append(cur); cur = p
    if cur: ch.append(cur)
    return ch


def split_doc_greedy(text: str, max_chars: int = 1800):
    if not text: return [], []
    lines = [clean_line_strict(ln) for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0]: lines.pop(0)
    while lines and not lines[-1]: lines.pop()
    if not lines: return [], []
    chunks, layout = [], []
    for ln in lines:
        if not ln: layout.append((False, 0))
        else:
            lc = chunk_greedy(ln, max_chars=max_chars)
            chunks.extend(lc); layout.append((True, len(lc)))
    return chunks, layout


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(payload: dict, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst)


def set_dropout(model: nn.Module, p: float):
    for mod in model.modules():
        if isinstance(mod, nn.Dropout): mod.p = p
        if hasattr(mod, "dropout") and isinstance(mod.dropout, float): mod.dropout = p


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


class MemmapFlatDataset:
    def __init__(self, cache_dir: Path, start_idx: int, end_idx: int, reverse_tgt: bool = False, min_src_len: int = 0):
        self.src_mm = np.memmap(cache_dir / "src_tokens.bin", dtype=np.uint16, mode="r")
        self.tgt_mm = np.memmap(cache_dir / "tgt_tokens.bin", dtype=np.uint16, mode="r")
        all_off = np.load(cache_dir / "offsets.npy", mmap_mode="r")
        sub = np.array(all_off[start_idx:end_idx], dtype=np.int64)
        if min_src_len > 0:
            sub = sub[sub[:, 1] >= min_src_len]
        self.offsets = sub
        self.reverse_tgt = reverse_tgt
        self.n = len(self.offsets)
        self.max_lens = np.maximum(self.offsets[:, 1], self.offsets[:, 3]).astype(np.int32)

    def build_epoch_batches(self, max_tokens: int, max_batch_size: int, seed: int) -> List[np.ndarray]:
        rng = np.random.default_rng(seed)
        order = np.argsort(self.max_lens + rng.integers(0, 16, size=self.n, dtype=np.int32), kind="mergesort")
        lens_list = self.max_lens[order].tolist()
        batches, i, n = [], 0, self.n
        while i < n:
            cur_max, j, limit = lens_list[i], i + 1, min(n, i + max_batch_size)
            while j < limit:
                nm = max(cur_max, lens_list[j])
                if (j - i + 1) * nm > max_tokens: break
                cur_max, j = nm, j + 1
            batches.append(order[i:j]); i = j
        return [batches[k] for k in rng.permutation(len(batches))]

    def collate(self, idxs: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, sub = len(idxs), self.offsets[idxs]
        src = np.zeros((B, int(sub[:, 1].max())), dtype=np.int64)
        tgt = np.zeros((B, int(sub[:, 3].max())), dtype=np.int64)
        for bi, (ss, sl, ts, tl) in enumerate(sub):
            src[bi, :sl] = self.src_mm[ss : ss + sl]
            seq = self.tgt_mm[ts : ts + tl].astype(np.int64)
            if self.reverse_tgt and tl >= 3:
                tgt[bi, 0] = seq[0]
                tgt[bi, 1 : tl - 1] = seq[tl - 2 : 0 : -1]
                tgt[bi, tl - 1] = seq[tl - 1]
            else:
                tgt[bi, :tl] = seq
        src_t, tgt_t = torch.from_numpy(src), torch.from_numpy(tgt)
        return src_t, tgt_t[:, :-1].contiguous(), tgt_t[:, 1:].contiguous()


def run_stage(
    *,
    stage_name: str,
    done_flag: Path,
    init_ckpt: Path,
    out_dir: Path,
    local_cache: Path,
    n_train: int,
    n_total: int,
    reverse_tgt: bool,
    min_src_len: int,
    epochs: int,
    ep_offset: int,
    peak_lr: float,
    min_lr: float,
    dropout: float,
    label_smoothing: float,
    seed: int,
    eval_cer: bool,
    tok,
    bench100,
    device,
    amp_dtype,
    use_bf16: bool,
    vram_gb: float,
    ConformerSeq2Seq,
    PAD_ID: int,
    reconstruct_document,
    Lev,
):
    if done_flag.exists():
        print(f"[SKIP] {stage_name} already completed ({done_flag}).", flush=True)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    trn_ds = MemmapFlatDataset(local_cache, 0, n_train, reverse_tgt=reverse_tgt, min_src_len=min_src_len)
    val_ds = MemmapFlatDataset(local_cache, n_train, n_total, reverse_tgt=reverse_tgt, min_src_len=0)

    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]
    model = ConformerSeq2Seq(**cfg).to(device)
    model.load_state_dict(ck["model_state_dict"])
    set_dropout(model, dropout)
    ema = ModelEMA(model, decay=0.999)

    max_tokens = 16384 if vram_gb >= 20.0 else 6144
    grad_accum = 3 if vram_gb >= 20.0 else 8
    max_bs = 48 if vram_gb >= 20.0 else 20

    crit = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=label_smoothing)
    vcrit = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    sample_b = trn_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=max_bs, seed=seed)
    tot_steps = max(1, math.ceil(len(sample_b) / grad_accum) * epochs)

    def lr_at(st: int) -> float:
        if st < 200: return peak_lr * (st + 1) / 200.0
        prog = min(1.0, max(0.0, (st - 200) / max(1, tot_steps - 200)))
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    @torch.no_grad()
    def eval_nll() -> float:
        model.eval(); tl = tt = 0.0
        for idxs in val_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=max_bs, seed=0):
            s, ti, to = val_ds.collate(idxs)
            s, ti, to = s.to(device, non_blocking=True), ti.to(device, non_blocking=True), to.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = vcrit(model(s, ti).reshape(-1, 16000), to.reshape(-1))
            n = to.ne(PAD_ID).sum().item(); tl += loss.item() * n; tt += n
        return tl / max(tt, 1.0)

    @torch.no_grad()
    def eval_cer100() -> float:
        model.eval()
        all_ch, lays, cnts = [], [], []
        for it in bench100:
            ch, lay = split_doc_greedy(it["Franco"], max_chars=1800)
            all_ch.extend(ch); lays.append(lay); cnts.append(len(ch))
        cap = model.config["max_len"] - 4
        enc = [tok.encode(c, add_bos=False, add_eos=True)[:cap] for c in all_ch]
        order = sorted(range(len(all_ch)), key=lambda i: len(enc[i]))
        dec = [""] * len(all_ch)
        bs_e = 12 if vram_gb >= 20.0 else 4
        for s in range(0, len(order), bs_e):
            bi_l = order[s : s + bs_e]
            ms = max(len(enc[i]) for i in bi_l)
            src = torch.zeros((len(bi_l), ms), dtype=torch.long, device=device)
            for r, oi in enumerate(bi_l): src[r, : len(enc[oi])] = torch.tensor(enc[oi], dtype=torch.long, device=device)
            mnew = min(int(ms * 1.25) + 32, cap)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                p_seqs = model.beam_search_decode(src, beam_size=4, max_new_tokens=mnew, length_penalty=1.0)
            for oi, p_ids in zip(bi_l, p_seqs): dec[oi] = tok.decode(p_ids, skip_special=True)
        td = tc = off = 0
        for it, lay, cnt in zip(bench100, lays, cnts):
            pred = flatten_text(reconstruct_document(dec[off : off + cnt], lay)); off += cnt
            td += Lev.distance(pred, it["Egyptian"]); tc += len(it["Egyptian"])
        return 100.0 * td / tc

    best_p, last_p = out_dir / "best_model.pt", out_dir / "last_checkpoint.pt"
    start_ep, res_b, opt_step, best_metric, hist = 1, 0, 0, float("inf"), []
    if last_p.exists():
        r = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(r["model_state_dict"]); opt.load_state_dict(r["optimizer_state_dict"])
        if scaler.is_enabled() and r.get("scaler_state_dict"): scaler.load_state_dict(r["scaler_state_dict"])
        if r.get("ema_state_dict"): ema.load_state_dict(r["ema_state_dict"], device)
        opt_step, best_metric, hist = int(r["opt_step"]), float(r["best_metric"]), list(r.get("history", []))
        start_ep, res_b = int(r.get("resume_epoch", int(r["epoch"]) + 1)), int(r.get("resume_batch", 0))
        print(f"[{stage_name} RESUME] Ep {start_ep}/{epochs}, batch {res_b}, best={best_metric:.5f}", flush=True)

    init_nll = eval_nll()
    init_cer = eval_cer100() if eval_cer else 0.0
    if best_metric == float("inf"):
        best_metric = init_cer if eval_cer else init_nll
        atomic_save({"model_config": cfg, "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "source": "init", "tag": "init", "val_nll": init_nll, "dev100_cer": init_cer}, best_p)

    print("\n" + "=" * 84)
    print(f"=== {stage_name} ({epochs} EPOCHS | DROP={dropout} | LS={label_smoothing} | LR={peak_lr:.1e}->{min_lr:.1e}) ===")
    print(f"Init={init_ckpt.name} | val_nll={init_nll:.5f}" + (f" | dev100 CER(c=1800)={init_cer:.4f}%" if eval_cer else "") + f" | Train={trn_ds.n:,}")
    print(f"Save -> {out_dir}")
    print("=" * 84, flush=True)

    def val_and_save(ep, bi, nb, is_end):
        nonlocal best_metric
        torch.cuda.empty_cache()
        tag = f"Ep{ep+ep_offset}_end" if is_end else f"Ep{ep+ep_offset}_b{bi}/{nb}"
        t_v = time.time()
        rn = eval_nll()
        rc = eval_cer100() if eval_cer else 0.0
        bk = ema.apply_to(model)
        en = eval_nll()
        ec = eval_cer100() if eval_cer else 0.0

        rec = {"tag": tag, "epoch": ep + ep_offset, "batch": bi, "opt_step": opt_step, "raw_nll": round(rn, 5), "ema_nll": round(en, 5)}
        if eval_cer:
            rec["raw_cer100"], rec["ema_cer100"] = round(rc, 4), round(ec, 4)
            print(f"  >>> [VAL {stage_name} {tag}] RAW: nll={rn:.5f} CER={rc:.4f}% | EMA: nll={en:.5f} CER={ec:.4f}% (best={best_metric:.4f}%, {time.time()-t_v:.1f}s)", flush=True)
            cand, cand_n, u_ema = (ec, en, True) if ec <= rc else (rc, rn, False)
        else:
            print(f"  >>> [VAL {stage_name} {tag}] RAW nll={rn:.5f} | EMA nll={en:.5f} (best={best_metric:.5f}, {time.time()-t_v:.1f}s)", flush=True)
            cand, cand_n, u_ema = (en, en, True) if en <= rn else (rn, rn, False)

        hist.append(rec)
        if cand < best_metric:
            best_metric = cand
            if not u_ema: ema.restore(model, bk)
            atomic_save({"model_config": cfg, "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "source": "ema" if u_ema else "raw", "tag": tag, "val_nll": cand_n, "dev100_cer": ec if (eval_cer and u_ema) else rc, "opt_step": opt_step}, best_p)
            print(f"  >>> [NEW BEST {stage_name} -> Drive] {'EMA' if u_ema else 'RAW'} metric={best_metric:.5f}", flush=True)
            if u_ema: ema.restore(model, bk)
        else:
            ema.restore(model, bk)

        ck_s = {"epoch": ep, "model_config": cfg, "model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict(), "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else {}, "ema_state_dict": ema.state_dict(), "opt_step": opt_step, "best_metric": best_metric, "history": hist}
        if not is_end: ck_s["resume_epoch"], ck_s["resume_batch"] = ep, bi
        atomic_save(ck_s, last_p)
        (out_dir / "train_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
        model.train()

    for ep in range(start_ep, epochs + 1):
        t0 = time.time()
        batches = trn_ds.build_epoch_batches(max_tokens=max_tokens, max_batch_size=max_bs, seed=seed + ep * 131)
        nb = len(batches)
        eval_pts = {nb // 2} if eval_cer else {nb // 4, nb // 2, (3 * nb) // 4}
        model.train(); opt.zero_grad(set_to_none=True); rl = rt = 0.0
        skip = res_b if ep == start_ep else 0; res_b = 0
        for bi, idxs in enumerate(batches, 1):
            if bi <= skip: continue
            s, ti, to = trn_ds.collate(idxs)
            s, ti, to = s.to(device, non_blocking=True), ti.to(device, non_blocking=True), to.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = crit(model(s, ti).reshape(-1, 16000), to.reshape(-1))
                sc = loss / grad_accum
            if scaler.is_enabled(): scaler.scale(sc).backward()
            else: sc.backward()
            n = to.ne(PAD_ID).sum().item(); rl += loss.item() * n; rt += n
            if bi % grad_accum == 0 or bi == nb:
                lr_c = lr_at(opt_step)
                for pg in opt.param_groups: pg["lr"] = lr_c
                if scaler.is_enabled():
                    scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                opt.zero_grad(set_to_none=True); ema.update(model); opt_step += 1
            if bi % 500 == 0 or bi == nb:
                el = time.time() - t0; rate = (bi - skip) / max(el, 1e-6); eta = (nb - bi) / max(rate, 1e-6) / 60.0
                print(f"  [{stage_name} Ep {ep+ep_offset}/{epochs+ep_offset}] batch {bi:,}/{nb:,} ({100*bi/nb:5.1f}%) | loss={rl/max(rt,1):.4f} | lr={lr_at(max(0,opt_step-1)):.2e} | {rate:.2f} b/s | ETA={eta:.1f}m", flush=True)
                rl = rt = 0.0
            if bi in eval_pts: val_and_save(ep, bi, nb, False)
        val_and_save(ep, nb, nb, True)

    done_flag.write_text(f"best_metric={best_metric:.5f}\n", encoding="utf-8")
    del model, opt, ema, trn_ds, val_ds; gc.collect(); torch.cuda.empty_cache()
    print(f"[DONE] {stage_name} finished! best_metric={best_metric:.5f} -> {best_p}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["m3_ep5", "r2l_ep4", "m8_longdoc", "all"], default="all")
    args = p.parse_args()

    FT_DIR = Path("/content/drive/MyDrive/NLP_Project/full_train_test")
    M3_FT_DIR = FT_DIR / "model3_conformer_flat_ft"
    V2_DIR = FT_DIR / "model_ensemble_v2_refined"
    DRIVE_CACHE = FT_DIR / "data_cache_flat"
    LOCAL_CACHE = Path("/content/f3_flat_cache")
    LOCAL_CACHE.mkdir(parents=True, exist_ok=True)

    if str(M3_FT_DIR) not in sys.path: sys.path.insert(0, str(M3_FT_DIR))
    from conformer_model import PAD_ID, ConformerSeq2Seq
    from features import SubwordTokenizer
    from text_utils import reconstruct_document
    import rapidfuzz.distance.Levenshtein as Lev

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3) if device.type == "cuda" else 0.0
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    for fn in ("src_tokens.bin", "tgt_tokens.bin", "offsets.npy", "meta.json"):
        if not (LOCAL_CACHE / fn).exists():
            print(f"[SYNC] Copying {fn} to local SSD ...", flush=True)
            shutil.copyfile(DRIVE_CACHE / fn, LOCAL_CACHE / fn)
    meta = json.loads((LOCAL_CACHE / "meta.json").read_text(encoding="utf-8"))
    n_total, n_val = meta["kept_rows"], 2500
    n_train = n_total - n_val

    tok = SubwordTokenizer(M3_FT_DIR / "feature_artifacts" / "spm_bpe_16k.model")
    bench100 = json.loads((FT_DIR / "clean_flat_dev200.json").read_text(encoding="utf-8"))[:100]

    common = dict(
        local_cache=LOCAL_CACHE, n_train=n_train, n_total=n_total,
        tok=tok, bench100=bench100, device=device, amp_dtype=amp_dtype, use_bf16=use_bf16, vram_gb=vram_gb,
        ConformerSeq2Seq=ConformerSeq2Seq, PAD_ID=PAD_ID, reconstruct_document=reconstruct_document, Lev=Lev,
    )

    m3_init = (V2_DIR / "model3_best.pt") if (V2_DIR / "model3_best.pt").exists() else (M3_FT_DIR / "best_model.pt")
    m3_ep5_dir = FT_DIR / "model3_conformer_flat_ft_ep5"
    r2l_ep4_dir = FT_DIR / "model5_conformer_r2l_ep4"
    m8_dir = FT_DIR / "model8_longdoc_conformer"

    # STAGE 1: Model 3 (Conformer) Epochs 3, 4, 5 (~2.2 hrs on L4) — HIGHEST IMPACT!
    if args.stage in ("m3_ep5", "all"):
        run_stage(
            stage_name="STAGE1_M3_EP3_5", done_flag=m3_ep5_dir / "STAGE1_M3_DONE.flag",
            init_ckpt=m3_init, out_dir=m3_ep5_dir,
            reverse_tgt=False, min_src_len=0, epochs=3, ep_offset=2,
            peak_lr=6.0e-5, min_lr=2.0e-6, dropout=0.02, label_smoothing=0.005, seed=3055, eval_cer=True, **common,
        )

    # STAGE 2: Model 5 R2L Reranker Epochs 3 & 4 (~1.5 hrs on L4)
    if args.stage in ("r2l_ep4", "all"):
        run_stage(
            stage_name="STAGE2_R2L_EP3_4", done_flag=r2l_ep4_dir / "STAGE2_R2L_DONE.flag",
            init_ckpt=FT_DIR / "model5_conformer_r2l" / "best_model.pt", out_dir=r2l_ep4_dir,
            reverse_tgt=True, min_src_len=0, epochs=2, ep_offset=2,
            peak_lr=1.0e-4, min_lr=5.0e-6, dropout=0.03, label_smoothing=0.005, seed=5042, eval_cer=False, **common,
        )

    # STAGE 3 (Bonus): Model 8 Long-Document Exact-NLL Specialist (~1.2 hrs on L4)
    if args.stage in ("m8_longdoc", "all"):
        m8_init = (m3_ep5_dir / "best_model.pt") if (m3_ep5_dir / "best_model.pt").exists() else m3_init
        run_stage(
            stage_name="STAGE3_M8_LONGDOC", done_flag=m8_dir / "STAGE3_M8_DONE.flag",
            init_ckpt=m8_init, out_dir=m8_dir,
            reverse_tgt=False, min_src_len=280, epochs=2, ep_offset=0,
            peak_lr=3.5e-5, min_lr=2.0e-6, dropout=0.01, label_smoothing=0.0, seed=8088, eval_cer=True, **common,
        )

    print(f"\n[DONE] Requested stage '{args.stage}' finished!", flush=True)


if __name__ == "__main__":
    main()
