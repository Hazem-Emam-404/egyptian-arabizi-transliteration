"""Standalone inference.py for Final 3-Model Bidirectional Ensemble (L2R Token Ensemble + R2L Reranker):
  - Stage 1 (L2R Token-Level Log-Prob Ensemble, KV-Cached Beam Search beam=8):
      log P_L2R(y_t | x, y_<t) = W_M3 * log P_M3_flat_ft + W_M2 * log P_M2_flat_ft
    Produces top-8 candidate beams per chunk with exact L2R log-probabilities.
  - Stage 2 (Right-to-Left Parallel Teacher-Forcing Rescoring via Model 5 R2L Conformer):
    Reverses each candidate's interior tokens -> [BOS, y_T, ..., y_1, EOS], scores all 8 beams
    in one parallel forward pass, and selects the hypothesis maximizing:
      score = (1 - W_R2L) * (logP_L2R / len_pen) + W_R2L * (logP_R2L / len_pen)

All 3 models share the exact same F3 Subword SentencePiece BPE (16k + byte_fallback) vocabulary
and are trained strictly on competition `splits/train.csv` (zero external data).

Compatible with full_train_test/evaluate.py, evaluation/evaluate.py, and generate_submission.py:
  - load_model() -> None
  - predict(text: str) -> str
  - predict_batch(texts: list[str]) -> list[str]
  - get_model_info() -> dict
"""

import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import rapidfuzz.distance.Levenshtein as _Lev
except ImportError:
    _Lev = None

_DIR = Path(__file__).resolve().parent
_REPO = _DIR.parent
for _p in (
    _DIR,
    _REPO / "shared",
    _REPO / "stage4_base_models" / "model2_transformer_large",
    _REPO / "stage4_base_models" / "model3_conformer_seq2seq",
):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from conformer_model import ConformerSeq2Seq
from features import SubwordTokenizer
from text_utils import reconstruct_document, split_document_to_chunks
from transformer_large_model import BOS_ID, EOS_ID, PAD_ID, DeepTransformerSeq2Seq

MAX_CHUNK_CHARS = 900
BEAM_SIZE = 8
LENGTH_PENALTY = 0.6

# Stage 1 L2R Token-Level Ensemble weights (must sum to 1.0)
W_M3 = 0.60
W_M2 = 0.40

# Stage 2 R2L Reranking + optional 8-Beam CER-MBR (empirically tuned on clean_flat_dev200: 2.5189% CER)
W_R2L = 0.08
USE_CER_MBR = False
MBR_TEMP = 1.0

DECODE_BATCH_SIZE = 12   # auto-scaled in load_model() based on GPU VRAM
RESCORE_SUBBATCH = 32    # caps R2L logit memory cleanly on both T4 and L4

_M3 = None
_M2 = None
_R2L = None
_TOK = None
_DEVICE = None
_AMP_DTYPE = torch.float16


def get_model_info() -> dict:
    return {
        "model_name": "bidirectional_conformer_transformer_ensemble",
        "architecture": (
            f"2-Stage Bidirectional Ensemble: "
            f"L2R Token Ensemble ({W_M3:.2f}*Conformer_FlatFT + {W_M2:.2f}*Transformer_FlatFT, beam={BEAM_SIZE}) "
            f"+ R2L Conformer Reranker (w_r2l={W_R2L:.2f})"
        ),
        "feature_representation": "F3: Subword BPE (16k + byte_fallback)",
        "train_data": "train_1024.csv + clean flattened splits/train.csv",
        "checkpoint": "model3_best.pt + model2_best.pt + model5_r2l_best.pt",
    }


def _resolve_checkpoint(preferred_name: str, fallback_rel: str) -> Path:
    local_p = _DIR / preferred_name
    if local_p.exists():
        return local_p
    fallback_p = _DIR.parent / fallback_rel
    if fallback_p.exists():
        return fallback_p
    raise FileNotFoundError(f"Checkpoint not found at {local_p} or {fallback_p}")


def load_model() -> None:
    global _M3, _M2, _R2L, _TOK, _DEVICE, _AMP_DTYPE, DECODE_BATCH_SIZE, RESCORE_SUBBATCH
    if _M3 is not None and _M2 is not None and _R2L is not None:
        return

    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _DEVICE.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(_DEVICE).total_memory / (1024 ** 3)
        DECODE_BATCH_SIZE = 12 if vram_gb >= 20.0 else 6
        RESCORE_SUBBATCH = 32 if vram_gb >= 20.0 else 16
        use_bf16 = torch.cuda.get_device_capability(_DEVICE)[0] >= 8 and torch.cuda.is_bf16_supported()
        _AMP_DTYPE = torch.bfloat16 if use_bf16 else torch.float16
    else:
        DECODE_BATCH_SIZE = 4
        RESCORE_SUBBATCH = 8
        _AMP_DTYPE = torch.float32

    _TOK = SubwordTokenizer(_DIR / "feature_artifacts" / "spm_bpe_16k.model")

    m3_path = _resolve_checkpoint("model3_best.pt", "model3_conformer_flat_ft/best_model.pt")
    m2_path = _resolve_checkpoint("model2_best.pt", "model2_fineTuned/best_model.pt")
    r2l_path = _resolve_checkpoint("model5_r2l_best.pt", "model5_conformer_r2l/best_model.pt")

    ck3 = torch.load(m3_path, map_location=_DEVICE, weights_only=False)
    m3 = ConformerSeq2Seq(**ck3["model_config"])
    m3.load_state_dict(ck3["model_state_dict"])
    m3.to(_DEVICE).eval()

    ck2 = torch.load(m2_path, map_location=_DEVICE, weights_only=False)
    m2 = DeepTransformerSeq2Seq(**ck2["model_config"])
    m2.load_state_dict(ck2["model_state_dict"])
    m2.to(_DEVICE).eval()

    ckr = torch.load(r2l_path, map_location=_DEVICE, weights_only=False)
    r2l = ConformerSeq2Seq(**ckr["model_config"])
    r2l.load_state_dict(ckr["model_state_dict"])
    r2l.to(_DEVICE).eval()

    _M3, _M2, _R2L = m3, m2, r2l


@torch.no_grad()
def _l2r_ensemble_nbest(
    src_ids: torch.Tensor,
    beam_size: int = BEAM_SIZE,
    max_new_tokens: int = 300,
    min_len: int = 1,
) -> Tuple[List[List[List[int]]], List[List[float]]]:
    """Stage 1: Synchronized KV-cached beam search combining M3_flat_ft + M2_flat_ft.

    Returns:
      hyps_per_sample:   list[B] of list[K] of token-id lists (excluding BOS/EOS/PAD)
      raw_lp_per_sample: list[B] of list[K] of raw unnormalized L2R log-prob sums
    """
    B = src_ids.size(0)
    K = beam_size
    V = _M3.vocab_size
    device = src_ids.device

    src_pad_mask = src_ids.eq(PAD_ID)
    mem3 = _M3.encode(src_ids, src_pad_mask=src_pad_mask)
    mem2 = _M2.encode(src_ids, src_pad_mask=src_pad_mask)

    mem3_exp = mem3.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, mem3.size(1), _M3.d_model)
    mem2_exp = mem2.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, mem2.size(1), _M2.d_model)
    mask_exp = src_pad_mask.unsqueeze(1).expand(B, K, -1).reshape(B * K, src_pad_mask.size(1))

    p_cross3 = [layer.cross_attn.project_kv(mem3_exp) for layer in _M3.decoder_layers]
    p_cross2 = [layer.cross_attn.project_kv(mem2_exp) for layer in _M2.decoder_layers]
    p_self3: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(_M3.decoder_layers)
    p_self2: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(_M2.decoder_layers)

    beam_scores = torch.full((B, K), -1e9, dtype=torch.float32, device=device)
    beam_scores[:, 0] = 0.0
    beam_scores = beam_scores.view(-1)

    seqs = torch.full((B * K, 1), BOS_ID, dtype=torch.long, device=device)
    finished = torch.zeros(B * K, dtype=torch.bool, device=device)
    batch_offsets = (torch.arange(B, device=device) * K).unsqueeze(1)

    for step in range(max_new_tokens):
        last_tok = seqs[:, -1:]

        y3 = _M3._embed(last_tok, offset=step)
        new_self3 = []
        for li, layer in enumerate(_M3.decoder_layers):
            y3, ns3, _ = layer(
                y3, mem3_exp, src_key_padding_mask=mask_exp,
                past_self_kv=p_self3[li], past_cross_kv=p_cross3[li], use_cache=True,
            )
            new_self3.append(ns3)
        p_self3 = new_self3
        lp3 = F.log_softmax(_M3.lm_head(_M3.decoder_norm(y3[:, -1, :])).float(), dim=-1)

        y2 = _M2._embed(last_tok, offset=step)
        new_self2 = []
        for li, layer in enumerate(_M2.decoder_layers):
            y2, ns2, _ = layer(
                y2, mem2_exp, src_key_padding_mask=mask_exp,
                past_self_kv=p_self2[li], past_cross_kv=p_cross2[li], use_cache=True,
            )
            new_self2.append(ns2)
        p_self2 = new_self2
        lp2 = F.log_softmax(_M2.lm_head(_M2.decoder_norm(y2[:, -1, :])).float(), dim=-1)

        log_probs = (W_M3 * lp3) + (W_M2 * lp2)
        if step < min_len:
            log_probs[:, EOS_ID] = -1e9
        log_probs[:, PAD_ID] = -1e9

        if finished.any():
            log_probs = log_probs.masked_fill(finished.unsqueeze(1), -1e9)
            log_probs[finished, PAD_ID] = 0.0

        cand_scores = (beam_scores.unsqueeze(1) + log_probs).view(B, K * V)
        top_scores, top_indices = torch.topk(cand_scores, K, dim=-1)

        beam_idx = torch.div(top_indices, V, rounding_mode="floor")
        tok_idx = top_indices % V
        flat_beam_idx = (batch_offsets + beam_idx).view(-1)

        prev_finished = finished[flat_beam_idx]
        tok_flat = tok_idx.view(-1)
        seqs = torch.cat([seqs[flat_beam_idx], tok_flat.unsqueeze(1)], dim=1)
        beam_scores = top_scores.view(-1)
        finished = prev_finished | tok_flat.eq(EOS_ID)

        p_self3 = [(sk[flat_beam_idx], sv[flat_beam_idx]) for (sk, sv) in p_self3]
        p_self2 = [(sk[flat_beam_idx], sv[flat_beam_idx]) for (sk, sv) in p_self2]

        if finished.all():
            break

    seqs_3d = seqs.view(B, K, -1)
    scores_2d = beam_scores.view(B, K)

    hyps_per_sample: List[List[List[int]]] = []
    raw_lp_per_sample: List[List[float]] = []
    for bi in range(B):
        hyps_b, lps_b = [], []
        for ki in range(K):
            toks = []
            for t in seqs_3d[bi, ki, 1:].tolist():
                if t == EOS_ID or t == PAD_ID:
                    break
                toks.append(t)
            hyps_b.append(toks)
            lps_b.append(float(scores_2d[bi, ki].item()))
        hyps_per_sample.append(hyps_b)
        raw_lp_per_sample.append(lps_b)
    return hyps_per_sample, raw_lp_per_sample


@torch.no_grad()
def _r2l_rescore_and_pick(
    src_ids: torch.Tensor,
    hyps_per_sample: List[List[List[int]]],
    raw_lp_per_sample: List[List[float]],
) -> List[List[int]]:
    """Stage 2: Score all B*K candidate beams in parallel with R2L Conformer & pick best."""
    B = src_ids.size(0)
    K = len(hyps_per_sample[0])
    device = src_ids.device

    # Fast fallback if R2L disabled
    if W_R2L <= 0.0:
        best = []
        for bi in range(B):
            best_ki = max(
                range(K),
                key=lambda ki: raw_lp_per_sample[bi][ki] / (((5.0 + max(1, len(hyps_per_sample[bi][ki]) + 1)) / 6.0) ** LENGTH_PENALTY),
            )
            best.append(hyps_per_sample[bi][best_ki])
        return best

    src_pad_mask = src_ids.eq(PAD_ID)
    mem_r2l = _R2L.encode(src_ids, src_pad_mask=src_pad_mask)  # (B, S, d)

    # Flatten all (bi, ki) pairs and build exact R2L tensors: [BOS, y_T, ..., y_1, EOS]
    cap = _R2L.config["max_len"] - 2
    flat_in: List[List[int]] = []
    flat_out: List[List[int]] = []
    flat_bidx: List[int] = []
    for bi in range(B):
        for ki in range(K):
            h = hyps_per_sample[bi][ki][:cap]
            rev = h[::-1]
            flat_in.append([BOS_ID] + rev)
            flat_out.append(rev + [EOS_ID])
            flat_bidx.append(bi)

    total = len(flat_in)
    r2l_sums = [0.0] * total

    for start in range(0, total, RESCORE_SUBBATCH):
        end = min(total, start + RESCORE_SUBBATCH)
        sub_n = end - start
        max_l = max(len(flat_in[i]) for i in range(start, end))
        tin = torch.zeros((sub_n, max_l), dtype=torch.long, device=device)
        tout = torch.zeros((sub_n, max_l), dtype=torch.long, device=device)
        b_sel = torch.tensor(flat_bidx[start:end], dtype=torch.long, device=device)
        for j, i in enumerate(range(start, end)):
            l = len(flat_in[i])
            tin[j, :l] = torch.tensor(flat_in[i], dtype=torch.long, device=device)
            tout[j, :l] = torch.tensor(flat_out[i], dtype=torch.long, device=device)

        mem_sub = mem_r2l[b_sel]
        mask_sub = src_pad_mask[b_sel]

        y = _R2L._embed(tin, offset=0)
        for layer in _R2L.decoder_layers:
            y, _, _ = layer(y, mem_sub, src_key_padding_mask=mask_sub, use_cache=False)
        logits = _R2L.lm_head(_R2L.decoder_norm(y))  # (sub_n, max_l, V)
        lp = F.log_softmax(logits.float(), dim=-1)
        tok_lp = lp.gather(-1, tout.unsqueeze(-1)).squeeze(-1)
        valid = tout.ne(PAD_ID)
        sums = (tok_lp * valid).sum(dim=-1).tolist()
        for j, s_val in enumerate(sums):
            r2l_sums[start + j] = s_val

    best_out: List[List[int]] = []
    for bi in range(B):
        scores = []
        for ki in range(K):
            idx = bi * K + ki
            hyp_len = max(1, len(hyps_per_sample[bi][ki]) + 1)  # +1 for EOS
            pen = ((5.0 + hyp_len) / 6.0) ** LENGTH_PENALTY
            l2r_norm = raw_lp_per_sample[bi][ki] / pen
            r2l_norm = r2l_sums[idx] / pen
            scores.append((1.0 - W_R2L) * l2r_norm + W_R2L * r2l_norm)

        if USE_CER_MBR and _Lev is not None and K > 1:
            m_sc = max(scores)
            ws = [math.exp((s - m_sc) / max(MBR_TEMP, 1e-4)) for s in scores]
            sw = sum(ws)
            ps = [x / sw for x in ws]
            txts = [_TOK.decode(h, skip_special=True) for h in hyps_per_sample[bi]]
            best_ki = min(
                range(K),
                key=lambda k: sum(ps[j] * _Lev.distance(txts[k], txts[j]) for j in range(K)),
            )
        else:
            best_ki = max(range(K), key=lambda k: scores[k])
        best_out.append(hyps_per_sample[bi][best_ki])
    return best_out


@torch.no_grad()
def _decode_chunks(chunks: List[str]) -> List[str]:
    if not chunks:
        return []
    load_model()
    cap = min(_M3.config["max_len"], _M2.config["max_len"], _R2L.config["max_len"]) - 4
    encoded = [_TOK.encode(c, add_bos=False, add_eos=True)[:cap] for c in chunks]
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

        max_new = min(int(max_s * 1.40) + 16, cap)
        with torch.amp.autocast("cuda", dtype=_AMP_DTYPE, enabled=use_amp):
            hyps_nbest, lps_nbest = _l2r_ensemble_nbest(src, beam_size=BEAM_SIZE, max_new_tokens=max_new)
            pred_seqs = _r2l_rescore_and_pick(src, hyps_nbest, lps_nbest)

        for orig_i, p_ids in zip(b_idxs, pred_seqs):
            decoded_out[orig_i] = _TOK.decode(p_ids, skip_special=True)

    return decoded_out


def predict_batch(texts: List[str]) -> List[str]:
    load_model()
    all_chunks: List[str] = []
    layouts, counts = [], []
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
    print("Loaded:", get_model_info())
    tests = [
        "  ana 3ayz aroo7 el gam3a  ",
        "enta 3amel eh?",
        "ana mesh fahm el mawdoo3\r\n\r\nmomken tesa3edny?",
        "",
    ]
    out = predict_batch(tests)
    assert len(out) == len(tests) and all(isinstance(x, str) for x in out)
    for t, p in zip(tests, out):
        print(f"IN : {t!r}\nOUT: {p!r}\n")
    print("model_ensemble_m3ft_m2ft_r2l/inference.py self-test PASSED!")
