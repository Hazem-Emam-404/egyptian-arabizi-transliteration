"""Standalone inference.py for Model 2 (Deep Pre-LN Transformer-Large 6L/6L d=512 + Beam Search beam=4).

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

from features import SubwordTokenizer
from text_utils import reconstruct_document, split_document_to_chunks
from transformer_large_model import DeepTransformerSeq2Seq

MAX_CHUNK_CHARS = 900
BEAM_SIZE = 4
LENGTH_PENALTY = 0.6
DECODE_BATCH_SIZE = 32  # auto-scaled in load_model() based on GPU VRAM

_MODEL = None
_TOK = None
_DEVICE = None
_AMP_DTYPE = torch.float16


def get_model_info() -> dict:
    return {
        "model_name": "model2_transformer_large",
        "architecture": "Deep Pre-LN Transformer (6L/6L, d=512, 8h, d_ff=2048) + Beam Search (beam=4)",
        "feature_representation": "F3: Subword BPE (16k + byte_fallback)",
        "train_data": "train_1024.csv (4.54M pairs)",
        "checkpoint": "best_model.pt",
    }


def load_model() -> None:
    global _MODEL, _TOK, _DEVICE, _AMP_DTYPE, DECODE_BATCH_SIZE
    if _MODEL is not None:
        return
    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _DEVICE.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(_DEVICE).total_memory / (1024 ** 3)
        DECODE_BATCH_SIZE = 40 if vram_gb >= 20.0 else 20
        _AMP_DTYPE = (
            torch.bfloat16
            if (torch.cuda.get_device_capability(_DEVICE)[0] >= 8 and torch.cuda.is_bf16_supported())
            else torch.float16
        )
    else:
        DECODE_BATCH_SIZE = 8
        _AMP_DTYPE = torch.float32
    _TOK = SubwordTokenizer(_DIR / "feature_artifacts" / "spm_bpe_16k.model")
    ckpt = torch.load(_DIR / "best_model.pt", map_location=_DEVICE, weights_only=False)
    model = DeepTransformerSeq2Seq(**ckpt["model_config"])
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

        max_new = min(int(max_s * 1.45) + 16, _MODEL.config["max_len"] - 4)
        with torch.amp.autocast("cuda", dtype=_AMP_DTYPE, enabled=use_amp):
            pred_seqs = _MODEL.beam_search_decode(
                src, beam_size=BEAM_SIZE, max_new_tokens=max_new, length_penalty=LENGTH_PENALTY
            )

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
    print("model2_transformer_large/inference.py self-test PASSED!")
