"""Inference engine for the local web and CLI demo.

Reuses the 2-stage bidirectional ensemble from `stage5_finetuning_and_ensemble/`
and loads checkpoints from `--models-dir`, `ARABIZI_MODELS_DIR`, or `./models/`.
"""

import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import torch

_DEMO_DIR = Path(__file__).resolve().parent
_REPO_DIR = _DEMO_DIR.parent

for _rel in (
    "shared",
    "stage4_base_models/model2_transformer_large",
    "stage4_base_models/model3_conformer_seq2seq",
    "stage5_finetuning_and_ensemble",
):
    _p = _REPO_DIR / _rel
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import bidirectional_ensemble_inference as ens_inf  # noqa: E402
from conformer_model import ConformerSeq2Seq  # noqa: E402
from features import SubwordTokenizer  # noqa: E402
from text_utils import reconstruct_document, split_document_to_chunks  # noqa: E402
from transformer_large_model import DeepTransformerSeq2Seq  # noqa: E402

_LOCK = threading.Lock()
_LOADED = False
_META: Dict[str, object] = {}


def resolve_models_dir(explicit_dir: Optional[str] = None) -> Path:
    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    env_dir = os.environ.get("ARABIZI_MODELS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    candidates.extend([
        _DEMO_DIR / "models",
        _REPO_DIR / "checkpoints" / "final_ensemble",
        _REPO_DIR.parent / "submission_documents" / "final_models",
    ])

    for cand in candidates:
        if (cand / "model3_best.pt").exists() and (cand / "model2_best.pt").exists() and (cand / "model5_r2l_best.pt").exists():
            return cand.resolve()

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "Checkpoints not found (model3_best.pt, model2_best.pt, model5_r2l_best.pt).\n"
        f"Searched:\n  - {searched}\n"
        "Pass --models-dir <path> or set ARABIZI_MODELS_DIR."
    )


def _find_spm_model(models_dir: Path) -> Path:
    for cand in (
        models_dir / "spm_bpe_16k.model",
        models_dir / "feature_artifacts" / "spm_bpe_16k.model",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"spm_bpe_16k.model not found inside {models_dir}")


def init_models(models_dir: Optional[str] = None) -> Dict[str, object]:
    global _LOADED, _META
    with _LOCK:
        if _LOADED:
            return dict(_META)

        t0 = time.time()
        mdir = resolve_models_dir(models_dir)
        spm_path = _find_spm_model(mdir)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
            use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
            amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
            ens_inf.DECODE_BATCH_SIZE = 12 if vram_gb >= 20.0 else 6
            ens_inf.RESCORE_SUBBATCH = 32 if vram_gb >= 20.0 else 16
            device_label = f"GPU ({torch.cuda.get_device_name(0)})"
        else:
            amp_dtype = torch.float32
            ens_inf.DECODE_BATCH_SIZE = 4
            ens_inf.RESCORE_SUBBATCH = 8
            device_label = f"CPU ({os.cpu_count() or 1} threads)"

        tok = SubwordTokenizer(spm_path)

        ck3 = torch.load(mdir / "model3_best.pt", map_location=device, weights_only=False)
        m3 = ConformerSeq2Seq(**ck3["model_config"])
        m3.load_state_dict(ck3["model_state_dict"])
        m3.to(device).eval()

        ck2 = torch.load(mdir / "model2_best.pt", map_location=device, weights_only=False)
        m2 = DeepTransformerSeq2Seq(**ck2["model_config"])
        m2.load_state_dict(ck2["model_state_dict"])
        m2.to(device).eval()

        ckr = torch.load(mdir / "model5_r2l_best.pt", map_location=device, weights_only=False)
        r2l = ConformerSeq2Seq(**ckr["model_config"])
        r2l.load_state_dict(ckr["model_state_dict"])
        r2l.to(device).eval()

        ens_inf._DEVICE = device
        ens_inf._AMP_DTYPE = amp_dtype
        ens_inf._TOK = tok
        ens_inf._M3 = m3
        ens_inf._M2 = m2
        ens_inf._R2L = r2l

        _LOADED = True
        _META = {
            "models_dir": str(mdir),
            "device": device_label,
            "is_cuda": device.type == "cuda",
            "default_beam": 8,
            "load_sec": round(time.time() - t0, 2),
            "vocab_size": tok.vocab_size,
            "total_params_m": round(
                (sum(p.numel() for p in m3.parameters())
                 + sum(p.numel() for p in m2.parameters())
                 + sum(p.numel() for p in r2l.parameters())) / 1e6,
                2,
            ),
        }
        return dict(_META)


@torch.no_grad()
def _predict_single_m3(text: str, beam_size: int) -> str:
    chunks, layout = split_document_to_chunks(text, max_chars=ens_inf.MAX_CHUNK_CHARS)
    if not chunks:
        return ""
    cap = ens_inf._M3.config["max_len"] - 4
    encoded = [ens_inf._TOK.encode(c, add_bos=False, add_eos=True)[:cap] for c in chunks]
    max_s = max(len(s) for s in encoded)
    src = torch.zeros((len(encoded), max_s), dtype=torch.long, device=ens_inf._DEVICE)
    for bi, seq in enumerate(encoded):
        src[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=ens_inf._DEVICE)
    max_new = min(int(max_s * 1.40) + 16, cap)
    with torch.amp.autocast("cuda", dtype=ens_inf._AMP_DTYPE, enabled=(ens_inf._DEVICE.type == "cuda")):
        if beam_size > 1:
            pred_seqs = ens_inf._M3.beam_search_decode(
                src, beam_size=beam_size, max_new_tokens=max_new, length_penalty=ens_inf.LENGTH_PENALTY
            )
        else:
            pred_seqs = ens_inf._M3.greedy_decode(src, max_new_tokens=max_new)
    decoded = [ens_inf._TOK.decode(p_ids, skip_special=True) for p_ids in pred_seqs]
    return reconstruct_document(decoded, layout)


def transliterate(
    text: str,
    mode: str = "ensemble",
    beam_size: Optional[int] = None,
    models_dir: Optional[str] = None,
) -> Dict[str, object]:
    meta = init_models(models_dir)
    if not text or not text.strip():
        return {"input": text or "", "output": "", "elapsed_sec": 0.0, "mode": mode, "beam_size": beam_size or meta["default_beam"], "device": meta["device"]}

    k = max(1, min(int(beam_size) if beam_size is not None else int(meta["default_beam"]), 8))
    with _LOCK:
        t0 = time.time()
        if mode == "fast":
            out = _predict_single_m3(text, beam_size=k)
            label = f"Single Conformer (beam={k})"
        else:
            prev_beam = ens_inf.BEAM_SIZE
            try:
                ens_inf.BEAM_SIZE = k
                out = ens_inf.predict(text)
            finally:
                ens_inf.BEAM_SIZE = prev_beam
            label = f"3-Model Bidirectional Ensemble (beam={k})"
        elapsed = time.time() - t0

    return {
        "input": text,
        "output": out,
        "elapsed_sec": round(elapsed, 2),
        "mode": mode,
        "mode_label": label,
        "beam_size": k,
        "device": meta["device"],
    }
