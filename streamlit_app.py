"""Minimal Streamlit Web App — Egyptian Arabizi to Egyptian Arabic Transliteration."""

import gc
import html
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import streamlit as st
import torch

_REPO = Path(__file__).resolve().parent
for _sub in (
    _REPO / "src",
    _REPO / "03_base_models" / "model2_transformer_large",
    _REPO / "03_base_models" / "model3_conformer_seq2seq",
):
    if _sub.exists() and str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

from conformer_model import ConformerSeq2Seq  # noqa: E402
from features import SubwordTokenizer  # noqa: E402
from text_utils import reconstruct_document, split_document_to_chunks  # noqa: E402

HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "HazemEmam404/egyptian-arabizi-transliteration")
MAX_CHUNK_CHARS = 900
BEAM_SIZE = 4
LENGTH_PENALTY = 0.6


def _resolve_weights() -> Tuple[Path, Path]:
    for cand in (
        _REPO / "checkpoints" / "final_ensemble",
        _REPO.parent / "submission_documents" / "final_models",
    ):
        m3 = cand / "model3_best.pt"
        spm = cand / "spm_bpe_16k.model"
        if m3.exists() and spm.exists():
            return m3, spm

    from huggingface_hub import hf_hub_download

    m3_p = Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename="model3_best.pt"))
    spm_p = Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename="spm_bpe_16k.model"))
    return m3_p, spm_p


@st.cache_resource(show_spinner="Loading model...")
def load_model_and_tokenizer():
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m3_path, spm_path = _resolve_weights()

    tok = SubwordTokenizer(spm_path)
    ckpt = torch.load(m3_path, map_location=device, weights_only=False)
    model = ConformerSeq2Seq(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"], assign=True)
    del ckpt
    gc.collect()
    model.to(device).eval()
    return model, tok, device


@torch.no_grad()
def transliterate(text: str) -> Tuple[str, float]:
    if not text or not text.strip():
        return "", 0.0
    model, tok, device = load_model_and_tokenizer()
    t0 = time.time()

    chunks, layout = split_document_to_chunks(text, max_chars=MAX_CHUNK_CHARS)
    if not chunks:
        return "", 0.0

    cap = model.config["max_len"] - 4
    encoded = [tok.encode(c, add_bos=False, add_eos=True)[:cap] for c in chunks]
    max_s = max(len(s) for s in encoded)
    src = torch.zeros((len(encoded), max_s), dtype=torch.long, device=device)
    for bi, seq in enumerate(encoded):
        src[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    max_new = min(int(max_s * 1.40) + 16, cap)
    pred_seqs = model.beam_search_decode(
        src, beam_size=BEAM_SIZE, max_new_tokens=max_new, length_penalty=LENGTH_PENALTY
    )
    decoded = [tok.decode(p_ids, skip_special=True) for p_ids in pred_seqs]
    return reconstruct_document(decoded, layout), time.time() - t0


def main():
    st.set_page_config(page_title="Arabizi to Arabic", page_icon="🇪🇬", layout="wide")

    st.markdown(
        """
        <style>
        .arabic-box {
            direction: rtl;
            text-align: right;
            font-family: "Segoe UI", "Tahoma", "Noto Naskh Arabic", Arial, sans-serif;
            font-size: 1.45rem;
            line-height: 1.9;
            background-color: #f0fdf4;
            border: 1.5px solid #2e7d5b;
            border-radius: 10px;
            padding: 16px 18px;
            min-height: 170px;
            color: #0f172a;
            white-space: pre-wrap;
        }
        .arabic-empty {
            background-color: #f8fafc;
            border: 1.5px solid #cbd5e1;
            border-radius: 10px;
            padding: 16px 18px;
            min-height: 170px;
            color: #94a3b8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Egyptian Arabizi → Arabic")

    if "arabic_output" not in st.session_state:
        st.session_state["arabic_output"] = ""
    if "latency" not in st.session_state:
        st.session_state["latency"] = None

    col1, col2 = st.columns(2, gap="large")

    with col1:
        text_in = st.text_area(
            "Arabizi",
            height=170,
            placeholder="Type Arabizi here... (e.g. ana 3ayz aroo7 el gam3a)",
        )
        run_clicked = st.button("Transliterate", type="primary", use_container_width=True)

    if run_clicked:
        out, dt = transliterate(text_in)
        st.session_state["arabic_output"] = out
        st.session_state["latency"] = dt

    with col2:
        st.markdown("**Arabic**")
        out_val = st.session_state["arabic_output"]
        if out_val:
            st.markdown(f'<div class="arabic-box">&#x200F;{html.escape(out_val)}</div>', unsafe_allow_html=True)
            if st.session_state["latency"] is not None:
                st.caption(f"{st.session_state['latency']:.2f}s")
        else:
            st.markdown('<div class="arabic-empty">Arabic output...</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
